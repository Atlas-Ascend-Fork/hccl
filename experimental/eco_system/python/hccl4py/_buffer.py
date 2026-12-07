# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. Please do not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Buffer resolution: accept tensors, not just raw pointers.

Three-level fallback, mirroring the structure nccl4py validated across six
releases (its ``buffer._resolve_buffer``):

    1. torch_npu.Tensor / torch.Tensor   — data_ptr()/numel()/dtype derived
    2. DLPack capsule producers           — __dlpack__ protocol, framework agnostic
    3. raw int / ctypes pointer           — existing callers, unchanged

Level 1 and 2 return a resolved :class:`BufferSpec` so ops can auto-fill
``count``/``data_type``; level 3 returns ``None`` and the caller keeps the
explicit-arguments path. An unsupported dtype raises ``TypeError`` — the
explicit-error-instead-of-silent-misbehavior rule.

Both the ctypes track and the Cython hot track consume the same resolved
tuple, so this module is implementation-agnostic.
"""

from __future__ import annotations

from typing import Optional

from .types import HcclDataType


class BufferSpec:
    """Resolved buffer: device address, element count, HCCL dtype value."""

    __slots__ = ("ptr", "count", "dtype_value")

    def __init__(self, ptr: int, count: int, dtype_value: int):
        self.ptr = int(ptr)
        self.count = int(count)
        self.dtype_value = int(dtype_value)


def _torch_dtype_map():
    """Lazy torch dtype → HcclDataType mapping (torch not required at import)."""
    import torch  # torch_npu registers itself as torch's npu backend

    m = {
        torch.int8: HcclDataType.INT8,
        torch.int16: HcclDataType.INT16,
        torch.int32: HcclDataType.INT32,
        torch.int64: HcclDataType.INT64,
        torch.uint8: HcclDataType.UINT8,
        torch.float16: HcclDataType.FP16,
        torch.bfloat16: HcclDataType.BF16,
        torch.float32: HcclDataType.FP32,
        torch.float64: HcclDataType.RESERVED,  # explicitly unsupported below
        torch.bool: HcclDataType.RESERVED,
    }
    m[getattr(torch, "uint64", None)] = HcclDataType.UINT64  # torch>=2.3
    return m


def _map_torch_dtype(t) -> int:
    try:
        table = _torch_dtype_map()
    except ImportError:
        raise TypeError(
            "torch is not installed; pass raw device pointers or install torch_npu"
        ) from None
    if t not in table:
        raise TypeError(f"unsupported torch dtype for HCCL: {t}")
    value = table[t]
    if value == HcclDataType.RESERVED:
        raise TypeError(f"torch dtype {t} has no HCCL mapping")
    return int(value)


def _resolve_torch(buf) -> Optional[BufferSpec]:
    """Level 1: torch / torch_npu tensors (needs data_ptr + numel + dtype)."""
    data_ptr = getattr(buf, "data_ptr", None)
    numel = getattr(buf, "numel", None)
    dtype = getattr(buf, "dtype", None)
    if data_ptr is None or numel is None or dtype is None:
        return None
    if getattr(buf, "is_contiguous", lambda: True)() is False:
        raise TypeError(
            "non-contiguous tensors are not supported; call .contiguous() first"
        )
    ptr = int(data_ptr())
    if ptr == 0:
        raise ValueError("tensor has a null data_ptr (empty storage)")
    count = int(numel())
    if count <= 0:
        raise ValueError(f"tensor numel must be positive, got {count}")
    return BufferSpec(ptr, count, _map_torch_dtype(dtype))


def _resolve_dlpack(buf) -> Optional[BufferSpec]:
    """Level 2: DLPack protocol (framework-agnostic buffer exchange)."""
    dl = getattr(buf, "__dlpack__", None)
    if dl is None:
        return None
    capsule = dl()
    try:
        spec = _from_dlpack_capsule(capsule)
    finally:
        # The capsule must stay alive until we only hold raw ints; PyCapsule
        # destructor runs on GC of the capsule itself. No explicit free API
        # is consumed here (we take no ownership).
        pass
    return spec


def _from_dlpack_capsule(capsule) -> BufferSpec:
    import ctypes as _ct

    try:
        import PyCapsule  # noqa: F401  (not the standard module name)
    except ImportError:
        pass
    # ctypes-based capsule access: PyCapsule_GetPointer lives in libpython.
    # Python exposes it via the built-in capsule objects only through C API,
    # so use the documented ctypes bridge.
    get_pointer = _ct.pythonapi.PyCapsule_GetPointer
    get_pointer.restype = _ct.c_void_p
    get_pointer.argtypes = [_ct.py_object, _ct.c_char_p]
    dl_managed = get_pointer(capsule, None)
    if not dl_managed:
        raise TypeError("__dlpack__ returned an invalid capsule")
    # DLManagedTensor layout: void* memory_ptr; DLDevice device; int ndim;
    # int64_t* shape; int64_t* strides; int64_t byte_offset; ...
    # We only need memory address, ndim/shape, and dtype_code+bits.
    class _DLDevice(_ct.Structure):
        _fields_ = [("device_type", _ct.c_int), ("device_id", _ct.c_int)]

    class _DLDataType(_ct.Structure):
        _fields_ = [("code", _ct.c_uint8), ("bits", _ct.c_uint8), ("lanes", _ct.c_uint16)]

    class _DLTensor(_ct.Structure):
        _fields_ = [
            ("data", _ct.c_void_p),
            ("device", _DLDevice),
            ("ndim", _ct.c_int),
            ("shape", _ct.POINTER(_ct.c_int64)),
            ("strides", _ct.POINTER(_ct.c_int64)),
            ("byte_offset", _ct.c_uint64),
        ]

    class _DLManagedTensor(_ct.Structure):
        _fields_ = [("dl_tensor", _DLTensor), ("manager_ctx", _ct.c_void_p),
                    ("deleter", _ct.c_void_p)]

    m = _ct.cast(dl_managed, _ct.POINTER(_DLManagedTensor)).contents
    t = m.dl_tensor
    if t.device.device_type != 8:  # kDLCUDA = 8; NPU bridges report this or 10+
        # Accept 8 (CUDA-class device memory) and any vendor >=10.
        if t.device.device_type < 8:
            raise TypeError(
                f"DLPack buffer is not device memory (device_type={t.device.device_type})"
            )
    if t.ndim < 1:
        raise TypeError("DLPack buffer must have at least one dimension")
    count = 1
    for i in range(t.ndim):
        n = t.shape[i]
        if n < 0:
            raise TypeError("DLPack buffer has symbolic dimensions (unsupported)")
        count *= int(n)
    if count <= 0:
        raise ValueError(f"DLPack buffer is empty ({count} elements)")
    # dtype code: 0=int(Signed), 1=uint, 2=float; 6=bfloat (DLPack >=0.8)
    code, bits = t.dtype_code if hasattr(t, "dtype_code") else (None, None)
    return BufferSpec(
        int(t.data or 0) + int(t.byte_offset),
        count,
        _dlpack_dtype_value(m),
    )


def _dlpack_dtype_value(m) -> int:
    import ctypes as _ct

    class _DLDataType(_ct.Structure):
        _fields_ = [("code", _ct.c_uint8), ("bits", _ct.c_uint8), ("lanes", _ct.c_uint16)]

    class _DLTensor(_ct.Structure):
        _fields_ = [
            ("data", _ct.c_void_p),
            ("device_type", _ct.c_int),
            ("device_id", _ct.c_int),
            ("ndim", _ct.c_int),
            ("shape", _ct.POINTER(_ct.c_int64)),
            ("strides", _ct.POINTER(_ct.c_int64)),
            ("byte_offset", _ct.c_uint64),
            ("dtype", _DLDataType),
        ]

    t = _ct.cast(_ct.byref(m, 0), _ct.POINTER(_DLTensor)).contents
    code, bits = t.dtype.code, t.dtype.bits
    if (code, bits) == (2, 16):
        return int(HcclDataType.FP16)
    if (code, bits) == (2, 32):
        return int(HcclDataType.FP32)
    if (code, bits) == (6, 16):
        return int(HcclDataType.BF16)
    if (code, bits) == (0, 8):
        return int(HcclDataType.INT8)
    if (code, bits) == (0, 16):
        return int(HcclDataType.INT16)
    if (code, bits) == (0, 32):
        return int(HcclDataType.INT32)
    if (code, bits) == (0, 64):
        return int(HcclDataType.INT64)
    if (code, bits) == (1, 8):
        return int(HcclDataType.UINT8)
    if (code, bits) == (1, 64):
        return int(HcclDataType.UINT64)
    raise TypeError(f"unsupported DLPack dtype: code={code} bits={bits}")


def resolve_buffer(buf) -> Optional[BufferSpec]:
    """Try the three levels in order; ``None`` means "raw pointer path".

    Raw int / ctypes pointers intentionally return ``None`` here so the
    caller keeps its explicit count/dtype validation unchanged.
    """
    if isinstance(buf, bool):
        raise TypeError("buf must not be bool")
    if isinstance(buf, int) or isinstance(buf, type(None)):
        return None  # raw-pointer path stays in ops.py
    spec = _resolve_torch(buf)
    if spec is not None:
        return spec
    spec = _resolve_dlpack(buf)
    if spec is not None:
        return spec
    # Unknown object without tensor/DLPack surface: let _as_ptr decide
    # (it raises the precise TypeError for junk types).
    return None


def apply_spec(send_buf, recv_buf, count, data_type, spec, spec_recv=None):
    """Blend resolved specs into explicit arguments.

    Rules (the two-source conflict contract):
    - a spec fills count/dtype only when the caller left them default;
    - if the caller *did* pass count/dtype and they disagree with the
      tensor, that is a user error we surface instead of silently
      preferring one side;
    - recv defaults to send's spec (in-place style) when spec_recv is None.
    """
    if spec is None:
        return send_buf, recv_buf, count, data_type
    if count is not None and int(count) != spec.count:
        raise ValueError(
            f"count={count} conflicts with buffer numel={spec.count}"
        )
    if data_type is not None and int(data_type) != spec.dtype_value:
        raise ValueError(
            f"data_type={data_type} conflicts with buffer dtype value {spec.dtype_value}"
        )
    rs = spec_recv or spec
    return spec.ptr, rs.ptr, spec.count, spec.dtype_value


__all__ = ["BufferSpec", "resolve_buffer", "apply_spec"]
