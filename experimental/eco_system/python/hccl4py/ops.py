# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Collective / P2P Python bindings (task 3.1.2 - hccl)."""

import ctypes
import threading
from typing import Sequence
from ._lib import get_hccl
from ._buffer import resolve_buffer, apply_spec
from .types import (
    HcclDataType,
    HcclReduceOp,
    HcclSendRecvItem,
    check,
)
from ._validate import require_nonneg, require_u32, require_u64
from ._ops_util import (
    _as_comm,
    _as_ptr,
    _as_stream,
    _require_data_type,
    _require_reduce_op,
    _require_send_recv_type,
)
from ._bindings import bind_unlocked as _bind_unlocked

_BOUND = False
_BIND_LOCK = threading.Lock()


def _bind():
    global _BOUND
    lib = get_hccl()
    if _BOUND:
        return lib
    with _BIND_LOCK:
        if _BOUND:
            return lib
        _bind_unlocked(lib)
        _BOUND = True
        return lib


def all_reduce(
    hccl_comm,
    send_buf,
    recv_buf=None,
    count: int = None,
    data_type: int = None,
    reduce_op: int = HcclReduceOp.SUM,
    stream=None,
) -> int:
    """AllReduce: reduce then broadcast.

    Buffers accept (a) torch_npu/torch tensors (count/dtype derived,
    device memory stays in place — zero-copy), (b) raw device pointers
    with explicit ``count``/``data_type``. When tensors are passed,
    ``recv_buf=None`` means in-place (send == recv) and ``count``/
    ``data_type`` may be omitted; passing them with conflicting values
    raises ValueError rather than guessing.

    `count` is the element count (not bytes).
    Returns HcclResult code (0 on success); non-zero raises HcclError via check().
    """
    spec = resolve_buffer(send_buf)
    if spec is not None:
        spec_recv = resolve_buffer(recv_buf) if recv_buf is not None else None
        send_buf, recv_buf, count, data_type = apply_spec(
            send_buf, recv_buf, count, data_type, spec, spec_recv
        )
        if recv_buf is None:
            recv_buf = send_buf
    if count is None:
        raise TypeError(
            "count is required for raw-pointer buffers (tensors derive it)"
        )
    count = require_u64("count", count)
    data_type = _require_data_type(HcclDataType.FP32 if data_type is None else data_type)
    reduce_op = _require_reduce_op(reduce_op)
    send = _as_ptr(send_buf)
    recv = _as_ptr(recv_buf)
    hccl_comm = _as_comm(hccl_comm)
    stream = _as_stream(stream)
    lib = _bind()
    code = lib.HcclAllReduce(
        send,
        recv,
        ctypes.c_uint64(count),
        data_type,
        reduce_op,
        hccl_comm,
        stream,
    )
    check(code, "HcclAllReduce")
    return int(code)


def reduce(
    hccl_comm,
    send_buf,
    recv_buf=None,
    count: int = None,
    data_type: int = None,
    reduce_op: int = HcclReduceOp.SUM,
    root: int = 0,
    stream=None,
) -> int:
    """Reduce to `root`. `count` is element count; buffers are device pointers."""
    spec = resolve_buffer(send_buf)
    if spec is not None:
        spec_recv = resolve_buffer(recv_buf) if recv_buf is not None else None
        send_buf, recv_buf, count, data_type = apply_spec(
            send_buf, recv_buf, count, data_type, spec, spec_recv
        )
    if recv_buf is None:
        raise ValueError("reduce requires an explicit recv buffer (in-place is not supported)")
    if count is None:
        raise TypeError("count is required for raw-pointer buffers (tensors derive it)")
    count = require_u64("count", count)
    data_type = _require_data_type(HcclDataType.FP32 if data_type is None else data_type)
    reduce_op = _require_reduce_op(reduce_op)
    root = require_u32("root", root)
    send = _as_ptr(send_buf)
    recv = _as_ptr(recv_buf)
    hccl_comm = _as_comm(hccl_comm)
    stream = _as_stream(stream)
    lib = _bind()
    code = lib.HcclReduce(
        send,
        recv,
        ctypes.c_uint64(count),
        data_type,
        reduce_op,
        ctypes.c_uint32(root),
        hccl_comm,
        stream,
    )
    check(code, "HcclReduce")
    return int(code)


def broadcast(hccl_comm, buf, count: int = None, data_type: int = None, root: int = 0, stream=None) -> int:
    """Broadcast `buf` from `root`. `count` is element count.

    `buf` accepts a torch_npu/torch tensor (count/dtype derived) or a raw
    device pointer with explicit ``count``.
    """
    spec = resolve_buffer(buf)
    if spec is not None:
        buf, _, count, data_type = apply_spec(buf, None, count, data_type, spec)
    if count is None:
        raise TypeError("count is required for raw-pointer buffers (tensors derive it)")
    count = require_u64("count", count)
    data_type = _require_data_type(HcclDataType.FP32 if data_type is None else data_type)
    root = require_u32("root", root)
    buf = _as_ptr(buf)
    hccl_comm = _as_comm(hccl_comm)
    stream = _as_stream(stream)
    lib = _bind()
    code = lib.HcclBroadcast(
        buf,
        ctypes.c_uint64(count),
        data_type,
        ctypes.c_uint32(root),
        hccl_comm,
        stream,
    )
    check(code, "HcclBroadcast")
    return int(code)


def all_gather(hccl_comm, send_buf, recv_buf=None, send_count: int = None, data_type: int = None, stream=None) -> int:
    """AllGather. `send_count` is per-rank element count; recv holds nranks * send_count."""
    spec = resolve_buffer(send_buf)
    if spec is not None:
        spec_recv = resolve_buffer(recv_buf) if recv_buf is not None else None
        send_buf, recv_buf, send_count, data_type = apply_spec(
            send_buf, recv_buf, send_count, data_type, spec, spec_recv
        )
    if recv_buf is None:
        raise ValueError(
            "all_gather requires an explicit recv buffer (output is nranks-sized; "
            "in-place is not supported)"
        )
    if send_count is None:
        raise TypeError("send_count is required for raw-pointer buffers (tensors derive it)")
    send_count = require_u64("send_count", send_count)
    data_type = _require_data_type(HcclDataType.FP32 if data_type is None else data_type)
    send = _as_ptr(send_buf)
    recv = _as_ptr(recv_buf)
    hccl_comm = _as_comm(hccl_comm)
    stream = _as_stream(stream)
    lib = _bind()
    code = lib.HcclAllGather(
        send,
        recv,
        ctypes.c_uint64(send_count),
        data_type,
        hccl_comm,
        stream,
    )
    check(code, "HcclAllGather")
    return int(code)


def all_gather_v(
    hccl_comm,
    send_buf,
    send_count: int = None,
    recv_buf=None,
    recv_counts=None,
    recv_displs=None,
    data_type: int = None,
    stream=None,
) -> int:
    """AllGatherV with per-rank recv counts/displacements (host uint64 arrays).

    `send_buf` accepts a tensor (send_count/data_type derived); the
    per-rank counts/displacements arrays remain explicit host arrays.
    """
    spec = resolve_buffer(send_buf)
    if spec is not None:
        send_buf, _, send_count, data_type = apply_spec(
            send_buf, None, send_count, data_type, spec)
    if send_count is None:
        raise TypeError("send_count is required for raw-pointer buffers")
    send_count = require_u64("send_count", send_count)
    data_type = _require_data_type(HcclDataType.FP32 if data_type is None else data_type)
    if recv_counts is None or recv_displs is None:
        raise ValueError("recv_counts and recv_displs must not be None")
    send = _as_ptr(send_buf)
    recv = _as_ptr(recv_buf)
    counts = _as_ptr(recv_counts)
    displs = _as_ptr(recv_displs)
    hccl_comm = _as_comm(hccl_comm)
    stream = _as_stream(stream)
    lib = _bind()
    code = lib.HcclAllGatherV(
        send,
        ctypes.c_uint64(send_count),
        recv,
        counts,
        displs,
        data_type,
        hccl_comm,
        stream,
    )
    check(code, "HcclAllGatherV")
    return int(code)


def scatter(
    hccl_comm,
    send_buf,
    recv_buf=None,
    recv_count: int = None,
    data_type: int = None,
    root: int = 0,
    stream=None,
) -> int:
    """Scatter from `root`. `recv_count` is per-rank element count."""
    spec = resolve_buffer(send_buf)
    if spec is not None:
        spec_recv = resolve_buffer(recv_buf) if recv_buf is not None else None
        send_buf, recv_buf, recv_count, data_type = apply_spec(
            send_buf, recv_buf, recv_count, data_type, spec, spec_recv
        )
    if recv_buf is None:
        raise ValueError(
            "scatter requires an explicit recv buffer (output is nranks-sized; "
            "in-place is not supported)"
        )
    if recv_count is None:
        raise TypeError("recv_count is required for raw-pointer buffers (tensors derive it)")
    recv_count = require_u64("recv_count", recv_count)
    data_type = _require_data_type(HcclDataType.FP32 if data_type is None else data_type)
    root = require_u32("root", root)
    send = _as_ptr(send_buf)
    recv = _as_ptr(recv_buf)
    hccl_comm = _as_comm(hccl_comm)
    stream = _as_stream(stream)
    lib = _bind()
    code = lib.HcclScatter(
        send,
        recv,
        ctypes.c_uint64(recv_count),
        data_type,
        ctypes.c_uint32(root),
        hccl_comm,
        stream,
    )
    check(code, "HcclScatter")
    return int(code)


def reduce_scatter(
    hccl_comm,
    send_buf,
    recv_buf=None,
    recv_count: int = None,
    data_type: int = None,
    reduce_op: int = HcclReduceOp.SUM,
    stream=None,
) -> int:
    """ReduceScatter. `recv_count` is per-rank element count after scatter."""
    spec = resolve_buffer(send_buf)
    if spec is not None:
        spec_recv = resolve_buffer(recv_buf) if recv_buf is not None else None
        send_buf, recv_buf, recv_count, data_type = apply_spec(
            send_buf, recv_buf, recv_count, data_type, spec, spec_recv
        )
    if recv_buf is None:
        raise ValueError(
            "reduce_scatter requires an explicit recv buffer (output is nranks-sized; "
            "in-place is not supported)"
        )
    if recv_count is None:
        raise TypeError("recv_count is required for raw-pointer buffers (tensors derive it)")
    recv_count = require_u64("recv_count", recv_count)
    data_type = _require_data_type(HcclDataType.FP32 if data_type is None else data_type)
    reduce_op = _require_reduce_op(reduce_op)
    send = _as_ptr(send_buf)
    recv = _as_ptr(recv_buf)
    hccl_comm = _as_comm(hccl_comm)
    stream = _as_stream(stream)
    lib = _bind()
    code = lib.HcclReduceScatter(
        send,
        recv,
        ctypes.c_uint64(recv_count),
        data_type,
        reduce_op,
        hccl_comm,
        stream,
    )
    check(code, "HcclReduceScatter")
    return int(code)


def reduce_scatter_v(
    hccl_comm,
    send_buf,
    send_counts,
    send_displs,
    recv_buf,
    recv_count: int = None,
    data_type: int = None,
    reduce_op: int = HcclReduceOp.SUM,
    stream=None,
) -> int:
    """ReduceScatterV with per-rank send counts/displacements (host uint64 arrays).

    `recv_buf` accepts a tensor (recv_count/data_type derived); the send
    counts/displacements arrays stay explicit.
    """
    spec_r = resolve_buffer(recv_buf)
    if spec_r is not None:
        recv_buf, _, recv_count, data_type = apply_spec(
            recv_buf, None, recv_count, data_type, spec_r)
    if recv_count is None:
        raise TypeError("recv_count is required for raw-pointer buffers")
    recv_count = require_u64("recv_count", recv_count)
    data_type = _require_data_type(HcclDataType.FP32 if data_type is None else data_type)
    reduce_op = _require_reduce_op(reduce_op)
    if send_counts is None or send_displs is None:
        raise ValueError("send_counts and send_displs must not be None")
    send = _as_ptr(send_buf)
    counts = _as_ptr(send_counts)
    displs = _as_ptr(send_displs)
    recv = _as_ptr(recv_buf)
    hccl_comm = _as_comm(hccl_comm)
    stream = _as_stream(stream)
    lib = _bind()
    code = lib.HcclReduceScatterV(
        send,
        counts,
        displs,
        recv,
        ctypes.c_uint64(recv_count),
        data_type,
        reduce_op,
        hccl_comm,
        stream,
    )
    check(code, "HcclReduceScatterV")
    return int(code)


def all_to_all(
    hccl_comm,
    send_buf,
    send_count: int = None,
    send_type: int = None,
    recv_buf=None,
    recv_count: int = None,
    recv_type: int = None,
    stream=None,
) -> int:
    """AlltoAll with uniform counts. Counts are element counts per rank-peer.

    Both buffers accept tensors (count/type derived per side); raw
    pointers need explicit values.
"""
    spec_s = resolve_buffer(send_buf)
    spec_r = resolve_buffer(recv_buf) if recv_buf is not None else None
    if spec_s is not None:
        send_buf, _, send_count, send_type = apply_spec(send_buf, None, send_count, send_type, spec_s)
    if spec_r is not None:
        recv_buf, _, recv_count, recv_type = apply_spec(recv_buf, None, recv_count, recv_type, spec_r)
    if None in (send_count, send_type, recv_count, recv_type):
        raise TypeError("counts/types are required for raw-pointer buffers")
    send_count = require_u64("send_count", send_count)
    recv_count = require_u64("recv_count", recv_count)
    send_type = _require_data_type(send_type)
    recv_type = _require_data_type(recv_type)
    send = _as_ptr(send_buf)
    recv = _as_ptr(recv_buf)
    hccl_comm = _as_comm(hccl_comm)
    stream = _as_stream(stream)
    lib = _bind()
    code = lib.HcclAlltoAll(
        send,
        ctypes.c_uint64(send_count),
        send_type,
        recv,
        ctypes.c_uint64(recv_count),
        recv_type,
        hccl_comm,
        stream,
    )
    check(code, "HcclAlltoAll")
    return int(code)


def all_to_all_v(
    hccl_comm,
    send_buf,
    send_counts,
    sdispls,
    send_type: int = None,
    recv_buf=None,
    recv_counts=None,
    rdispls=None,
    recv_type: int = None,
    stream=None,
) -> int:
    """AlltoAllV with per-peer counts/displacements (host uint64 arrays).

    Buffers accept tensors (dtype derived; counts/displs arrays stay
    explicit because HCCL reads them from host memory).
    """
    spec_s = resolve_buffer(send_buf)
    spec_r = resolve_buffer(recv_buf) if recv_buf is not None else None
    if spec_s is not None:
        send_buf = spec_s.ptr
        if send_type is None:
            send_type = spec_s.dtype_value
    if spec_r is not None:
        recv_buf = spec_r.ptr
        if recv_type is None:
            recv_type = spec_r.dtype_value
    if send_type is None or recv_type is None:
        raise TypeError("send_type/recv_type are required for raw-pointer buffers")
    send_type = _require_data_type(send_type)
    recv_type = _require_data_type(recv_type)
    if None in (send_counts, sdispls, recv_counts, rdispls):
        raise ValueError("send/recv counts and displs must not be None")
    send = _as_ptr(send_buf)
    scounts = _as_ptr(send_counts)
    sdisp = _as_ptr(sdispls)
    recv = _as_ptr(recv_buf)
    rcounts = _as_ptr(recv_counts)
    rdisp = _as_ptr(rdispls)
    hccl_comm = _as_comm(hccl_comm)
    stream = _as_stream(stream)
    lib = _bind()
    code = lib.HcclAlltoAllV(
        send,
        scounts,
        sdisp,
        send_type,
        recv,
        rcounts,
        rdisp,
        recv_type,
        hccl_comm,
        stream,
    )
    check(code, "HcclAlltoAllV")
    return int(code)


def all_to_all_vc(
    hccl_comm,
    send_buf,
    send_count_matrix,
    send_type: int = None,
    recv_buf=None,
    recv_type: int = None,
    stream=None,
) -> int:
    """AlltoAllVC with host send_count_matrix (uint64, nRanks*nRanks).

    Buffers accept tensors (dtype derived); the count matrix stays
    an explicit host array.
    """
    spec_s = resolve_buffer(send_buf)
    spec_r = resolve_buffer(recv_buf) if recv_buf is not None else None
    if spec_s is not None:
        send_buf = spec_s.ptr
        if send_type is None:
            send_type = spec_s.dtype_value
    if spec_r is not None:
        recv_buf = spec_r.ptr
        if recv_type is None:
            recv_type = spec_r.dtype_value
    if send_type is None or recv_type is None:
        raise TypeError("send_type/recv_type are required for raw-pointer buffers")
    send_type = _require_data_type(send_type)
    recv_type = _require_data_type(recv_type)
    if send_count_matrix is None:
        raise ValueError("send_count_matrix must not be None")
    send = _as_ptr(send_buf)
    matrix = _as_ptr(send_count_matrix)
    recv = _as_ptr(recv_buf)
    hccl_comm = _as_comm(hccl_comm)
    stream = _as_stream(stream)
    lib = _bind()
    code = lib.HcclAlltoAllVC(
        send,
        matrix,
        send_type,
        recv,
        recv_type,
        hccl_comm,
        stream,
    )
    check(code, "HcclAlltoAllVC")
    return int(code)


def send(hccl_comm, send_buf, count: int = None, data_type: int = None, dest_rank: int = 0, stream=None) -> int:
    """Point-to-point send. `count` is element count; `dest_rank` is peer rank."""
    spec = resolve_buffer(send_buf)
    if spec is not None:
        send_buf, _, count, data_type = apply_spec(send_buf, None, count, data_type, spec)
    if count is None or data_type is None:
        raise TypeError("count/data_type required for raw-pointer buffers")
    count = require_u64("count", count)
    data_type = _require_data_type(HcclDataType.FP32 if data_type is None else data_type)
    dest_rank = require_u32("dest_rank", dest_rank)
    send = _as_ptr(send_buf)
    hccl_comm = _as_comm(hccl_comm)
    stream = _as_stream(stream)
    lib = _bind()
    code = lib.HcclSend(
        send,
        ctypes.c_uint64(count),
        data_type,
        ctypes.c_uint32(dest_rank),
        hccl_comm,
        stream,
    )
    check(code, "HcclSend")
    return int(code)


def recv(hccl_comm, recv_buf, count: int = None, data_type: int = None, src_rank: int = 0, stream=None) -> int:
    """Point-to-point recv. `count` is element count; `src_rank` is peer rank."""
    spec = resolve_buffer(recv_buf)
    if spec is not None:
        recv_buf, _, count, data_type = apply_spec(recv_buf, None, count, data_type, spec)
    if count is None or data_type is None:
        raise TypeError("count/data_type required for raw-pointer buffers")
    count = require_u64("count", count)
    data_type = _require_data_type(HcclDataType.FP32 if data_type is None else data_type)
    src_rank = require_u32("src_rank", src_rank)
    recv = _as_ptr(recv_buf)
    hccl_comm = _as_comm(hccl_comm)
    stream = _as_stream(stream)
    lib = _bind()
    code = lib.HcclRecv(
        recv,
        ctypes.c_uint64(count),
        data_type,
        ctypes.c_uint32(src_rank),
        hccl_comm,
        stream,
    )
    check(code, "HcclRecv")
    return int(code)


def batch_send_recv(
    hccl_comm,
    items: Sequence[HcclSendRecvItem],
    stream=None,
) -> int:
    """Batch Send/Recv from a sequence of HcclSendRecvItem.

    A prebuilt ``(HcclSendRecvItem * n)`` ctypes array is passed through so
    hot paths (perf bench) can reuse the same buffer as the raw C call.
    """
    if items is None:
        raise TypeError("items must be a sequence of HcclSendRecvItem")
    hccl_comm = _as_comm(hccl_comm)
    stream = _as_stream(stream)
    lib = _bind()
    if isinstance(items, ctypes.Array) and getattr(items, "_type_", None) is HcclSendRecvItem:
        n = require_nonneg("items length", len(items))
        arr = items
    else:
        try:
            n = len(items)
        except TypeError as exc:
            raise TypeError("items must be a sequence of HcclSendRecvItem") from exc
        n = require_nonneg("items length", n)
        for i, item in enumerate(items):
            if not isinstance(item, HcclSendRecvItem):
                raise TypeError(
                    f"items[{i}] must be HcclSendRecvItem, got {type(item).__name__}"
                )
        arr = (HcclSendRecvItem * n)(*items)
    code = lib.HcclBatchSendRecv(arr, ctypes.c_uint32(n), hccl_comm, stream)
    check(code, "HcclBatchSendRecv")
    return int(code)


def make_send_recv_item(
    send_recv_type: int,
    buf,
    count: int,
    data_type: int,
    remote_rank: int,
) -> HcclSendRecvItem:
    """Build one HcclSendRecvItem for batch_send_recv."""
    item = HcclSendRecvItem()
    item.sendRecvType = _require_send_recv_type(send_recv_type)
    item.buf = _as_ptr(buf)
    item.count = require_u64("count", count)
    item.dataType = _require_data_type(data_type)
    item.remoteRank = require_u32("remote_rank", remote_rank)
    return item
