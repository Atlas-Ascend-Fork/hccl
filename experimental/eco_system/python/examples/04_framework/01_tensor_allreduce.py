# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. Please do not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""AllReduce on torch_npu tensors, passed directly — zero-copy.

Each rank holds a fp32 tensor on device and calls all_reduce with the
tensor itself: no data_ptr(), no count, no dtype — the binding derives
them, and the buffer never leaves NPU memory. The same collective is
also run the "legacy" way (raw pointer + explicit args) to prove both
paths produce identical results.

Requires torch_npu (torch with the npu device backend). Run one process
per rank under mpirun/ptorchrun, or just:

python 01_tensor_allreduce.py --nranks 2   (mp spawn, like 01_basic)

Exit code 0 on success, non-zero on failure.
"""

import argparse
import multiprocessing as mp
import sys

import os

_EXAMPLES_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _EXAMPLES_ROOT not in sys.path:
    sys.path.insert(0, _EXAMPLES_ROOT)


def _worker(rank, nranks, root_bytes, count, q):
    import ctypes

    import torch
    import torch_npu  # noqa: F401 — registers the npu backend on import

    import hccl4py as h4
    from _acl_runtime import ensure_acl

    acl = ensure_acl(rank)
    device = f"npu:{rank}"
    torch.npu.set_device(device)

    stream = None
    handle = None
    try:
        stream = ctypes.c_void_p()
        if acl.aclrtCreateStream(ctypes.byref(stream)) != 0:
            raise RuntimeError("aclrtCreateStream failed")
        root = h4.HcclRootInfo()
        ctypes.memmove(ctypes.addressof(root), root_bytes, len(root_bytes))
        cfg = h4.comm_config_init()
        handle = h4.comm_init_root_info_config(nranks, root, rank, config=cfg)

        # --- Tensor path: pass the tensor, nothing else ---
        tensor = torch.full((count,), float(rank + 1), dtype=torch.float32, device=device)
        h4.all_reduce(handle, tensor, stream=stream)   # count/dtype derived
        torch.npu.synchronize()

        expected = float(sum(r + 1 for r in range(nranks)))
        got_tensor = float(tensor[0].item())

        # --- Legacy path: same collective via raw pointer + explicit args ---
        legacy = torch.full((count,), float(rank + 1), dtype=torch.float32, device=device)
        h4.all_reduce(
            handle,
            legacy.data_ptr(),
            legacy.data_ptr(),       # in-place
            count,
            h4.HcclDataType.FP32,
            0,                        # SUM
            stream=stream,
        )
        torch.npu.synchronize()
        got_legacy = float(legacy[0].item())

        ok = abs(got_tensor - expected) < 1e-3 and abs(got_legacy - expected) < 1e-3
        q.put((rank, got_tensor, got_legacy, expected, ok))
    finally:
        if stream:
            acl.aclrtDestroyStream(stream)
        if handle is not None:
            try:
                h4.comm_destroy(handle)
            except Exception:
                pass
        acl.aclrtResetDevice(rank)


def main() -> int:
    p = argparse.ArgumentParser(description="hccl4py zero-copy tensor AllReduce (torch_npu)")
    p.add_argument("--nranks", type=int, default=2)
    p.add_argument("--count", type=int, default=1024)
    args = p.parse_args()

    try:
        import torch  # noqa: F401
        import torch_npu  # noqa: F401
    except ImportError as e:
        print(f"ERROR: this example needs torch_npu. {e}")
        return 1

    import ctypes

    import hccl4py as h4
    from _acl_runtime import ensure_acl

    ensure_acl(0)
    root = h4.get_root_info()
    root_bytes = ctypes.string_at(ctypes.addressof(root), ctypes.sizeof(root))

    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [
        ctx.Process(target=_worker, args=(r, args.nranks, root_bytes, args.count, q))
        for r in range(args.nranks)
    ]
    for proc in procs:
        proc.start()
    rc = 0
    for proc in procs:
        proc.join()
        if proc.exitcode:
            rc = proc.exitcode or 1

    if rc:
        print(f"FAILED (worker exit {rc})")
        return rc

    ok_all = True
    results = []
    while not q.empty():
        rank, got_t, got_l, want, ok = q.get()
        ok_all = ok_all and ok
        results.append((rank, got_t, got_l, want))

    for rank, got_t, got_l, want in sorted(results):
        print(f"rank {rank}: tensor={got_t:.1f} legacy={got_l:.1f} expected={want:.1f}")
    print("PASS" if ok_all else "FAILED")
    return 0 if ok_all else 1


if __name__ == "__main__":
    mp.freeze_support()
    sys.exit(main())
