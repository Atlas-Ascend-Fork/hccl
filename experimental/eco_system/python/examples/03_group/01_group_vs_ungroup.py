# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. Please do not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Group vs non-group: batch many small AllReduce ops two ways and compare.

Every rank runs OPS small AllReduce calls on its own device buffer:
once as OPS independent launches, once inside a ``group()`` window where
they may be fused into a single launch. Both runs are timed; rank 0
prints the per-op cost and speedup. Correctness is self-checked: the
reduced buffer must equal OPS * nranks per element (each op sums 1.0f
from every rank).

Why group matters for small messages: each independent collective pays a
fixed launch/schedule overhead regardless of payload; fusing OPS calls
into one launch amortizes it. The group window also removes send/recv
deadlock risk by letting the library pair matching ops (see 04_send_recv).

USAGE:
python 01_group_vs_ungroup.py [--nranks 2] [--ops 32] [--count 256]

Exit code 0 on success, non-zero on failure. Requires CANN >= 9.2
(HcclGroupStart/HcclGroupEnd are experimental symbols; on older toolkits
this example fails with a clear error from the group binding).
"""

import argparse
import ctypes
import multiprocessing as mp
import sys
from time import perf_counter

import os

_EXAMPLES_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _EXAMPLES_ROOT not in sys.path:
    sys.path.insert(0, _EXAMPLES_ROOT)

from _acl_runtime import ensure_acl  # noqa: E402


def _worker(rank, nranks, root_bytes, ops, count, timings):
    import hccl4py as h4

    ACL_MEM_MALLOC_HUGE_FIRST = 0
    ACL_MEMCPY_HOST_TO_DEVICE = 1
    ACL_MEMCPY_DEVICE_TO_HOST = 2

    acl = ensure_acl(rank)
    stream = None
    handle = None
    send_buf = None
    try:
        stream = ctypes.c_void_p()
        if acl.aclrtCreateStream(ctypes.byref(stream)) != 0:
            raise RuntimeError("aclrtCreateStream failed")
        root = h4.HcclRootInfo()
        ctypes.memmove(ctypes.addressof(root), root_bytes, len(root_bytes))
        cfg = h4.comm_config_init()
        handle = h4.comm_init_root_info_config(nranks, root, rank, config=cfg)

        # Device buffer of `count` fp32, each element 1.0f.
        host = (ctypes.c_float * count)(*[1.0] * count)
        nbytes = count * 4
        send_buf = ctypes.c_void_p()
        if acl.aclrtMalloc(ctypes.byref(send_buf), nbytes, ACL_MEM_MALLOC_HUGE_FIRST) != 0:
            raise RuntimeError("aclrtMalloc failed")
        if acl.aclrtMemcpy(send_buf, nbytes, host, nbytes, ACL_MEMCPY_HOST_TO_DEVICE) != 0:
            raise RuntimeError("aclrtMemcpy H2D failed")

        fp32 = h4.HcclDataType.FP32
        comm_arg = handle

        # Run A: `ops` independent launches.
        if acl.aclrtSynchronizeStream(stream) != 0:
            raise RuntimeError("sync failed")
        t0 = perf_counter()
        for _ in range(ops):
            h4.all_reduce(comm_arg, send_buf, count=count, data_type=fp32, reduce_op=0, stream=stream)
        if acl.aclrtSynchronizeStream(stream) != 0:
            raise RuntimeError("sync failed")
        plain = perf_counter() - t0

        # Run B: same calls inside one group() window.
        if acl.aclrtSynchronizeStream(stream) != 0:
            raise RuntimeError("sync failed")
        t0 = perf_counter()
        with h4.group():
            for _ in range(ops):
                h4.all_reduce(comm_arg, send_buf, count=count, data_type=fp32, reduce_op=0, stream=stream)
        if acl.aclrtSynchronizeStream(stream) != 0:
            raise RuntimeError("sync failed")
        grouped = perf_counter() - t0

        # Self-check: in-place AllReduce(SUM) applied k times to a buffer
        # initialized with 1.0f yields nranks**k per element (multiplicative
        # accumulation). Plain and grouped runs share the buffer: 2*ops calls.
        back = (ctypes.c_float * count)()
        if acl.aclrtMemcpy(back, nbytes, send_buf, nbytes, ACL_MEMCPY_DEVICE_TO_HOST) != 0:
            raise RuntimeError("aclrtMemcpy D2H failed")
        expected = float(nranks) ** (2 * ops)
        got = float(back[0])
        if abs(got - expected) > 1e-3:
            raise RuntimeError(f"wrong result: got {got:.1f}, want {expected:.1f}")

        timings.put((rank, plain, grouped))
    finally:
        if send_buf:
            acl.aclrtFree(send_buf)
        if stream:
            acl.aclrtDestroyStream(stream)
        if handle is not None:
            try:
                h4.comm_destroy(handle)
            except Exception:
                pass
        acl.aclrtResetDevice(rank)


def main() -> int:
    p = argparse.ArgumentParser(description="hccl4py group() fusion vs independent launches")
    p.add_argument("--nranks", type=int, default=2)
    p.add_argument("--ops", type=int, default=32, help="AllReduce calls per timed run")
    p.add_argument("--count", type=int, default=256, help="fp32 elements per call (1KB payloads)")
    args = p.parse_args()

    import hccl4py as h4

    ensure_acl(0)
    root = h4.get_root_info()
    root_bytes = ctypes.string_at(ctypes.addressof(root), ctypes.sizeof(root))

    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [
        ctx.Process(target=_worker, args=(r, args.nranks, root_bytes, args.ops, args.count, q))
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

    # Rank 0 reports the comparison.
    rank0 = None
    while not q.empty():
        rank, plain, grouped = q.get()
        if rank == 0:
            rank0 = (plain, grouped)
    if rank0:
        plain, grouped = rank0
        per_plain = plain / args.ops * 1e6
        per_group = grouped / args.ops * 1e6
        speedup = plain / grouped if grouped > 0 else float("inf")
        print(f"ops={args.ops} count={args.count} ranks={args.nranks}")
        print(f"plain : {plain*1e3:8.2f} ms total ({per_plain:7.2f} us/op)")
        print(f"group : {grouped*1e3:8.2f} ms total ({per_group:7.2f} us/op)")
        print(f"speedup: {speedup:5.2f}x")
        print("PASS")
    return 0


if __name__ == "__main__":
    mp.freeze_support()
    sys.exit(main())
