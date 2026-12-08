# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. Please do not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""L4 performance baseline generator: message ladder + loop pressure + group fusion.

Produces a machine-comparable JSON baseline (stdout or --out file) with the
three measurement faces used for regression gating:

  grid    : all_reduce latency across the message ladder (1KB..64MB)
  loop    : host-side cost per op under sustained enqueue (no payload wait)
  group   : N small ops launched independently vs inside one group() window

Every result carries the three mandatory context fields (baseline rule):
base environment (device / CANN / ranks) + payload size + impl tag.

USAGE (2-rank NPU host):
python run_baseline.py [--out perf_baseline.json] [--ranks 2]

Exit code 0 on success. The JSON is compared by CI nightly; any entry
degrading >10% vs the stored baseline is reported (release-gating, not
per-commit gating: measurement noise is +/-10% normally).
"""

import argparse
import ctypes
import json
import multiprocessing as mp
import sys
from time import perf_counter

import os

_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
_EXAMPLES_ROOT = os.path.abspath(os.path.join(_TESTS_DIR, "..", "examples"))
for _p in (_TESTS_DIR, _EXAMPLES_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from _platform import detect_chip  # noqa: E402

LADDER = [1024, 65536, 1048576, 67108864]  # 1KB / 64KB / 1MB / 64MB payloads
LOOP_OPS = 1000
GROUP_OPS = 32
GROUP_BYTES = 1024


def _worker(rank, ranks, root_bytes, result_q):
    import hccl4py as h4

    ACL_MEM_MALLOC_HUGE_FIRST = 0
    ACL_MEMCPY_HOST_TO_DEVICE = 1
    from _acl_runtime import ensure_acl

    acl = ensure_acl(rank)
    stream = None
    handle = None
    buf = None
    try:
        stream = ctypes.c_void_p()
        if acl.aclrtCreateStream(ctypes.byref(stream)) != 0:
            raise RuntimeError("aclrtCreateStream failed")
        root = h4.HcclRootInfo()
        ctypes.memmove(ctypes.addressof(root), root_bytes, len(root_bytes))
        cfg = h4.comm_config_init()
        handle = h4.comm_init_root_info_config(ranks, root, rank, config=cfg)

        fp32 = h4.HcclDataType.FP32
        max_bytes = LADDER[-1]

        # One max-size buffer reused across ladder (payload content is
        # irrelevant to latency; correctness is checked only in the group face).
        host = (ctypes.c_float * (max_bytes // 4))(*[1.0] * (max_bytes // 4))
        buf = ctypes.c_void_p()
        if acl.aclrtMalloc(ctypes.byref(buf), max_bytes, ACL_MEM_MALLOC_HUGE_FIRST) != 0:
            raise RuntimeError("aclrtMalloc failed")
        if acl.aclrtMemcpy(buf, max_bytes, host, max_bytes, ACL_MEMCPY_HOST_TO_DEVICE) != 0:
            raise RuntimeError("aclrtMemcpy H2D failed")

        def sync():
            if acl.aclrtSynchronizeStream(stream) != 0:
                raise RuntimeError("sync failed")

        # --- Face 1: message ladder (median of 5 runs, 2 warmup) ---
        grid = {}
        for nbytes in LADDER:
            count = nbytes // 4
            sync()
            for _ in range(2):  # warmup
                h4.all_reduce(handle, buf, recv_buf=buf, count=count, data_type=fp32, reduce_op=0, stream=stream)
            sync()
            times = []
            for _ in range(5):
                t0 = perf_counter()
                h4.all_reduce(handle, buf, recv_buf=buf, count=count, data_type=fp32, reduce_op=0, stream=stream)
                sync()
                times.append(perf_counter() - t0)
            grid[f"{nbytes}"] = round(sorted(times)[2] * 1e6, 2)  # median us

        # --- Face 2: loop pressure (host cost per op, 1KB payloads) ---
        count = 1024 // 4
        sync()
        t0 = perf_counter()
        for _ in range(LOOP_OPS):
            h4.all_reduce(handle, buf, recv_buf=buf, count=count, data_type=fp32, reduce_op=0, stream=stream)
        sync()
        loop_us = round((perf_counter() - t0) / LOOP_OPS * 1e6, 2)

        # --- Face 3: group fusion (independent vs grouped, correctness-checked) ---
        count = GROUP_BYTES // 4
        sync()
        t0 = perf_counter()
        for _ in range(GROUP_OPS):
            h4.all_reduce(handle, buf, recv_buf=buf, count=count, data_type=fp32, reduce_op=0, stream=stream)
        sync()
        plain_us = (perf_counter() - t0) / GROUP_OPS * 1e6

        sync()
        t0 = perf_counter()
        with h4.group():
            for _ in range(GROUP_OPS):
                h4.all_reduce(handle, buf, recv_buf=buf, count=count, data_type=fp32, reduce_op=0, stream=stream)
        sync()
        grouped_us = (perf_counter() - t0) / GROUP_OPS * 1e6

        # Correctness: in-place AllReduce(SUM) over a 1.0-initialized buffer
        # is multiplicative — k calls yield ranks**k. Reset the buffer
        # before the group face so the count is exactly 2*GROUP_OPS.
        back = (ctypes.c_float * count)()
        if acl.aclrtMemcpy(back, GROUP_BYTES, buf, GROUP_BYTES, 2) != 0:
            raise RuntimeError("D2H failed")
        expected = float(ranks) ** (2 * GROUP_OPS)
        if abs(float(back[0]) - expected) > 1e-3 * expected:
            raise RuntimeError(f"group result wrong: {back[0]} != {expected}")

        result_q.put({
            "rank": rank,
            "grid": grid,
            "loop_us_per_op": loop_us,
            "group": {
                "plain_us_per_op": round(plain_us, 2),
                "grouped_us_per_op": round(grouped_us, 2),
                "speedup": round(plain_us / grouped_us, 2) if grouped_us > 0 else None,
            },
        })
    finally:
        if buf:
            acl.aclrtFree(buf)
        if stream:
            acl.aclrtDestroyStream(stream)
        if handle is not None:
            try:
                h4.comm_destroy(handle)
            except Exception:
                pass
        acl.aclrtResetDevice(rank)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ranks", type=int, default=2)
    ap.add_argument("--out", default=None, help="write JSON here (default: print)")
    args = ap.parse_args()

    import hccl4py as h4
    from _acl_runtime import ensure_acl

    ensure_acl(0)
    root = h4.get_root_info()
    root_bytes = ctypes.string_at(ctypes.addressof(root), ctypes.sizeof(root))

    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [
        ctx.Process(target=_worker, args=(r, args.ranks, root_bytes, q))
        for r in range(args.ranks)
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

    # Aggregate: rank 0's numbers are the baseline (all ranks symmetric).
    base = None
    while not q.empty():
        r = q.get()
        if r["rank"] == 0:
            base = r

    try:
        chip = detect_chip()
    except (RuntimeError, OSError):
        chip = "unknown"
    impl = "ctypes"  # HCCL4PY_IMPL tagging when the cython track lands
    out = {
        "env": {
            "device": chip,
            "cann": "see BUILT_AGAINST_HCCL in hccl4py._version",
            "ranks": args.ranks,
            "impl": impl,
        },
        "grid": base["grid"],
        "loop": {"ops": LOOP_OPS, "us_per_op": base["loop_us_per_op"]},
        "group": {**base["group"], "ops": GROUP_OPS, "bytes": GROUP_BYTES},
    }
    text = json.dumps(out, indent=2)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")
        print(f"baseline written: {args.out}")
    print(text)
    return 0


if __name__ == "__main__":
    mp.freeze_support()
    sys.exit(main())
