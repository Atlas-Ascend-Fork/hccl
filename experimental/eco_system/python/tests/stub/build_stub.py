# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. Please do not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Build the L2 stub library (tests/stub/libstub_hccl.so).

Compiles stub_hccl.c against the repository's own headers — no CANN
installation needed. The resulting .so exports the same symbols the
bindings load, so pointing HCCL4PY_HCCL_LIB at it (plus the domain
loader) gives us a full fake backend whose records we can assert.

Run from the python tree:  python tests/stub/build_stub.py
Skipped silently when no C compiler exists (mirrors the offsetof probe
skip semantics); the marshalling tests skip in that case too.
"""

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY_TREE = HERE.parents[1]
HCCL_REPO = PY_TREE.parents[2]          # .../hccl
HCOMM_REPO = HCCL_REPO.parent / "hcomm"

SRC = HERE / "stub_hccl.c"
OUT = HERE / "libstub_hccl.so"


def find_compiler():
    for cc in ("cc", "gcc", "clang"):
        if shutil.which(cc):
            return cc
    return None


def main() -> int:
    cc = find_compiler()
    if cc is None:
        print("SKIP: no C compiler found (cc/gcc/clang); L2 stub tests will skip")
        return 0

    includes = [
        f"-I{HCCL_REPO / 'include'}",
        f"-I{HCOMM_REPO / 'include'}",
    ]
    cmd = [
        cc, "-shared", "-fPIC", "-O1",
        *includes,
        str(SRC),
        "-o", str(OUT),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        print("stub build FAILED:")
        print(proc.stderr[:2000])
        return 1
    print(f"stub built: {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
