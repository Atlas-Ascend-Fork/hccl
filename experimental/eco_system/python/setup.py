# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Wheel packaging entry for hccl4py.

Two build flavors:
- default (source wheel, no compiler needed): the ctypes track only;
  HCCL4PY_IMPL=auto keeps working with zero build dependencies.
- ``--cython`` / ``BUILD_CYTHON=1``: also compiles the hot-track extension
  from hccl4py/bindings/*.pyx. Requires Cython + a C++ toolchain; the
  extension links no HCCL library (dlsym at runtime), so only the repo's
  own headers are needed at build time — no CANN installation.
"""

import os
import re
import sys
from pathlib import Path

from setuptools import setup

HERE = Path(__file__).resolve().parent


def _version() -> str:
    # Primary source: the _version module (dev-branch form). Fallback:
    # literal __version__ in __init__ (upstream form).
    vfile = HERE / "hccl4py" / "_version.py"
    if vfile.is_file():
        m = re.search(
            r'^HCCL4PY_VERSION\s*=\s*[\'"]([^\'"]+)[\'"]',
            vfile.read_text(encoding="utf-8"), re.M,
        )
        if m:
            return m.group(1)
    init = HERE / "hccl4py" / "__init__.py"
    m = re.search(r'^__version__\s*=\s*[\'"]([^\'"]+)[\'"]', init.read_text(encoding="utf-8"), re.M)
    if not m:
        raise RuntimeError(f"__version__ not found in {init}")
    return m.group(1)


def _ext_modules():
    if "--cython" not in sys.argv and not os.environ.get("BUILD_CYTHON"):
        return []
    sys.argv = [a for a in sys.argv if a != "--cython"]
    from Cython.Build import cythonize
    from setuptools import Extension

    # cdef extern from "hccl.h" generates compile-time includes AND link-time
    # symbol references — this is a real link, not runtime dlsym. The build
    # needs this repo's headers on the include path; linking against
    # libhccl is expected to come from the CANN toolkit (set
    # HCCL4PY_HCCL_LIB_DIR or add -L via CFLAGS/LDFLAGS if needed).
    return cythonize(
        [
            Extension(
                "hccl4py.bindings.ops",
                [str(HERE / "hccl4py" / "bindings" / "ops.pyx")],
                include_dirs=[str(HERE / "hccl4py" / "bindings"),
                              str(HERE.parents[2] / "include")],
            )
        ],
        compiler_directives={"language_level": "3"},
    )


setup(
    name="hccl4py",
    version=_version(),
    description="HCCL collective/P2P Python bindings (ctypes + optional Cython hot track); requires hcomm4py",
    packages=["hccl4py", "hccl4py.bindings"],
    package_data={"hccl4py": ["py.typed"], "hccl4py.bindings": ["*.pxd"]},
    ext_modules=_ext_modules(),
    python_requires=">=3.8",
    # hcomm4py is delivered from cann/hcomm (same experimental tree). Install that
    # wheel first, or put hcomm/.../python on PYTHONPATH — not published on PyPI.
    install_requires=[],
)
