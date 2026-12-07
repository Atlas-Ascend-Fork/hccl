# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. Please do not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Implementation track selection: cython (hot track) vs ctypes (fallback).

Selection order (mirrors the nccl4py dlsym-weak-link philosophy: a missing
compiled extension must degrade, never crash):

    HCCL4PY_IMPL=cython  → require the compiled extension (fail loudly)
    HCCL4PY_IMPL=auto    → use the extension if importable, else ctypes
    HCCL4PY_IMPL=ctypes  → always the script track
    unset                → auto

The chosen track is exposed as ``ACTIVE_IMPL`` for introspection and for
the L4 baseline env fingerprint. Both tracks share validation
(hccl4py._validate) and the same calling convention in ops.py, so switching
is a no-op for callers — equivalence is enforced by the L2 stub tests.
"""

from __future__ import annotations

import os

_IMPL = os.environ.get("HCCL4PY_IMPL", "auto").strip().lower()
if _IMPL not in ("auto", "cython", "ctypes"):
    raise RuntimeError(
        f"HCCL4PY_IMPL must be auto|cython|ctypes, got {os.environ['HCCL4PY_IMPL']!r}"
    )

ACTIVE_IMPL: str
_ops_cython = None

if _IMPL in ("auto", "cython"):
    try:
        from hccl4py.bindings import ops as _ops_cython  # noqa: F401
        ACTIVE_IMPL = "cython"
    except ImportError as exc:
        if _IMPL == "cython":
            raise RuntimeError(
                "HCCL4PY_IMPL=cython but hccl4py.bindings._ops is not built; "
                "run `make build` (or python setup.py build_ext --inplace) "
                f"first — import error was: {exc}"
            ) from exc
        ACTIVE_IMPL = "ctypes"

if _IMPL == "ctypes":
    ACTIVE_IMPL = "ctypes"


def get_ops_impl():
    """Return the module implementing the hot path for ops.

    ``None`` means the ctypes track: ops.py falls back to its existing
    ``_bindings.py`` path (kept intact for one release window).
    """
    return _ops_cython


__all__ = ["ACTIVE_IMPL", "get_ops_impl"]
