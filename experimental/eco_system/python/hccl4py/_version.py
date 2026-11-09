# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. Please do not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Version pinning for hccl4py: which headers this binding was built against.

See hcomm4py._version for the shared governance note. hccl4py binds the ops
side (hccl.h) and re-exports the domain-side config facts from hcomm4py;
keep the two BUILT_AGAINST_* values in lockstep.
"""

from __future__ import annotations

HCCL4PY_VERSION = "0.1.0"

# HCCL toolkit version whose headers this binding was registered against.
BUILT_AGAINST_HCCL = "9.2"

# Config ABI facts re-exported from hcomm4py (single source: hcomm4py._version).
try:
    from hcomm4py._version import (  # noqa: F401
        BUILT_AGAINST_CONFIG_VERSION,
        BUILT_AGAINST_COMM_CONFIG_BYTES,
    )
except ImportError:  # sibling-checkout fallback handled by _hcomm_dep at import time
    BUILT_AGAINST_CONFIG_VERSION = 12
    BUILT_AGAINST_COMM_CONFIG_BYTES = 2304
