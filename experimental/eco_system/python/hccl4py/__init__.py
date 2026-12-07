# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""hccl4py — HCCL collective/P2P Python bindings (hccl repo).

Communication-domain APIs come from sister package ``hcomm4py`` (cann/hcomm).
This package imports them at top level (no local ``hccl4py/comm.py``) so ops and
domain share one implementation and one ``libhcomm`` load.
"""

from ._hcomm_dep import ensure_hcomm4py

ensure_hcomm4py()

from .types import (
    HcclResult,
    HcclReduceOp,
    HcclDataType,
    HcclSendRecvType,
    HcclRootInfo,
    HcclCommConfig,
    HcclSendRecvItem,
    HcclError,
    HCCL_ROOT_INFO_BYTES,
    HCCL_COMM_CONFIG_BYTES,
    HCCL_COMM_CONFIG_MAGIC_WORD,
    HCCL_COMM_CONFIG_SIZE_V10,
    HCCL_COMM_CONFIG_SIZE_V11,
    HCCL_COMM_CONFIG_SIZE_V12,
    HCCL_COMM_CONFIG_VERSION_DEFAULT,
    HCCL_COMM_CONFIG_LOGICAL_SIZE_DEFAULT,
)
from hcomm4py.comm import (
    get_root_info,
    comm_config_init,
    comm_init_root_info_config,
    comm_init_cluster_info_config,
    comm_destroy,
    init_rank_config,
    Comm,
    group_start,
    group_end,
    group,
)
from .ops import (
    all_reduce,
    reduce,
    broadcast,
    all_gather,
    all_gather_v,
    scatter,
    reduce_scatter,
    reduce_scatter_v,
    all_to_all,
    all_to_all_v,
    all_to_all_vc,
    send,
    recv,
    batch_send_recv,
    make_send_recv_item,
)

__all__ = [
    "HcclResult",
    "HcclReduceOp",
    "HcclDataType",
    "HcclSendRecvType",
    "HcclRootInfo",
    "HcclCommConfig",
    "HcclSendRecvItem",
    "HcclError",
    "HCCL_ROOT_INFO_BYTES",
    "HCCL_COMM_CONFIG_BYTES",
    "HCCL_COMM_CONFIG_MAGIC_WORD",
    "HCCL_COMM_CONFIG_SIZE_V10",
    "HCCL_COMM_CONFIG_SIZE_V11",
    "HCCL_COMM_CONFIG_SIZE_V12",
    "HCCL_COMM_CONFIG_VERSION_DEFAULT",
    "HCCL_COMM_CONFIG_LOGICAL_SIZE_DEFAULT",
    "get_root_info",
    "comm_config_init",
    "comm_init_root_info_config",
    "comm_init_cluster_info_config",
    "comm_destroy",
    "init_rank_config",
    "Comm",
    "group_start",
    "group_end",
    "group",
    "all_reduce",
    "reduce",
    "broadcast",
    "all_gather",
    "all_gather_v",
    "scatter",
    "reduce_scatter",
    "reduce_scatter_v",
    "all_to_all",
    "all_to_all_v",
    "all_to_all_vc",
    "send",
    "recv",
    "batch_send_recv",
    "make_send_recv_item",
]

from ._version import (  # noqa: E402
    HCCL4PY_VERSION as __version__,
    BUILT_AGAINST_HCCL,
    BUILT_AGAINST_CONFIG_VERSION,
    BUILT_AGAINST_COMM_CONFIG_BYTES,
)

__all__ = __all__ + [
    "BUILT_AGAINST_HCCL",
    "BUILT_AGAINST_CONFIG_VERSION",
    "BUILT_AGAINST_COMM_CONFIG_BYTES",
]
