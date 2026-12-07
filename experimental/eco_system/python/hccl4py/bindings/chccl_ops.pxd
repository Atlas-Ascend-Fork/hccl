# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. Please do not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""C declarations for the stable hccl ops surface (hot track, Cython).

Hand-written equivalent of nccl4py's generated cynccl.pxd: each stable
symbol declared once, mirroring include/hccl.h verbatim. The 14 collectives
here plus the 5 domain calls in ch_hccl_domain.pxd (hcomm4py) make up the
hot track; experimental APIs (elastic comm, group enqueue helpers) stay on
the ctypes track by design.

Conventions (mirroring nccl4py):
- ``except? -1`` lets a non-zero HcclResult raise in Python instead of
  leaking error codes to callers.
- ``nogil`` releases the GIL for the duration of every call.
- Handles are void* (HcclComm, aclrtStream) — same ABI as the ctypes track.
"""

cdef extern from "hccl.h":
    # ---- result / handle / enum types (from hccl_types.h via hccl.h) ----
    ctypedef enum HcclResult:
        HCCL_SUCCESS
    ctypedef void* HcclComm
    ctypedef void* aclrtStream
    ctypedef enum HcclDataType:
        HCCL_DATA_TYPE_INT8
        HCCL_DATA_TYPE_INT16
        HCCL_DATA_TYPE_INT32
        HCCL_DATA_TYPE_FP16
        HCCL_DATA_TYPE_FP32
        HCCL_DATA_TYPE_INT64
        HCCL_DATA_TYPE_UINT64
        HCCL_DATA_TYPE_UINT8
        HCCL_DATA_TYPE_BF16
        HCCL_DATA_TYPE_RESERVED
    ctypedef enum HcclReduceOp:
        HCCL_REDUCE_SUM
        HCCL_REDUCE_PROD
        HCCL_REDUCE_MAX
        HCCL_REDUCE_MIN
        HCCL_REDUCE_RESERVED
    ctypedef enum HcclSendRecvType:
        HCCL_SEND
        HCCL_RECV
    ctypedef struct HcclSendRecvItem:
        HcclSendRecvType sendRecvType
        void* buf
        unsigned long long count
        HcclDataType dataType
        unsigned int remoteRank

    # ---- 14 stable collective / p2p ops (signatures verbatim from hccl.h) ----
    HcclResult HcclAllReduce(void* sendBuf, void* recvBuf,
                             unsigned long long count,
                             HcclDataType dataType, HcclReduceOp op,
                             HcclComm comm, aclrtStream stream) nogil
    HcclResult HcclBroadcast(void* buf, unsigned long long count,
                             HcclDataType dataType, unsigned int root,
                             HcclComm comm, aclrtStream stream) nogil
    HcclResult HcclReduce(void* sendBuf, void* recvBuf,
                          unsigned long long count,
                          HcclDataType dataType, HcclReduceOp op,
                          unsigned int root, HcclComm comm,
                          aclrtStream stream) nogil
    HcclResult HcclAllGather(void* sendBuf, void* recvBuf,
                             unsigned long long sendCount,
                             HcclDataType dataType, HcclComm comm,
                             aclrtStream stream) nogil
    HcclResult HcclAllGatherV(void* sendBuf, unsigned long long sendCount,
                              void* recvBuf, const void* recvCounts,
                              const void* recvDispls, HcclDataType dataType,
                              HcclComm comm, aclrtStream stream) nogil
    HcclResult HcclScatter(void* sendBuf, void* recvBuf,
                           unsigned long long recvCount,
                           HcclDataType dataType, unsigned int root,
                           HcclComm comm, aclrtStream stream) nogil
    HcclResult HcclReduceScatter(void* sendBuf, void* recvBuf,
                                 unsigned long long recvCount,
                                 HcclDataType dataType, HcclReduceOp op,
                                 HcclComm comm, aclrtStream stream) nogil
    HcclResult HcclReduceScatterV(void* sendBuf, const void* sendCounts,
                                   const void* sendDispls, void* recvBuf,
                                   unsigned long long recvCount,
                                   HcclDataType dataType, HcclReduceOp op,
                                   HcclComm comm,
                                   aclrtStream stream) nogil
    HcclResult HcclAlltoAll(const void* sendBuf, unsigned long long sendCount,
                            HcclDataType sendType, const void* recvBuf,
                            unsigned long long recvCount,
                            HcclDataType recvType, HcclComm comm,
                            aclrtStream stream) nogil
    HcclResult HcclAlltoAllV(const void* sendBuf, const void* sendCounts,
                             const void* sdispls, HcclDataType sendType,
                             const void* recvBuf, const void* recvCounts,
                             const void* rdispls, HcclDataType recvType,
                             HcclComm comm,
                             aclrtStream stream) nogil
    HcclResult HcclAlltoAllVC(const void* sendBuf, const void* sendCountMatrix,
                              HcclDataType sendType, const void* recvBuf,
                              HcclDataType recvType, HcclComm comm,
                              aclrtStream stream) nogil
    HcclResult HcclSend(void* sendBuf, unsigned long long count,
                        HcclDataType dataType, unsigned int destRank,
                        HcclComm comm, aclrtStream stream) nogil
    HcclResult HcclRecv(void* recvBuf, unsigned long long count,
                        HcclDataType dataType, unsigned int srcRank,
                        HcclComm comm, aclrtStream stream) nogil
    HcclResult HcclBatchSendRecv(HcclSendRecvItem* sendRecvInfo,
                                 unsigned int itemNum, HcclComm comm,
                                 aclrtStream stream) nogil
