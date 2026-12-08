# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. Please do not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

/* Stub libhccl for L2 marshalling tests: record what Python handed us.
 *
 * No communication happens. The stub links against nothing HCCL-ish;
 * it only re-declares the 14 stable op symbols plus the domain symbols
 * hccl4py/hcomm4py load, and copies the *values* it receives into a
 * per-process last-call record that the test process reads back via
 * exported getters. Because the stub is compiled against the same
 * headers as the real library, struct layouts (HcclSendRecvItem,
 * HcclCommConfig via hcomm's headers) are laid out by the compiler —
 * a stub that disagrees with the header is a build error, not a
 * runtime surprise.
 *
 * Build (see tests/stub/build_stub.py): one .so, dlopened by the test
 * via LD_PRELOAD-style override (HCCL4PY_HCCL_LIB).
 */

#include <stdint.h>
#include <string.h>

#include "hccl.h"
#include "hccl/hccl_comm.h"

/* ------------------------------------------------------------------ */
/* Last-call records                                                    */
/* ------------------------------------------------------------------ */

typedef struct {
    const void *send;
    const void *recv;
    uint64_t count;
    int data_type;
    int op;
    uint32_t root;
    void *comm;
    void *stream;
} stub_call_t;

static stub_call_t g_last;

static void reset(void)
{
    memset(&g_last, 0, sizeof(g_last));
}

const stub_call_t *stub_last_call(void)
{
    return &g_last;
}

/* ------------------------------------------------------------------ */
/* Ops: every one just records and succeeds                             */
/* ------------------------------------------------------------------ */

HcclResult HcclAllReduce(void *sendBuf, void *recvBuf, uint64_t count,
                         HcclDataType dataType, HcclReduceOp op,
                         HcclComm comm, aclrtStream stream)
{
    reset();
    g_last.send = sendBuf;
    g_last.recv = recvBuf;
    g_last.count = count;
    g_last.data_type = (int)dataType;
    g_last.op = (int)op;
    g_last.comm = comm;
    g_last.stream = stream;
    return HCCL_SUCCESS;
}

HcclResult HcclBroadcast(void *buf, uint64_t count, HcclDataType dataType,
                         uint32_t root, HcclComm comm, aclrtStream stream)
{
    reset();
    g_last.send = buf;
    g_last.count = count;
    g_last.data_type = (int)dataType;
    g_last.root = root;
    g_last.comm = comm;
    g_last.stream = stream;
    return HCCL_SUCCESS;
}

HcclResult HcclReduce(void *sendBuf, void *recvBuf, uint64_t count,
                      HcclDataType dataType, HcclReduceOp op, uint32_t root,
                      HcclComm comm, aclrtStream stream)
{
    reset();
    g_last.send = sendBuf;
    g_last.recv = recvBuf;
    g_last.count = count;
    g_last.data_type = (int)dataType;
    g_last.op = (int)op;
    g_last.root = root;
    g_last.comm = comm;
    g_last.stream = stream;
    return HCCL_SUCCESS;
}

HcclResult HcclSend(void *sendBuf, uint64_t count, HcclDataType dataType,
                    uint32_t destRank, HcclComm comm, aclrtStream stream)
{
    reset();
    g_last.send = sendBuf;
    g_last.count = count;
    g_last.data_type = (int)dataType;
    g_last.root = destRank; /* reuse field; getter names it per-op */
    g_last.comm = comm;
    g_last.stream = stream;
    return HCCL_SUCCESS;
}

HcclResult HcclRecv(void *recvBuf, uint64_t count, HcclDataType dataType,
                    uint32_t srcRank, HcclComm comm, aclrtStream stream)
{
    reset();
    g_last.recv = recvBuf;
    g_last.count = count;
    g_last.data_type = (int)dataType;
    g_last.root = srcRank;
    g_last.comm = comm;
    g_last.stream = stream;
    return HCCL_SUCCESS;
}

/* Sentinel-returning variants for failure-path tests: flip this to make
 * every call return HCCL_E_PARA instead of HCCL_SUCCESS. */
int stub_fail_mode = 0;

static HcclResult maybe_fail(void)
{
    return stub_fail_mode ? HCCL_E_PARA : HCCL_SUCCESS;
}

HcclResult HcclAllGather(void *sendBuf, void *recvBuf, uint64_t sendCount,
                         HcclDataType dataType, HcclComm comm, aclrtStream stream)
{
    reset();
    g_last.send = sendBuf;
    g_last.recv = recvBuf;
    g_last.count = sendCount;
    g_last.data_type = (int)dataType;
    g_last.comm = comm;
    g_last.stream = stream;
    return maybe_fail();
}

/* Remaining ops share the (send, recv, count, dtype, op, comm, stream)
 * shape or are rarely dispatch-critical; record minimal fields. */

HcclResult HcclScatter(void *sendBuf, void *recvBuf, uint64_t recvCount,
                        HcclDataType dataType, uint32_t root, HcclComm comm,
                        aclrtStream stream)
{
    reset();
    g_last.send = sendBuf;
    g_last.recv = recvBuf;
    g_last.count = recvCount;
    g_last.data_type = (int)dataType;
    g_last.root = root;
    g_last.comm = comm;
    g_last.stream = stream;
    return maybe_fail();
}

HcclResult HcclReduceScatter(void *sendBuf, void *recvBuf, uint64_t recvCount,
                              HcclDataType dataType, HcclReduceOp op,
                              HcclComm comm, aclrtStream stream)
{
    reset();
    g_last.send = sendBuf;
    g_last.recv = recvBuf;
    g_last.count = recvCount;
    g_last.data_type = (int)dataType;
    g_last.op = (int)op;
    g_last.comm = comm;
    g_last.stream = stream;
    return maybe_fail();
}

/* V-variants: counts/displs arrive as host pointers — copy the first N
 * entries so tests can assert array contents, not just the pointer. */

uint64_t g_stub_counts[8];
int g_stub_counts_n = 0;

HcclResult HcclAllGatherV(void *sendBuf, uint64_t sendCount, void *recvBuf,
                          const void *recvCounts, const void *recvDispls,
                          HcclDataType dataType, HcclComm comm, aclrtStream stream)
{
    reset();
    g_last.send = sendBuf;
    g_last.recv = recvBuf;
    g_last.count = sendCount;
    g_last.data_type = (int)dataType;
    g_last.comm = comm;
    g_last.stream = stream;
    g_stub_counts_n = (sendCount < 8) ? (int)sendCount : 8;
    for (int i = 0; i < g_stub_counts_n; i++) {
        g_stub_counts[i] = ((const uint64_t *)recvCounts)[i];
    }
    return maybe_fail();
}

HcclResult HcclReduceScatterV(void *sendBuf, const void *sendCounts,
                              const void *sendDispls, void *recvBuf,
                              uint64_t recvCount, HcclDataType dataType,
                              HcclReduceOp op, HcclComm comm, aclrtStream stream)
{
    reset();
    g_last.send = sendBuf;
    g_last.recv = recvBuf;
    g_last.count = recvCount;
    g_last.data_type = (int)dataType;
    g_last.op = (int)op;
    g_last.comm = comm;
    g_last.stream = stream;
    return maybe_fail();
}

HcclResult HcclAlltoAll(const void *sendBuf, uint64_t sendCount,
                        HcclDataType sendType, const void *recvBuf,
                        uint64_t recvCount, HcclDataType recvType,
                        HcclComm comm, aclrtStream stream)
{
    reset();
    g_last.send = sendBuf;
    g_last.recv = recvBuf;
    g_last.count = sendCount;
    g_last.data_type = (int)sendType;
    g_last.root = (uint32_t)recvCount; /* second count slot for tests */
    g_last.op = (int)recvType;
    g_last.comm = comm;
    g_last.stream = stream;
    return maybe_fail();
}

HcclResult HcclAlltoAllV(const void *sendBuf, const void *sendCounts,
                         const void *sdispls, HcclDataType sendType,
                         const void *recvBuf, const void *recvCounts,
                         const void *rdispls, HcclDataType recvType,
                         HcclComm comm, aclrtStream stream)
{
    reset();
    g_last.send = sendBuf;
    g_last.recv = recvBuf;
    g_last.data_type = (int)sendType;
    g_last.op = (int)recvType;
    g_last.comm = comm;
    g_last.stream = stream;
    return maybe_fail();
}

HcclResult HcclAlltoAllVC(const void *sendBuf, const void *sendCountMatrix,
                          HcclDataType sendType, const void *recvBuf,
                          HcclDataType recvType, HcclComm comm,
                          aclrtStream stream)
{
    reset();
    g_last.send = sendBuf;
    g_last.recv = recvBuf;
    g_last.data_type = (int)sendType;
    g_last.op = (int)recvType;
    g_last.comm = comm;
    g_last.stream = stream;
    return maybe_fail();
}

HcclResult HcclBatchSendRecv(HcclSendRecvItem *sendRecvInfo, uint32_t itemNum,
                             HcclComm comm, aclrtStream stream)
{
    reset();
    g_last.send = sendRecvInfo;
    g_last.count = itemNum;
    g_last.comm = comm;
    g_last.stream = stream;
    /* The struct array is where marshalling bugs bite hardest: copy the
     * first item's fields so the test can assert layout agreement. */
    if (sendRecvInfo != NULL && itemNum > 0) {
        g_stub_counts[0] = sendRecvInfo->count;
        g_stub_counts[1] = sendRecvInfo->remoteRank;
        g_stub_counts[2] = (uint64_t)sendRecvInfo->dataType;
        g_stub_counts[3] = (uint64_t)sendRecvInfo->sendRecvType;
        g_stub_counts_n = 4;
    }
    return maybe_fail();
}

/* ------------------------------------------------------------------ */
/* Domain symbols (hcomm4py loads these from libhcomm; we export them  */
/* from the same stub so one override covers both packages).           */
/* ------------------------------------------------------------------ */

void *g_stub_comm_handle = (void *)0xC0FFEE;

HcclResult HcclGetRootInfo(HcclRootInfo *rootInfo)
{
    if (rootInfo == NULL) {
        return HCCL_E_PTR;
    }
    memset(rootInfo->internal, 0xAB, HCCL_ROOT_INFO_BYTES);
    return HCCL_SUCCESS;
}

HcclResult HcclCommInitRootInfoConfig(uint32_t nranks, HcclRootInfo *rootInfo,
                                      uint32_t rank, HcclCommConfig *config,
                                      HcclComm *comm)
{
    if (comm == NULL) {
        return HCCL_E_PTR;
    }
    *comm = g_stub_comm_handle;
    return HCCL_SUCCESS;
}

HcclResult HcclCommInitClusterInfoConfig(const char *clusterInfo, uint32_t rank,
                                         HcclCommConfig *config, HcclComm *comm)
{
    if (comm == NULL) {
        return HCCL_E_PTR;
    }
    *comm = g_stub_comm_handle;
    return HCCL_SUCCESS;
}

HcclResult HcclCommDestroy(HcclComm comm)
{
    (void)comm;
    return HCCL_SUCCESS;
}

/* Group symbols (experimental): record open/close for fusion tests. */
int g_stub_group_depth = 0;

HcclResult HcclGroupStart(void)
{
    g_stub_group_depth++;
    return HCCL_SUCCESS;
}

HcclResult HcclGroupEnd(void)
{
    g_stub_group_depth--;
    return HCCL_SUCCESS;
}
