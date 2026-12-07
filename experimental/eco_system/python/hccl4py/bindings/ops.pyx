# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. Please do not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Thin Cython wrappers for the stable hccl ops surface.

Every function here is the minimal typed shim over the .pxd declaration:
validate nothing (validation lives in hccl4py._validate, shared with the
ctypes track), pass through, and let ``except? -1`` turn error codes into
Python exceptions. Mirrors the calling convention of hccl4py._bindings so
ops.py can dispatch to either track unchanged.

This module is compiled by setup.py into ``hccl4py.bindings._ops``. The
ctypes track (hccl4py/_bindings.py) remains the fallback when no compiled
extension is present — see hccl4py/_native.py.
"""

from hccl4py.bindings.chccl_ops cimport (
    HcclResult,
    HcclComm,
    aclrtStream,
    HcclDataType,
    HcclReduceOp,
    HcclSendRecvItem,
    HcclAllReduce,
    HcclBroadcast,
    HcclReduce,
    HcclAllGather,
    HcclAllGatherV,
    HcclScatter,
    HcclReduceScatter,
    HcclReduceScatterV,
    HcclAlltoAll,
    HcclAlltoAllV,
    HcclAlltoAllVC,
    HcclSend,
    HcclRecv,
    HcclBatchSendRecv,
)


def all_reduce(send, recv, count, data_type, op, comm, stream):
    """Hot-track AllReduce: same contract as hccl4py.ops.all_reduce fast path.

    Arguments arrive already normalized by ops.py (ints for pointers,
    int enum values, opaque int handles); validation is shared with the
    ctypes track in hccl4py._validate.
    """
    cdef HcclResult rc
    cdef void* send_ptr = <void*><unsigned long long> send
    cdef void* recv_ptr = <void*><unsigned long long> recv
    cdef unsigned long long n = <unsigned long long> count
    cdef HcclComm handle = <HcclComm><unsigned long long> comm
    cdef aclrtStream stm = <aclrtStream><unsigned long long> stream
    cdef HcclDataType dt = <HcclDataType> data_type
    cdef HcclReduceOp red = <HcclReduceOp> op
    with nogil:
        rc = HcclAllReduce(send_ptr, recv_ptr, n, dt, red, handle, stm)
    if rc != 0:  # HCCL_SUCCESS
        raise OSError(rc, "HcclAllReduce")
    return 0


def broadcast(buf, count, data_type, root, comm, stream):
    """Hot-track HcclBroadcast: single in/out buffer (matches hccl.h)."""
    cdef HcclResult rc
    cdef void* buf_ptr = <void*><unsigned long long> buf
    cdef unsigned long long n = <unsigned long long> count
    cdef HcclComm handle = <HcclComm><unsigned long long> comm
    cdef aclrtStream stm = <aclrtStream><unsigned long long> stream
    cdef HcclDataType dt = <HcclDataType> data_type
    cdef unsigned int rt = <unsigned int> root
    with nogil:
        rc = HcclBroadcast(buf_ptr, n, dt, rt, handle, stm)
    if rc != 0:
        raise OSError(rc, "HcclBroadcast")
    return 0



def reduce(send, recv, count, data_type, op, root, comm, stream):
    """Hot-track HcclReduce: same contract as the ctypes track fast path."""
    cdef HcclResult rc
    cdef void* send_ptr = <void*><unsigned long long> send
    cdef void* recv_ptr = <void*><unsigned long long> recv
    cdef unsigned long long n = <unsigned long long> count
    cdef HcclComm handle = <HcclComm><unsigned long long> comm
    cdef aclrtStream stm = <aclrtStream><unsigned long long> stream
    cdef HcclDataType dt = <HcclDataType> data_type
    cdef HcclReduceOp red = <HcclReduceOp> op
    cdef unsigned int rt = <unsigned int> root
    with nogil:
        rc = HcclReduce(send_ptr, recv_ptr, n, dt, red, rt, handle, stm)
    if rc != 0:
        raise OSError(rc, "HcclReduce")
    return 0



def all_gather(send, recv, count, data_type, comm, stream):
    """Hot-track HcclAllGather: same contract as the ctypes track fast path."""
    cdef HcclResult rc
    cdef void* send_ptr = <void*><unsigned long long> send
    cdef void* recv_ptr = <void*><unsigned long long> recv
    cdef unsigned long long n = <unsigned long long> count
    cdef HcclComm handle = <HcclComm><unsigned long long> comm
    cdef aclrtStream stm = <aclrtStream><unsigned long long> stream
    cdef HcclDataType dt = <HcclDataType> data_type
    with nogil:
        rc = HcclAllGather(send_ptr, recv_ptr, n, dt, handle, stm)
    if rc != 0:
        raise OSError(rc, "HcclAllGather")
    return 0



def scatter(send, recv, count, data_type, root, comm, stream):
    """Hot-track HcclScatter: same contract as the ctypes track fast path."""
    cdef HcclResult rc
    cdef void* send_ptr = <void*><unsigned long long> send
    cdef void* recv_ptr = <void*><unsigned long long> recv
    cdef unsigned long long n = <unsigned long long> count
    cdef HcclComm handle = <HcclComm><unsigned long long> comm
    cdef aclrtStream stm = <aclrtStream><unsigned long long> stream
    cdef HcclDataType dt = <HcclDataType> data_type
    cdef unsigned int rt = <unsigned int> root
    with nogil:
        rc = HcclScatter(send_ptr, recv_ptr, n, dt, rt, handle, stm)
    if rc != 0:
        raise OSError(rc, "HcclScatter")
    return 0



def reduce_scatter(send, recv, count, data_type, op, comm, stream):
    """Hot-track HcclReduceScatter: same contract as the ctypes track fast path."""
    cdef HcclResult rc
    cdef void* send_ptr = <void*><unsigned long long> send
    cdef void* recv_ptr = <void*><unsigned long long> recv
    cdef unsigned long long n = <unsigned long long> count
    cdef HcclComm handle = <HcclComm><unsigned long long> comm
    cdef aclrtStream stm = <aclrtStream><unsigned long long> stream
    cdef HcclDataType dt = <HcclDataType> data_type
    cdef HcclReduceOp red = <HcclReduceOp> op
    with nogil:
        rc = HcclReduceScatter(send_ptr, recv_ptr, n, dt, red, handle, stm)
    if rc != 0:
        raise OSError(rc, "HcclReduceScatter")
    return 0


def all_gather_v(send, send_count, recv, recv_counts, recv_displs, data_type, comm, stream):
    """Hot-track HcclAllGatherV."""
    cdef HcclResult rc
    cdef void* send_ptr = <void*><unsigned long long> send
    cdef unsigned long long sc = <unsigned long long> send_count
    cdef void* recv_ptr = <void*><unsigned long long> recv
    cdef void* counts_ptr = <void*><unsigned long long> recv_counts
    cdef void* displs_ptr = <void*><unsigned long long> recv_displs
    cdef HcclComm handle = <HcclComm><unsigned long long> comm
    cdef aclrtStream stm = <aclrtStream><unsigned long long> stream
    cdef HcclDataType dt = <HcclDataType> data_type
    with nogil:
        rc = HcclAllGatherV(send_ptr, sc, recv_ptr, counts_ptr, displs_ptr, dt, handle, stm)
    if rc != 0:
        raise OSError(rc, "HcclAllGatherV")
    return 0


def reduce_scatter_v(send, send_counts, send_displs, recv, recv_count, data_type, op, comm, stream):
    """Hot-track HcclReduceScatterV."""
    cdef HcclResult rc
    cdef void* send_ptr = <void*><unsigned long long> send
    cdef void* counts_ptr = <void*><unsigned long long> send_counts
    cdef void* displs_ptr = <void*><unsigned long long> send_displs
    cdef void* recv_ptr = <void*><unsigned long long> recv
    cdef unsigned long long n = <unsigned long long> recv_count
    cdef HcclComm handle = <HcclComm><unsigned long long> comm
    cdef aclrtStream stm = <aclrtStream><unsigned long long> stream
    cdef HcclDataType dt = <HcclDataType> data_type
    cdef HcclReduceOp red = <HcclReduceOp> op
    with nogil:
        rc = HcclReduceScatterV(send_ptr, counts_ptr, displs_ptr, recv_ptr, n, dt, red, handle, stm)
    if rc != 0:
        raise OSError(rc, "HcclReduceScatterV")
    return 0


def all_to_all(send, send_count, send_type, recv, recv_count, recv_type, comm, stream):
    """Hot-track HcclAlltoAll."""
    cdef HcclResult rc
    cdef void* send_ptr = <void*><unsigned long long> send
    cdef unsigned long long sc = <unsigned long long> send_count
    cdef void* recv_ptr = <void*><unsigned long long> recv
    cdef unsigned long long rc_n = <unsigned long long> recv_count
    cdef HcclComm handle = <HcclComm><unsigned long long> comm
    cdef aclrtStream stm = <aclrtStream><unsigned long long> stream
    cdef HcclDataType sdt = <HcclDataType> send_type
    cdef HcclDataType rdt = <HcclDataType> recv_type
    with nogil:
        rc = HcclAlltoAll(send_ptr, sc, sdt, recv_ptr, rc_n, rdt, handle, stm)
    if rc != 0:
        raise OSError(rc, "HcclAlltoAll")
    return 0


def all_to_all_v(send, send_counts, sdispls, send_type, recv, recv_counts, rdispls, recv_type, comm, stream):
    """Hot-track HcclAlltoAllV."""
    cdef HcclResult rc
    cdef void* send_ptr = <void*><unsigned long long> send
    cdef void* sc_ptr = <void*><unsigned long long> send_counts
    cdef void* sd_ptr = <void*><unsigned long long> sdispls
    cdef void* recv_ptr = <void*><unsigned long long> recv
    cdef void* rcounts_ptr = <void*><unsigned long long> recv_counts
    cdef void* rd_ptr = <void*><unsigned long long> rdispls
    cdef HcclComm handle = <HcclComm><unsigned long long> comm
    cdef aclrtStream stm = <aclrtStream><unsigned long long> stream
    cdef HcclDataType sdt = <HcclDataType> send_type
    cdef HcclDataType rdt = <HcclDataType> recv_type
    with nogil:
        rc = HcclAlltoAllV(send_ptr, sc_ptr, sd_ptr, sdt, recv_ptr, rcounts_ptr, rd_ptr, rdt, handle, stm)
    if rc != 0:
        raise OSError(rc, "HcclAlltoAllV")
    return 0


def all_to_all_vc(send, send_count_matrix, send_type, recv, recv_type, comm, stream):
    """Hot-track HcclAlltoAllVC."""
    cdef HcclResult rc
    cdef void* send_ptr = <void*><unsigned long long> send
    cdef void* scm_ptr = <void*><unsigned long long> send_count_matrix
    cdef void* recv_ptr = <void*><unsigned long long> recv
    cdef HcclComm handle = <HcclComm><unsigned long long> comm
    cdef aclrtStream stm = <aclrtStream><unsigned long long> stream
    cdef HcclDataType sdt = <HcclDataType> send_type
    cdef HcclDataType rdt = <HcclDataType> recv_type
    with nogil:
        rc = HcclAlltoAllVC(send_ptr, scm_ptr, sdt, recv_ptr, rdt, handle, stm)
    if rc != 0:
        raise OSError(rc, "HcclAlltoAllVC")
    return 0


def send(send_buf, count, data_type, dest_rank, comm, stream):
    """Hot-track HcclSend."""
    cdef HcclResult rc
    cdef void* send_ptr = <void*><unsigned long long> send_buf
    cdef unsigned long long n = <unsigned long long> count
    cdef HcclComm handle = <HcclComm><unsigned long long> comm
    cdef aclrtStream stm = <aclrtStream><unsigned long long> stream
    cdef HcclDataType dt = <HcclDataType> data_type
    cdef unsigned int dr = <unsigned int> dest_rank
    with nogil:
        rc = HcclSend(send_ptr, n, dt, dr, handle, stm)
    if rc != 0:
        raise OSError(rc, "HcclSend")
    return 0


def recv(recv_buf, count, data_type, src_rank, comm, stream):
    """Hot-track HcclRecv."""
    cdef HcclResult rc
    cdef void* recv_ptr = <void*><unsigned long long> recv_buf
    cdef unsigned long long n = <unsigned long long> count
    cdef HcclComm handle = <HcclComm><unsigned long long> comm
    cdef aclrtStream stm = <aclrtStream><unsigned long long> stream
    cdef HcclDataType dt = <HcclDataType> data_type
    cdef unsigned int sr = <unsigned int> src_rank
    with nogil:
        rc = HcclRecv(recv_ptr, n, dt, sr, handle, stm)
    if rc != 0:
        raise OSError(rc, "HcclRecv")
    return 0


def batch_send_recv(send_recv_info, item_num, comm, stream):
    """Hot-track HcclBatchSendRecv.

    ``send_recv_info`` is the raw device/host pointer to a contiguous
    HcclSendRecvItem array (ops.py builds it with ctypes, same layout).
    """
    cdef HcclResult rc
    cdef HcclSendRecvItem* items = <HcclSendRecvItem*><unsigned long long> send_recv_info
    cdef unsigned int n = <unsigned int> item_num
    cdef HcclComm handle = <HcclComm><unsigned long long> comm
    cdef aclrtStream stm = <aclrtStream><unsigned long long> stream
    with nogil:
        rc = HcclBatchSendRecv(items, n, handle, stm)
    if rc != 0:
        raise OSError(rc, "HcclBatchSendRecv")
    return 0
