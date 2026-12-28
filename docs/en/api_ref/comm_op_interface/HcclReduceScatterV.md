# HcclReduceScatterV

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-12-22T14:52:58.785Z pushedAt=2026-12-23T13:41:35.808Z nl=2 -->

## Applicable Products

<!-- npu="950" id1 -->
- Ascend 950PR&950DT products: Supported
<!-- end id1 -->
<!-- npu="A3" id2 -->
- Atlas A3 products: Supported
<!-- end id2 -->
<!-- npu="910b" id3 -->
- Atlas A2 products: Supported
<!-- end id3 -->
<!-- npu="310p" id4 -->
- Atlas inference products: Supported
<!-- end id4 -->
<!-- npu="910" id5 -->
- Atlas training products: Not supported
<!-- end id5 -->

<!-- npu="910b,310p" id9 -->
> [!NOTE]
>
> <!-- npu="910b" id13 -->
> - For Atlas A2 products, only Atlas 800T A2, Atlas 900 A2 PoD, and Atlas 200T A2 Box16 are supported.
> <!-- end id13 -->
> <!-- npu="310p" id17 -->
> - For Atlas inference products, only Atlas 300I Duo is supported.
<!-- end id17 -->
<!-- end id9 -->

## Function

The operation API of the collective communication operator ReduceScatterV, which is similar to ReduceScatter, except that it allows different nodes within the communicator to be configured with different data sizes (the data size for different indices on the same rank can be set, but the data size for the same index across different ranks must be consistent). It performs a reduction operation (supporting sum, prod, max, and min) on the data corresponding to each index across all ranks, and then scatters the results to the output buffer of each rank by index.

![reducescatterv](figures/reducescatterv.png)

## Prototype

```c
HcclResult HcclReduceScatterV(void *sendBuf, const void *sendCounts, const void *sendDispls, void *recvBuf, uint64_t recvCount, HcclDataType dataType, HcclReduceOp op, HcclComm comm, aclrtStream stream)
```

## Parameters

| Parameter | Input/Output | Description |
| --- | --- | --- |
| sendBuf | Input | Source data buffer address. |
| sendCounts | Input | Size of the data in sendBuf of each rank participating in the ReduceScatterV operation, as an array of the uint64 type.<br>The i-th element of the array indicates the amount of data to send to rank i. |
| sendDispls | Input | Offset (in units of dataType) of the data in sendBuf of each rank participating in the ReduceScatterV operation, as an array of the uint64 type.<br>The i-th element of the array indicates the offset in sendBuf of the data to send to rank i. |
| recvBuf | Output | Destination data buffer address, to which the collective communication result is output.<br>recvBuf and sendBuf cannot be set to the same address. |
| recvCount | Input | Size of the data in recvBuf of the rank participating in the ReduceScatterV operation.<br>If the current rank ID is i, the value of recvCount must be the same as that of the element with index i in the sendCounts array. |
| dataType | Input | Data type of the ReduceScatterV operation, of the [HcclDataType](https://gitcode.com/cann/hcomm/blob/9.3.0/docs/en/api_ref/comm_mgr_c/data_type_definition/HcclDataType.md) type.<br>Supported data types vary by product. For details, see [dataType Description](#datatype-description).|
| op | Input | Reduce operation type.<br>Supported operation types vary by product. For details, see [Operation Types](#operation-types).|
| comm | Input | Communicator where the collective communication operation is performed. |
| stream | Input | Stream used by the current rank. |

### dataType Description

<!-- npu="950" id10 -->
- For Ascend 950PR&950DT products, supported data types: int8, int16, int32, int64, float16, float32, and bfp16.
<!-- end id10 -->
<!-- npu="A3" id11 -->
- For Atlas A3 products, supported data types: int8, int16, int32, int64, float16, float32, and bfp16.
<!-- end id11 -->
<!-- npu="910b" id12 -->
- For Atlas A2 products, supported data types: int8, int16, int32, float16, float32, and bfp16.
<!-- end id12 -->
<!-- npu="310p" id6 -->
- For Atlas inference products, supported data types: int16, float16, float32.
<!-- end id6 -->

### Operation Types

<!-- npu="950" id14 -->
- For Ascend 950PR&950DT products, the supported operation types are sum, prod, max, and min. The prod operation does not support the int16 and bfp16 data types. The prod reduction has certain performance degradation for the fp16 data type.
<!-- end id14 -->
<!-- npu="A3" id15 -->
- For Atlas A3 products, the supported operation types are sum, max, and min.
<!-- end id15 -->
<!-- npu="910b" id16 -->
- For Atlas A2 products, the supported operation types are sum, max, and min.
<!-- end id16 -->
<!-- npu="310p" id7 -->
- For Atlas inference products, only the sum operation type is supported.
<!-- end id7 -->

## Return Values

[HcclResult](https://gitcode.com/cann/hcomm/blob/9.3.0/docs/en/api_ref/comm_mgr_c/data_type_definition/HcclResult.md)

| Return Values | Description |
| --- | --- |
| HCCL_SUCCESS | The API call succeeds. |
| HCCL_E_PTR | An input pointer parameter is null, for example, comm, sendCounts, sendDispls, or stream is nullptr. (recvBuf cannot be nullptr when recvCount is greater than 0.) |
| HCCL_E_PARA | A parameter is invalid, for example, recvCount exceeds the upper limit. |
| HCCL_E_NOT_SUPPORT | The operation is not supported, for example, dataType is invalid or not supported by the current product, the prod operation does not support the int16/bfp16 data types, or the MeshChunk algorithm is forcibly specified through HCCL_ALGO but the sendCounts of a rank is 0. |
| HCCL_E_INTERNAL | Internal error. |
| HCCL_E_UNAVAIL | A resource is unavailable, for example, a CCU resource reuse exception (null reuse thread or excess threads). |
| HCCL_E_RUNTIME | A call to an underlying runtime API (for example, memory copy or memory zeroing) fails. |
| HCCL_E_MEMORY | Memory allocation or operation fails. |

## Constraints

- The sendCounts, sendDispls, dataType, and op must be the same across all ranks.
<!-- npu="A3" id18 -->
- For Atlas A3 products, only single-server use cases are supported.
<!-- end id18 -->
<!-- npu="910b" id19 -->
- For Atlas A2 products, only symmetric deployment use cases are supported. Asymmetric deployment (that is, an asymmetric number of devices) is not supported.
<!-- end id19 -->
<!-- npu="310p" id8 -->
- For Atlas inference products, only single-server use cases are supported, and a maximum of two inference devices (4 NPUs) can be deployed in a single server.
<!-- end id8 -->
- The input and output addresses (sendBuf and recvBuf) of the operator must meet the following alignment requirements based on the data type:
  - int8: 1-byte address alignment.
  - int16, float16, and bfp16: 2-byte address alignment.
  - int32 and float32: 4-byte address alignment.
  - int64: 8-byte address alignment.
- All communication operators in multiple communicators must be dispatched serially on each device. Out-of-order dispatch, multi-thread concurrent dispatch, and thread reentrancy are not supported.
- On the same device, the dispatch threads of all communication operators in the same communicator must use the same context.

<!-- npu="950" id20 -->
### Symmetric Memory (Zero-Copy)

For Ascend 950PR&950DT products, ReduceScatterV supports the symmetric memory (zero-copy) path: the MeshChunk algorithm, where each rank accumulates in place in its own recvBuf without relay through the CCL buffer.

- Enabled only for the single-level MESH_1D topology, non-PCIe (including hybrid) networking, single operator (OPBASE) + AICPU engine, and non-in-place use cases where the sendCounts of all ranks are greater than 0.
- The sendBuf and recvBuf of all ranks must be registered with a symmetric window. All ranks must either all register or all not register. Partial registration is prohibited. When the symmetric window is not registered, the system automatically falls back to the CCL buffer relay path.
- 64-bit types such as int64 and the PROD reduction automatically fall back to the CCL buffer relay path.
<!-- end id20 -->

## Example

For Atlas inference products, the communicator must be initialized before other operations that involve device memory allocation. See [System Constraints and Limitations](../../user_guide/constraints.md#atlas-inference-products).

In the example, `rankId` is the rank ID within the communicator, and `deviceId` is the logical device ID of the local device. Before the call, complete ACL runtime initialization, and let rank0 obtain and distribute `rootInfo` out-of-band. `rankSize` must comply with the product and networking constraints of this API.

```cpp
uint32_t rankSize = 8;

// Initialize the communicator.
aclrtSetDevice(deviceId);
HcclComm hcclComm;
HcclCommInitRootInfo(rankSize, &rootInfo, rankId, &hcclComm);

// Allocate device memory for the collective communication operation.
uint64_t recvCount = 1;  // Number of data elements received by each rank.
size_t recvSize = recvCount * sizeof(float);
size_t totalSendCount = rankSize * recvCount;
size_t sendSize = totalSendCount * sizeof(float);

void *sendBuf = nullptr;
void *recvBuf = nullptr;
aclrtMalloc(&sendBuf, sendSize, ACL_MEM_MALLOC_HUGE_ONLY);
aclrtMalloc(&recvBuf, recvSize, ACL_MEM_MALLOC_HUGE_ONLY);

// Set sendCounts and sendDispls. Each rank sends the same amount of data.
std::vector<uint64_t> sendCounts(rankSize, recvCount);
std::vector<uint64_t> sendDispls(rankSize);
for (uint32_t i = 0; i < rankSize; ++i) {
    sendDispls[i] = i * recvCount;
}

// Create a task flow.
aclrtStream stream;
aclrtCreateStream(&stream);

// Execute ReduceScatterV to add the sendBuf of all ranks, then distribute the results to the recvBuf of each rank according to the number.
HcclReduceScatterV(sendBuf, sendCounts.data(), sendDispls.data(), recvBuf, recvCount, HCCL_DATA_TYPE_FP32, HCCL_REDUCE_SUM, hcclComm, stream);
// Block and wait for the collective communication tasks in the task flow to complete.
aclrtSynchronizeStream(stream);

// Release resources.
aclrtFree(sendBuf);          // Free device memory.
aclrtFree(recvBuf);          // Free device memory.
aclrtDestroyStream(stream);  // Destroy the task flow.
HcclCommDestroy(hcclComm);   // Destroy the communicator.
```
