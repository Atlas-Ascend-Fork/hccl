# HcclAllGatherV

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-12-22T14:51:15.538Z pushedAt=2026-12-23T13:41:35.783Z nl=2 -->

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

<!-- npu="910b,310p" id7 -->
> [!NOTE]
>
> <!-- npu="910b" id8 -->
> - For Atlas A2 products, only Atlas 800T A2, Atlas 900 A2 PoD, and Atlas 200T A2 Box16 are supported.
> <!-- end id8 -->
> <!-- npu="310p" id9 -->
> - For Atlas inference products, only Atlas 300I Duo is supported.
<!-- end id9 -->
<!-- end id7 -->

## Function

The operation API of the collective communication operator AllGatherV, which reorders the inputs of all nodes in the communicator by rank ID, concatenates them, and then sends the result to the outputs of all nodes.

Unlike the AllGather operator, the AllGatherV operator supports configuring different data sizes for the inputs of different nodes in the communicator.

![allgatherv](figures/allgatherv.png)

> [!NOTE]
> For AllGatherV operations, each node receives the dataset reordered by rank ID, meaning that the AllGatherV output is the same for every node.

## Prototype

```c
HcclResult HcclAllGatherV(void *sendBuf, uint64_t sendCount, void *recvBuf, const void *recvCounts, const void *recvDispls, HcclDataType dataType, HcclComm comm, aclrtStream stream)
```

## Parameters

| Parameter | Input/Output | Description |
| --- | --- | --- |
| sendBuf | Input | Source data buffer address. |
| sendCount | Input | Data size of sendBuf participating in the AllGatherV operation. |
| recvBuf | Output | Destination data buffer address, to which the collective communication result is output.<br>recvBuf and sendBuf cannot be set to the same address. |
| recvCounts | Input | Data size of each rank participating in the AllGatherV operation in recvBuf, in an array of the uint64 type.<br>The i-th element of the array indicates the amount of data to be received from rank i, which must be the same as the sendCount value of rank i. |
| recvDispls | Input | Offset in recvBuf of the data of each rank participating in the AllGatherV operation (in units of dataType), in an array of the uint64 type.<br>The i-th element of the array indicates the start offset in recvBuf for the data received from rank i. |
| dataType | Input | Data type of the AllGatherV operation, of the [HcclDataType](https://gitcode.com/cann/hcomm/blob/9.3.0/docs/en/api_ref/comm_mgr_c/data_type_definition/HcclDataType.md) type.<br>Different product models support different data types. For details, see [Supported Data Types](#supported-data-types).|
| comm | Input | Communicator where the collective communication operation is performed. |
| stream | Input | Stream used by the current rank. |

### Supported Data Types

<!-- npu="950" id11 -->
- For Ascend 950PR&950DT products, supported data types: int8, uint8, int16, uint16, int32, uint32, int64, uint64, float8-e5m2, float8-e4m3, float8-e8m0, hifloat8, float16, float32, float64, bfp16.
<!-- end id11 -->
<!-- npu="A3" id12 -->
- For Atlas A3 products, supported data types: int8, uint8, int16, uint16, int32, uint32, int64, uint64, float16, float32, float64, bfp16.
<!-- end id12 -->
<!-- npu="910b" id13 -->
- For Atlas A2 products, supported data types: int8, uint8, int16, uint16, int32, uint32, int64, uint64, float16, float32, float64, bfp16.
<!-- end id13 -->
<!-- npu="310p" id6 -->
- For Atlas inference products, supported data types: int8, uint8, int16, uint16, int32, uint32, int64, uint64, float16, float32, float64.
<!-- end id6 -->

## Return Values

[HcclResult](https://gitcode.com/cann/hcomm/blob/9.3.0/docs/en/api_ref/comm_mgr_c/data_type_definition/HcclResult.md)

| Return Values | Description |
| --- | --- |
| HCCL_SUCCESS | The API call succeeds. |
| HCCL_E_PTR | The input pointer parameter is null, for example, comm, recvCounts, recvDispls, or stream is nullptr (sendBuf cannot be nullptr when sendCount > 0, and recvBuf cannot be nullptr when recvCounts is not all zeros). |
| HCCL_E_PARA | A parameter is invalid, such as sendCount exceeding the upper limit. |
| HCCL_E_NOT_SUPPORT | The operation is not supported, for example, the current model does not support it or dataType is invalid. |
| HCCL_E_INTERNAL | Internal error. |
| HCCL_E_UNAVAIL | A resource is unavailable, for example, a CCU resource reuse exception (null reuse thread or excess threads). |
| HCCL_E_RUNTIME | A call to an underlying runtime API (for example, memory copy or memory zeroing) fails. |
| HCCL_E_MEMORY | Memory allocation or operation fails. |

## Constraints

- The recvCounts, recvDispls, and dataType must be identical across all ranks.
- Symmetric memory zero-copy mode: When the sendBuf and recvBuf of all ranks have registered symmetric memory windows, and the algorithm, topology, and data type meet the conditions, each rank can directly read from and write to the user buffer of the peer. All ranks must either all register or all not register. Partial registration is prohibited. If detection fails, the system automatically falls back to the CCL path.
- The receive range [recvDispls[i], recvDispls[i]+recvCounts[i]) of each rank must not overlap. recvDispls has no monotonicity requirement, and out-of-order layout is allowed. recvBuf must accommodate at least max(recvDispls[i]+recvCounts[i]) dataType elements.
<!-- npu="A3" id15 -->
- For Atlas A3 products, only single-server use cases are supported.
<!-- end id15 -->
<!-- npu="910b" id16 -->
- For Atlas A2 products, only symmetric deployment use cases are supported. Asymmetric deployment (that is, an asymmetric number of devices) is not supported.
<!-- end id16 -->
<!-- npu="310p" id10 -->
- For Atlas inference products, only single-server use cases are supported, and a maximum of two inference devices (4 NPUs) can be deployed in a single server.
<!-- end id10 -->
- All communication operators in multiple communicators must be dispatched serially on each device. Out-of-order dispatch, multi-thread concurrent dispatch, and thread reentrancy are not supported.
- On the same device, the dispatch threads of all communication operators in the same communicator must use the same context.

## Example

For Atlas inference products, the communicator must be initialized before other operations that involve device memory allocation. See [System Constraints and Limitations](../../user_guide/constraints.md#atlas-inference-products).

In the example, `rankId` indicates the rank within the communicator, and `deviceId` indicates the logical device on the local server. Before the call, complete ACL runtime initialization, and let rank0 obtain and distribute `rootInfo` out-of-band. `rankSize` must comply with the product and networking constraints of this API.

```cpp
uint32_t rankSize = 8;

// Initialize the communicator.
aclrtSetDevice(deviceId);
HcclComm hcclComm;
HcclCommInitRootInfo(rankSize, &rootInfo, rankId, &hcclComm);

// Allocate device memory for the collective communication operation.
uint64_t sendCount = 1;  // Number of data elements sent by each rank.
size_t sendSize = sendCount * sizeof(float);
size_t recvSize = rankSize * sendCount * sizeof(float);

void *sendBuf = nullptr;
void *recvBuf = nullptr;
aclrtMalloc(&sendBuf, sendSize, ACL_MEM_MALLOC_HUGE_ONLY);
aclrtMalloc(&recvBuf, recvSize, ACL_MEM_MALLOC_HUGE_ONLY);

// Set recvCounts and recvDispls so that each rank receives the same amount of data.
std::vector<uint64_t> recvCounts(rankSize, sendCount);
std::vector<uint64_t> recvDispls(rankSize);
for (uint32_t i = 0; i < rankSize; ++i) {
    recvDispls[i] = i * sendCount;
}

// Create a task flow.
aclrtStream stream;
aclrtCreateStream(&stream);

// Execute AllGatherV to reorder the sendBuf of all ranks in the communicator by rank id, concatenate them, and then send the result to the recvBuf of all ranks.
HcclAllGatherV(sendBuf, sendCount, recvBuf, recvCounts.data(), recvDispls.data(), HCCL_DATA_TYPE_FP32, hcclComm, stream);
// Block and wait until the collective communication tasks in the task flow complete.
aclrtSynchronizeStream(stream);

// Release resources.
aclrtFree(sendBuf);          // Free device memory.
aclrtFree(recvBuf);          // Free device memory.
aclrtDestroyStream(stream);  // Destroy the task flow.
HcclCommDestroy(hcclComm);   // Destroy the communicator.
```
