# HcclAlltoAll

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-12-22T14:51:32.077Z pushedAt=2026-12-23T13:41:35.785Z nl=2 -->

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
- Atlas training products: Supported
<!-- end id5 -->

<!-- npu="910b,310p" id8 -->
> [!NOTE]
>
> <!-- npu="910b" id9 -->
> - For Atlas A2 products, only Atlas 800T A2, Atlas 900 A2 PoD, and Atlas 200T A2 Box16 are supported.
> <!-- end id9 -->
> <!-- npu="310p" id15 -->
> - For Atlas inference products, only Atlas 300I Duo is supported.
<!-- end id15 -->
<!-- end id8 -->

## Function

The operation API for the collective communication operator AlltoAll, which sends data of the same size to all ranks in the communicator and receives data of the same size from all ranks.

![alltoall](figures/alltoall.png)

The AlltoAll operation splits the input data into a specific number of blocks along a specific dimension, sends them to other ranks in order, and simultaneously receives input data from other ranks, concatenating the data along the specific dimension in order.

## Prototype

```c
HcclResult HcclAlltoAll(const void *sendBuf, uint64_t sendCount, HcclDataType sendType, const void *recvBuf, uint64_t recvCount, HcclDataType recvType, HcclComm comm, aclrtStream stream)
```

## Parameters

| Parameter | Input/Output | Description |
| --- | --- | --- |
| sendBuf | Input | Source data buffer address. |
| sendCount | Input | Amount of data sent to each rank. |
| sendType | Input | Data type of the data to send, of the [HcclDataType](https://gitcode.com/cann/hcomm/blob/9.3.0/docs/en/api_ref/comm_mgr_c/data_type_definition/HcclDataType.md) type.<br>Supported data types vary by product. For details, see [Supported Data Types](#supported-data-types).|
| recvBuf | Output | Destination data buffer address, to which the collective communication result is output.<br>The addresses configured for recvBuf and sendBuf cannot be the same, and their memory ranges cannot overlap. |
| recvCount | Input | Amount of data received from each rank. The value must be the same as that of sendCount. |
| recvType | Input | Data type of the data to receive, of the [HcclDataType](https://gitcode.com/cann/hcomm/blob/9.3.0/docs/en/api_ref/comm_mgr_c/data_type_definition/HcclDataType.md) type. The value must be the same as that of sendType.|
| comm | Input | Communicator where the collective communication operation is performed. |
| stream | Input | Stream used by the current rank. |

### Supported Data Types

<!-- npu="950" id10 -->
- For Ascend 950PR&950DT products, supported data types: int8, uint8, int16, uint16, int32, uint32, int64, uint64, float8-e5m2, float8-e4m3, float8-e8m0, hifloat8, float16, float32, float64, bfp16.
<!-- end id10 -->
<!-- npu="A3" id11 -->
- For Atlas A3 products, supported data types: int8, uint8, int16, uint16, int32, uint32, int64, uint64, float16, float32, float64, bfp16.
<!-- end id11 -->
<!-- npu="910b" id12 -->
- For Atlas A2 products, supported data types: int8, uint8, int16, uint16, int32, uint32, int64, uint64, float16, float32, float64, bfp16.
<!-- end id12 -->
<!-- npu="910" id13 -->
- For Atlas training products, supported data types: int8, uint8, int16, uint16, int32, uint32, int64, uint64, float16, float32, float64.
<!-- end id13 -->
<!-- npu="310p" id6 -->
- For Atlas inference products, supported data types: int8, uint8, int16, uint16, int32, uint32, int64, uint64, float16, float32, float64.
<!-- end id6 -->

## Return Values

[HcclResult](https://gitcode.com/cann/hcomm/blob/9.3.0/docs/en/api_ref/comm_mgr_c/data_type_definition/HcclResult.md)

| Return Values | Description |
| --- | --- |
| HCCL_SUCCESS | The API call succeeds. |
| HCCL_E_PTR | An input pointer parameter is null, e.g., comm, sendBuf, recvBuf, and stream are nullptr. |
| HCCL_E_PARA | The input parameter is invalid, such as sendCount being inconsistent with recvCount, sendType being inconsistent with recvType, or sendBuf and recvBuf having the same address. |
| HCCL_E_NOT_SUPPORT | The operation is not supported, for example, sendType/recvType is invalid or the current model does not support it. |
| HCCL_E_INTERNAL | Internal error. |
| HCCL_E_UNAVAIL | A resource is unavailable, for example, a CCU resource reuse exception (null reuse thread or excess threads). |
| HCCL_E_RUNTIME | A call to an underlying runtime API (for example, memory copy or memory zeroing) fails. |
| HCCL_E_MEMORY | Memory allocation or operation fails. |

## Constraints

- The sendCount, sendType, recvCount, and recvType of all ranks must be the same.
- The performance of the AlltoAll operation depends on the buffer size for data sharing between NPUs. When the communication data volume exceeds the buffer size, performance will degrade significantly. If the AlltoAll communication data volume in your service is large, you are advised to configure the environment variable [HCCL_BUFFSIZE](../../user_guide/hccl_env/HCCL_BUFFSIZE.md) to appropriately increase the buffer size to improve communication performance.
<!-- npu="910" id7 -->
- For Atlas training products, the AlltoAll communicator must meet the following constraints:

    For a single server, 1p and 2p communicators must be within the same cluster (devices 0-3 and devices 4-7 in a server each form a cluster). For single-server 4p and 8p and multi-server communicators, ranks must be organized by cluster as the basic unit, and the cluster selection across servers must be consistent.

- For Atlas training products, in single-server use cases, the NIC status must be `up`; otherwise, this API will fail to execute.
<!-- end id7 -->
<!-- npu="310p" id14 -->
- For Atlas 300I Duo, only single-server use cases are supported, with a maximum of two Atlas 300I Duo inference cards (i.e., four NPUs) per server.
<!-- end id14 -->
- All communication operators in multiple communicators must be dispatched serially on each device. Out-of-order dispatch, multi-thread concurrent dispatch, and thread reentrancy are not supported.
- On the same device, the dispatch threads of all communication operators in the same communicator must use the same context.

## Example

For Atlas inference products, initialize the communicator before other operations that involve device memory allocation. See *[System Constraints and Limitations](../../user_guide/constraints.md#atlas-inference-products)*.

The following application-layer functions show the call order. Complete ACL runtime initialization before calling. `rankId` is the rank ID within the communicator. `deviceId` is the logical device ID of the local device. `rootInfo` is generated by rank0 through HcclGetRootInfo and distributed to all ranks in the same communicator through out-of-band communication, then passed in as a parameter. `rankSize` and each parameter must comply with the product and networking constraints of this API.

```cpp
#include <cstdint>
#include "hccl/hccl.h"

void ExampleHcclAlltoAll(uint32_t rankSize, uint32_t rankId, uint32_t deviceId, const HcclRootInfo& rootInfo)
{
    // Select the logical device used by this process and initialize the communicator.
    aclrtSetDevice(deviceId);
    HcclComm hcclComm = nullptr;
    HcclCommInitRootInfo(rankSize, &rootInfo, rankId, &hcclComm);

    // Create a task flow.
    aclrtStream stream = nullptr;
    aclrtCreateStream(&stream);

    // Allocate device memory for the collective communication operation.
    void* sendBuf = nullptr;
    void* recvBuf = nullptr;
    uint64_t count = rankSize;
    size_t mallocSize = count * sizeof(float);
    aclrtMalloc((void**)&sendBuf, mallocSize, ACL_MEM_MALLOC_HUGE_ONLY);
    aclrtMalloc((void**)&recvBuf, mallocSize, ACL_MEM_MALLOC_HUGE_ONLY);

    // Execute AlltoAll to send data of the same data volume to all in the communicator and receive data of the same data volume from all ranks.
    size_t perCount = count / rankSize;
    HcclAlltoAll(sendBuf, perCount, HCCL_DATA_TYPE_FP32, recvBuf, perCount, HCCL_DATA_TYPE_FP32, hcclComm, stream);
    // Block and wait for the collective communication tasks in the task flow to complete.
    aclrtSynchronizeStream(stream);

    // Release resources.
    aclrtFree(sendBuf);         // Free device memory.
    aclrtFree(recvBuf);         // Free device memory.
    aclrtDestroyStream(stream); // Destroy the task flow.
    HcclCommDestroy(hcclComm);  // Destroy the communicator.
}
```
