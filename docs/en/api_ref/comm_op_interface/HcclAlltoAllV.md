# HcclAlltoAllV

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-12-22T14:51:53.675Z pushedAt=2026-12-23T13:41:35.791Z nl=2 -->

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

The operation API for the collective communication operator AlltoAllV, which sends data (with customizable data volume) to all ranks in the communicator and receives data from all ranks.

![alltoallv](figures/alltoallv.png)

## Prototype

```c
HcclResult HcclAlltoAllV(const void *sendBuf, const void *sendCounts, const void *sdispls, HcclDataType sendType, const void *recvBuf, const void *recvCounts, const void *rdispls, HcclDataType recvType, HcclComm comm, aclrtStream stream)
```

## Parameters

| Parameter | Input/Output | Description |
| --- | --- | --- |
| sendBuf | Input | Source data buffer address. |
| sendCounts | Input | uint64 array indicating the amount of data to send, where `sendCounts[i] = n` indicates that the amount of data sent by this rank to rank i is n.<br>For example, if `sendType` is float32, `sendCounts[i] = n` indicates that this rank sends n float32 data elements to rank i. |
| sdispls | Input | uint64 array indicating the send offset, where `sdispls[i] = n` indicates the offset, relative to sendBuf, of the start position in sendBuf of the data that this rank sends to rank i, in units of sendType. |
| sendType | Input | Type of the data to send, of the [HcclDataType](https://gitcode.com/cann/hcomm/blob/9.3.0/docs/en/api_ref/comm_mgr_c/data_type_definition/HcclDataType.md) type.<br>Supported data types vary by product. For details, see [Supported Data Types](#supported-data-types).|
| recvBuf | Output | Destination data buffer address, to which the collective communication result is output.<br>The addresses configured for recvBuf and sendBuf cannot be the same, and their memory ranges cannot overlap. |
| recvCounts | Input | uint64 array indicating the amount of data to receive, where `recvCounts[i] = n` indicates that the amount of data received by this rank from rank i is n.<br>For example, if `recvType` is float32, `recvCounts[i] = n` indicates that this rank receives n float32 data elements from rank i. |
| rdispls | Input | uint64 array indicating the receive offset, where `rdispls[i] = n` indicates the offset, relative to recvBuf, of the start position in recvBuf where the data that this rank receives from rank i is stored, in units of recvType. |
| recvType | Input | Type of the data to receive, of the [HcclDataType](https://gitcode.com/cann/hcomm/blob/9.3.0/docs/en/api_ref/comm_mgr_c/data_type_definition/HcclDataType.md) type.<br>Supported data types vary by product. For details, see [Supported Data Types](#supported-data-types).|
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
| HCCL_E_PTR | An input pointer parameter is null, for example, comm, sendBuf, recvBuf, stream, sendCounts, sdispls, recvCounts, or rdispls is nullptr. |
| HCCL_E_PARA | An input parameter is invalid, for example, sendBuf and recvBuf have the same address. |
| HCCL_E_NOT_SUPPORT | The operation is not supported, for example, sendType/recvType is invalid or the current model does not support it. |
| HCCL_E_INTERNAL | Internal error. |
| HCCL_E_UNAVAIL | A resource is unavailable, for example, a CCU resource reuse exception (null reuse thread or excess threads). |
| HCCL_E_RUNTIME | A call to an underlying runtime API (for example, memory copy or memory zeroing) fails. |
| HCCL_E_MEMORY | Memory allocation or operation fails. |

## Constraints

- The performance of the AlltoAllV operation depends on the buffer size for data sharing between NPUs. When the communication data volume exceeds the buffer size, performance degrades significantly. If the AlltoAllV communication data volume is large in your service, configure the environment variable [HCCL_BUFFSIZE](../../user_guide/hccl_env/HCCL_BUFFSIZE.md) to increase the buffer size appropriately to improve communication performance.
<!-- npu="910" id7 -->
- For Atlas training products, the communicator of AlltoAllV must meet the following constraints:

  In cluster networking, single-server 1p and 2p communicators must be within the same cluster (devices 0-3 and devices 4-7 within a server each form a cluster). For single-server 4p, single-server 8p, and multi-server communicators, ranks must be organized by cluster as the basic unit, and the cluster selection must be consistent across servers.

- For Atlas training products, in single-server use cases, the NIC status must be `up`; otherwise, this API will fail to execute.
<!-- end id7 -->
<!-- npu="310p" id14 -->
- For Atlas inference products, only single-server use cases are supported, and a maximum of two inference devices (4 NPUs) can be deployed in a single server.
<!-- end id14 -->
- All communication operators in multiple communicators must be dispatched serially on each device. Out-of-order dispatch, multi-thread concurrent dispatch, and thread reentrancy are not supported.
- On the same device, the dispatch threads of all communication operators in the same communicator must use the same context.

## Example

For Atlas inference products, the communicator must be initialized before other operations that involve device memory allocation. See [System Constraints and Limitations](../../user_guide/constraints.md#atlas-inference-products).

The following application-layer functions show the call order. Complete ACL runtime initialization before the call. `rankId` is the rank ID within the communicator, and `deviceId` is the logical device ID of the local device. `rootInfo` is generated by rank0 calling HcclGetRootInfo, distributed to all ranks in the same communicator through the application's out-of-band communication, and then passed in as a parameter. `rankSize` and each parameter must comply with the product and networking constraints of this API.

```cpp
#include <cstdint>
#include <vector>
#include "hccl/hccl.h"

void ExampleHcclAlltoAllV(uint32_t rankSize, uint32_t rankId, uint32_t deviceId, const HcclRootInfo& rootInfo)
{
    // Select the logical device used by this process and initialize the communicator.
    aclrtSetDevice(deviceId);
    HcclComm hcclComm = nullptr;
    HcclCommInitRootInfo(rankSize, &rootInfo, rankId, &hcclComm);

    // Create a task stream.
    aclrtStream stream = nullptr;
    aclrtCreateStream(&stream);

    // Allocate device memory for the collective communication operation.
    void* sendBuf = nullptr;
    void* recvBuf = nullptr;
    uint64_t count = rankSize;
    size_t mallocSize = count * sizeof(float);
    aclrtMalloc((void**)&sendBuf, mallocSize, ACL_MEM_MALLOC_HUGE_ONLY);
    aclrtMalloc((void**)&recvBuf, mallocSize, ACL_MEM_MALLOC_HUGE_ONLY);

    // Set the send and receive data volumes, which are the same.
    std::vector<uint64_t> sendCounts(rankSize, 1);
    std::vector<uint64_t> recvCounts(rankSize, 1);
    std::vector<uint64_t> sdispls(rankSize);
    std::vector<uint64_t> rdispls(rankSize);
    for (size_t i = 0; i < rankSize; ++i) {
        sdispls[i] = i;
        rdispls[i] = i;
    }
    // Execute AlltoAllV to send data of the same volume to all ranks in the communicator and receive data of the same volume from all ranks. The data volume can be customized.
    HcclAlltoAllV(
        sendBuf, sendCounts.data(), sdispls.data(), HCCL_DATA_TYPE_FP32, recvBuf, recvCounts.data(), rdispls.data(),
        HCCL_DATA_TYPE_FP32, hcclComm, stream);
    // Block and wait for the collective communication tasks in the task stream to complete.
    aclrtSynchronizeStream(stream);

    // Release resources.
    aclrtFree(sendBuf);         // Free device memory.
    aclrtFree(recvBuf);         // Free device memory.
    aclrtDestroyStream(stream); // Destroy the task stream.
    HcclCommDestroy(hcclComm);  // Destroy the communicator.
}
```
