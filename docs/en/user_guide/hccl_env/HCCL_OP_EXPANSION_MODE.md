# HCCL_OP_EXPANSION_MODE

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-12-22T14:57:49.111Z pushedAt=2026-12-23T13:41:35.902Z nl=2 -->

## Function

Configures the expansion mode of communication operators.

  <!-- npu="950" id2 -->
- **For Ascend 950PR&950DT products**: The supported configurations are listed below. If an unsupported environment variable is set, the system reports an error.

  - **AI_CPU**: Communication operators are expanded on the AI CPU, and the device automatically selects the corresponding scheduler based on the hardware model.

    This config supports Broadcast, Reduce, AllReduce, Scatter, ReduceScatter, ReduceScatterV, AllGather, AllGatherV, AlltoAll, AlltoAllV, AlltoAllVC, Send, Recv, and BatchSendRecv operators.

    **Note**

    - `AI_CPU` will be deprecated in a later version. Use `AICPU_TS` instead. In the current version, AICPU_TS is functionally identical to AI_CPU.
    - In graph mode (Ascend IR) or graph capture (aclgraph) scenarios, when the communication algorithm adopts the AI CPU mode, if the number of concurrent graphs on a single device exceeds the AI CPU upper limit reserved by the system for collective communication (the upper limit defaults to 6, but the actual available amount may decrease due to occupation by other services): when AI CPU sequential dispatch is enabled ([HCCL_AICPU_ORDER_LAUNCH_ENABLE](HCCL_AICPU_ORDER_LAUNCH_ENABLE.md) is enabled by default) and the core control query API is available with a valid value, later triggered graphs queue and wait for the preceding communication operators to finish execution, manifested as communication performance degradation. When sequential dispatch is disabled, or when core control automatically degrades because the API is unavailable or the value is abnormal, communication may still be blocked because the AI CPU cores are fully occupied. In addition, if the AI CPU cores are occupied by other non-HCCL services (such as Tiling operators) for a long time, causing insufficient available cores for HCCL, long communication waits may also occur. When degradation occurs, a one-time WARNING log is printed (with the keyword `core control symbols are nullptr` or `invalid cpu cnt`), which can be used to check whether core control takes effect.

  - **AICPU_TS (default)**: Communication operators are expanded on the AI CPU and scheduled using the STARS scheduler.

    This config supports the Broadcast, Reduce, AllReduce, Scatter, ReduceScatter, ReduceScatterV, AllGather, AllGatherV, AlltoAll, AlltoAllV, AlltoAllVC, Send, Recv, and BatchSendRecv operators. The Barrier operator supports this config in single-operator mode.

    **Note**

    In graph mode (Ascend IR) or graph capture (aclgraph) use cases, when the communication algorithm adopts the AI CPU mode, if the number of concurrent graphs on a single device exceeds the AI CPU upper limit reserved by the system for collective communication (the upper limit defaults to 6, but the actual available amount may decrease due to occupation by other services): when AI CPU ordered launch is enabled ([HCCL_AICPU_ORDER_LAUNCH_ENABLE](HCCL_AICPU_ORDER_LAUNCH_ENABLE.md) is enabled by default) and the core control query API is available with a valid value, later triggered graphs queue and wait for the preceding communication operators to finish execution, manifested as communication performance degradation. When ordered launch is disabled, or when core occupation control automatically degrades because the API is unavailable or the value is abnormal, communication may still be blocked because the AI CPU cores are fully occupied. In addition, if the AI CPU cores are occupied by other non-HCCL services (such as tiling operators) for a long time, causing insufficient available cores for HCCL, long communication waits may also occur. When degradation occurs, a one-time WARNING log is printed (with the keyword `core control symbols are nullptr` or `invalid cpu cnt`), which can be used to check whether core occupation control takes effect.

  - **AICPU_CacheDisable**: Disables AI CPU cache for HCCL operators.

    **Warning**: `AICPU_CacheDisable` is marked as deprecated in CANN 9.3.0 and will be removed in versions released after March 30, 2028. Only when the device supports an independent cache switch and HCOMM is 9.3.0 official version or later and supports this config, can `HCCL_OP_EXPANSION_MODE=AICPU_TS` and `HCCL_AICPU_TASK_CACHE_ENABLE=0` be used instead to keep AI CPU expansion and disable caching.

    AI CPU cache means that when the same communication operator is executed for the second time, HCCL reuses the result of its first execution, thereby saving expansion overhead. Enabling AI CPU cache incurs certain device memory overhead. Therefore, when the communication data volume changes frequently, we recommend disabling caching to reduce device memory overhead.

    **Differences and priority between `AICPU_CacheDisable` and `HCCL_AICPU_TASK_CACHE_ENABLE`**: `AICPU_CacheDisable` is a configuration item of this environment variable. It selects the AI CPU expansion mode and disables caching. The independent environment variable [HCCL_AICPU_TASK_CACHE_ENABLE](HCCL_AICPU_TASK_CACHE_ENABLE.md) only controls the cache switch and does not change the operator expansion mode.

    When a valid value of `HCCL_AICPU_TASK_CACHE_ENABLE` is explicitly configured, its value takes priority over the cache switch result derived from this environment variable. When it is not configured, the result of this environment variable is used. In the following table, `1` can be written as `true`, and `0` can be written as `false`:

    | `HCCL_OP_EXPANSION_MODE` | `HCCL_AICPU_TASK_CACHE_ENABLE` | Cache Switch |
    | --- | --- | --- |
    | `AICPU_TS` | Not set | Enabled |
    | `AICPU_TS` | `1` | Enabled |
    | `AICPU_TS` | `0` | Disabled |
    | `AICPU_CacheDisable` | Not set | Disabled |
    | `AICPU_CacheDisable` | `1` | Enabled |
    | `AICPU_CacheDisable` | `0` | Disabled |

  - **AIV**: Communication operators are expanded and executed on the Vector Core.
    - This config supports only the inference feature.
    - This config does not support parallel communicators (because multiple communicators cannot be simultaneously configured in `AIV` mode). Otherwise, unpredictable behavior may occur. You can set the operator expansion mode of a specific communicator to `AIV` through `HcclCommConfig` when initializing a communicator with specific configurations.
    - This config supports only the Broadcast, Reduce, AllReduce, ReduceScatter, Scatter, AllGather, AlltoAll, AlltoAllV, AlltoAllVC, Send, and Recv operators.
      - For the Reduce and AllReduce operators, the supported data types are int8, int16, int32, int64, float16, float32, and bfp16. The supported Reduce operation types are sum, max, and min only. prod is not supported.
      - For the ReduceScatter operator, the supported data types are int8, int16, int32, int64, float16, float32, bfp16, and hifloat8. The supported Reduce operation types are sum, max, and min only. prod is not supported.

    - This config supports core control. You are advised to configure the number of Vector Cores based on the concurrency between computation operators and communication operators in actual use.

  - **CCU_MS**: Communication operators are expanded on the CCU, using CcuBuffer for memory read/write. Ascend 950PR does not support this config.

    In this mode, when the CCU communicates with multiple remote ends, CcuBuffer serves as a relay to save memory read/write bandwidth. CcuBuffer features a small size but high speed.

    In this mode, only the Broadcast, Reduce, and AllReduce operators support in-place use cases.

    When CCU resources are insufficient, the HCCL operator first attempts to fall back from CCU_MS mode to CCU_SCHED mode for dispatch. If CCU_SCHED mode still cannot meet the running conditions, it falls back to the AI CPU expansion mode for dispatch.

    This config supports only the Broadcast, Reduce, AllReduce, ReduceScatter, and AllGather operators, and currently supports only single-device use cases.
    For the Reduce, AllReduce, and ReduceScatter operators, the supported data types are int16, int32, float16, float32, and bfp16. For the data types supported by other communication operators, see the corresponding collective communication API reference.

    For the rules of CCU resource expansion and extra instance reuse, see the description in the CCU_SCHED section below.

  - **CCU_SCHED**: Communication operators are expanded on the CCU with scheduling enabled.

    This config uses the CCU as a scheduler to dispatch UB WQE tasks to the UB engine. CcuBuffer is not used, and data is transferred directly between two ranks from on-chip memory to on-chip memory.

    In this mode, only the Broadcast, Reduce, and AllReduce operators support in-place use cases.

    This configuration item supports the Broadcast, AllGather, ReduceScatter, AllReduce, Reduce, Scatter, AlltoAll, AlltoAllV, AlltoAllVC, AllGatherV, and ReduceScatterV operators. For the AllReduce, ReduceScatter, and Reduce operators, the supported data types are only int16, int32, float16, float32, and bfp16. When the communication algorithm is NHR, int8 is additionally supported. In non-NHR scenarios, using the int8 data type may fall back to the AI CPU mode. For the ReduceScatterV operator, the supported data types are only int16, int32, float16, float32, and bfp16. For the data types supported by other communication operators, see the corresponding collective communication API reference.

    In single-device communication use cases, when the data volume exceeds a certain threshold, the HCCL AllReduce, ReduceScatter, and Reduce operators automatically fall back to the AI CPU expansion mode for dispatch to avoid performance degradation. This threshold is not fixed and is adjusted based on factors such as the operator running mode and network scale.

    In this mode, the ReduceScatterV and AllGatherV operators support only single-server use cases.

    When AlltoAllV is executed using the CCU scheduling algorithm, if the capacity of the existing CCU instance in the communicator cannot meet its resource requirements, HCCL automatically applies for an extra CCU instance when the remaining device resources suffice, and uses this instance to execute the operator. No additional configuration is required.

    - Each communicator creates at most one extra CCU instance. The original instance and the extra instance each carry the complete operator resource requirements, and their capacities are not combined.
    - When a subsequent HCCL operator applies for CCU resources in the same communicator, it preferentially reuses the existing extra instance. If the extra instance capacity is insufficient, no further expansion is performed, and the capacity of the original instance is no longer checked. Instead, the operator falls back according to the existing process.
    - Resource application is supported in both the single-operator process and graph mode. Graph replay does not repeatedly create extra instances.
    - The additional instances are managed by HCCL. They are released through a callback when the communicator is destroyed by calling [HcclCommDestroy](https://gitcode.com/cann/hcomm/blob/9.3.0/docs/en/api_ref/comm_mgr_c/HcclCommDestroy.md). The service does not need to release them.
    - Capacity expansion requires the matching HCOMM library. If extra instances need to be created but HCOMM does not support the required destruction callback capability, no extra instances are created and the fallback process is used.

    When HCCL operators cannot obtain the required CCU resources, they automatically fall back to the AI CPU expansion mode for dispatch.
  <!-- end id2 -->

  <!-- npu="A3" id3 -->
- **For Atlas A3 products**: The supported configurations are listed below. If an unsupported environment variable is set, the default value is used.

  - **AI_CPU (default)**: Communication operators are expanded on the AI CPU. The device automatically selects the corresponding scheduler based on the hardware model.

    All communication operators are supported within and across SuperPoDs. For Reduce, ReduceScatter, ReduceScatterV, and AllReduce operators, only int8, int16, int32, float16, float32, and bfp16 data types are supported, and the Reduce type supports only sum, max, and min. For data types supported by other communication operators, see the corresponding collective communication API reference.

    **Note**

    - In graph (Ascend IR) or graph capture (aclgraph) use cases, when the communication algorithm uses the default AI CPU mode, the number of concurrent graphs on a single device cannot exceed 6. Otherwise, AI CPU cores may be fully occupied, causing communication blocking.
    - In this mode, communication depends on the open AI CPU to schedule and dispatch tasks in user mode, which poses certain security risks. You must ensure the security and reliability of custom operators to prevent malicious attacks.

  - **AICPU_CacheDisable**: Disables AI CPU cache for HCCL operators.

    **Warning**: `AICPU_CacheDisable` is marked as deprecated in CANN 9.3.0 and will be removed in versions released after March 30, 2028.

    AI CPU cache means that when the same communication operator is executed for the second time, HCCL reuses the result of its first execution, thereby saving expansion overhead. Enabling AI CPU cache incurs certain device memory overhead. Therefore, when the communication data volume changes frequently, we recommend disabling caching to reduce device memory overhead.

  - **AIV**: Communication operators are expanded and executed on the Vector Core.

    - This config supports only symmetric networking and inference features.
    - This config does not support parallel communicators (because multiple communicators cannot be simultaneously configured in `AIV` mode). Otherwise, unpredictable behavior may occur. You can set the operator expansion mode of a specific communicator to `AIV` through `HcclCommConfig` when initializing a communicator with specific configurations.
    - This config supports only Broadcast, AllReduce, ReduceScatter, AllGather, AlltoAll, AlltoAllV, and AlltoAllVC operators.
      - For the Broadcast operator, the supported data types are int8, uint8, int16, uint16, int32, uint32, float16, float32, bfp16, int64, uint64, and float64. Only single-server/multi-server communication within a SuperPoD is supported. Only the single-operator mode and Ascend IR graph mode are supported. Cross-SuperPoD communication is not supported.
      - For the AllReduce operator, supported data types are int8, int16, int32, float16, float32, and bfp16. The Reduce type supports only sum, max, and min. Only single-server/multi-server communication within a SuperPoD is supported. Cross-SuperPoD communication is not supported.
      - For the ReduceScatter operator, supported data types are int8, int16, int32, float16, float32, and bfp16. The Reduce type supports only sum, max, and min. Only single-server/multi-server communication within a SuperPoD is supported. Cross-SuperPoD communication is not supported.
      - For the AllGather, AlltoAll, AlltoAllV, and AlltoAllVC operators, the supported data types are int8, uint8, int16, uint16, int32, uint32, float16, float32, bfp16, int64, uint64, and float64. Only single-server/multi-server communication within a SuperPoD is supported. Cross-SuperPoD communication is not supported.

    - For HCCL Broadcast, AllReduce, ReduceScatter, AllGather, and AlltoAll (single-device communication) operators, when the data volume exceeds a certain threshold, they automatically fall back to the AI CPU expansion mode for dispatch to avoid performance degradation. This threshold is not fixed. It is adjusted based on factors such as the operator running mode, whether deterministic computation is enabled, and the network scale.
    - For HCCL AlltoAllV, AlltoAllVC, and AlltoAll (multi-device communication) operators, when configured in AIV mode, they do not automatically fall back to the AI CPU expansion mode for dispatch. To avoid performance degradation, configure AIV mode when the maximum communication data volume between any two ranks does not exceed 1 MB. Otherwise, use AI_CPU mode.
    - Under this config, collective communication supports core control. Set the number of Vector Cores based on the concurrency of computation operators and communication operators in actual use.

      - For the Broadcast operator, you are advised to allocate at least *{ranksize}* Vector Cores.
      - For AllGather and non-deterministic ReduceScatter operators, you are advised to allocate at least *max\(2, ceil\(ranksize/20\)\)* Vector Cores.
      - For AllReduce, deterministic ReduceScatter, AlltoAll, AlltoAllV, and AlltoAllVC operators, you are advised to allocate at least *max\(2, ceil\(ranksize/20\)\)* Vector Cores, and the number of cores must be an even number (if the calculation result is odd, round it up to the next even number).

        If the number of allocated Vector Cores cannot meet the requirements of algorithm orchestration, HCCL reports an error and prompts the minimum number of Vector Cores required.

    **Note**

    When the algorithm orchestration expansion is set to `AIV`, if [HCCL_DETERMINISTIC](HCCL_DETERMINISTIC.md) is also set to `true` or `strict` to enable deterministic computation, deterministic computation takes higher priority, and AIV expansion may not take effect in certain cases.
  <!-- end id3 -->

  <!-- npu="910b" id4 -->
- **For Atlas A2 products**: The supported configurations are listed below. If an unsupported environment variable is set, the default value is used.

  - **HOST (default)**: Communication operators are expanded on the host-side CPU, and the device automatically selects the corresponding scheduler based on the hardware model.
  - **HOST_TS**: Communication operators are expanded on the host-side CPU. The host dispatches tasks to the device's task scheduler which schedules the tasks for execution.
  - **AI_CPU**: Communication operators are expanded on the AI CPU, and the device automatically selects the corresponding scheduler based on the hardware model.

    This config supports only AllGather, AlltoAll, AlltoAllV, and AlltoAllVC operators.

    **Note**

    In graph mode (Ascend IR), when the communication algorithm uses AI CPU mode, the concurrent graph count on a single device cannot exceed 6. Otherwise, communication blocking may occur because AI CPU cores are fully occupied.

  - **AIV**: Communication operators are expanded and executed on the Vector Core.

    - This config supports only symmetric networking and inference features.
    - This config does not support parallel communicators (because multiple communicators cannot be simultaneously configured in `AIV` mode). Otherwise, unexpected behavior may occur. You can set the operator expansion mode of a specific communicator to `AIV` through `HcclCommConfig` during the initialization of a communicator with specific configurations.
    - This config supports only Broadcast, AllReduce, AlltoAll, AlltoAllV, AlltoAllVC, AllGather, ReduceScatter, AllGatherV, and ReduceScatterV operators.
      - For the Broadcast operator, the supported data types are int8, uint8, int16, uint16, int32, uint32, float16, float32, bfp16, int64, uint64, and float64. Only the single-operator mode is supported, in a single-server use case with up to 8 devices.
      - For the AllReduce operator, supported data types are int8, int16, int32, float16, float32, and bfp16. The Reduce type supports only sum, max, and min.
      - For AlltoAll, AlltoAllV, and AlltoAllVC operators, supported data types are int8, uint8, int16, uint16, int32, uint32, float16, float32, bfp16, int64, uint64, and float64. For AlltoAllV and AlltoAllVC operators, only single-node use cases are supported. For the AlltoAll operator in graph mode, only single-node use cases are supported.
      - For the AllGather operator, supported data types are int8, uint8, int16, uint16, int32, uint32, float16, float32, bfp16, int64, uint64, and float64. For this operator in graph mode, only single-node use cases are supported.
      - For the ReduceScatter operator, supported data types are int8, int16, int32, float16, float32, and bfp16. The Reduce type supports only sum, max, and min. For this operator in graph mode, only single-node use cases are supported.
      - For the AllGatherV operator, the supported data types are int8, uint8, int16, uint16, int32, uint32, float16, float32, bfp16, int64, uint64, and float64. Only the single-operator mode is supported.
      - For the ReduceScatterV operator, supported data types are int8, int16, int32, float16, float32, and bfp16. The Reduce type supports only sum, max, and min.

    - Under this config, collective communication supports core control. Set the number of Vector Cores based on the concurrency of computation operators and communication operators in actual use.

      - For AllReduce, ReduceScatter, and ReduceScatterV operators, you are advised to allocate at least 24 cores.
      - For Broadcast, AlltoAll, AlltoAllV, AlltoAllVC, AllGather, and AllGatherV operators, you are advised to allocate at least 16 cores.

        If the number of allocated Vector Cores cannot meet the requirements of algorithm orchestration, HCCL reports an error and prompts the minimum number of Vector Cores required.

    **Note**

    - When the algorithm orchestration expansion is set to `AIV`, if [HCCL_DETERMINISTIC](HCCL_DETERMINISTIC.md) is also set to `true` or `strict` to enable deterministic computation, deterministic computation takes higher priority, and AIV expansion may not take effect in certain cases.
    - For Atlas 200T A2 Box16, cross-subrack communication use cases are not supported.
  <!-- end id4 -->

  <!-- npu="310p" id1 -->
- **For Atlas inference products**: The supported configurations are as follows. If an unsupported environment variable is set, the default value is used.
  - **HOST (default)**: Communication operators are expanded on the host-side CPU, and the device automatically selects the corresponding scheduler based on the hardware model.
  - **AI_CPU**: Communication operators are expanded on the AI CPU, and the device automatically selects the corresponding scheduler based on the hardware model.
    - Only single-node single-communicator use cases are supported.
    - Only the AllReduce operator is supported. For the data types supported by the AllReduce operator, see the HcclAllReduce API.
    - When set to `AI_CPU`, communication operators no longer support profiling.
    - For static shape graphs, this config is not supported, meaning that the communication operator expansion mode can't be AI_CPU.
  <!-- end id1 -->

## Configuration Example

```bash
export HCCL_OP_EXPANSION_MODE="AI_CPU"
```

## Constraints

- If you call the HCCL C API to initialize a communicator with specific configurations and configure the communication operator expansion mode through `hcclOpExpansionMode` of `HcclCommConfig`, the configuration at the communicator granularity takes precedence.
- **Inference feature** for Atlas A2 products:

    **When AIV is in use**, if the process is forcibly terminated by pressing CTRL+C, errors indicating that the device accessed an illegal address may appear in the device-side log file exported by msnpureport. The log keywords are `devmm_page_fault_d2h_query_flag`, `devmm_svm_device_fault`, or `ipc_fault_msg_para_check`, as shown below. This case does not affect the NPU status or the execution of subsequent new tasks.

    ```text
    [ERROR] KERNEL(5044,sklogd):2024-07-29-10:33:22.646.254 [klogd.c:247][257382.266115] [ascend] [ERROR] [devmm] [devmm_page_fault_d2h_query_flag 810] <kworker/u16:2:14887,14887> Host page fault send message fail.(hostpid=2131021; devid=0; vfid=0; ret=-22; va=0x12c700300000; hostpid=2131021; devid=0; vfid=0)
    [ERROR] KERNEL(5044,sklogd):2024-07-29-10:33:22.646.284 [klogd.c:247][257382.266124] [ascend] [ERROR] [devmm] [devmm_svm_device_fault 468] <kworker/u16:2:14887,14887> Vm fault failed. (hostpid=2131021; devid=0; vfid=0; ret=64; fault_addr=0x12c700300000; start=0x12c700300000)
    [ERROR] KERNEL(5044,sklogd):2024-07-29-10:33:22.659.429 [klogd.c:247][257382.282181] [ascend] [ERROR] [tsdrv] [ipc_fault_msg_para_check 309] <swapper/3:0> Invalid node id. (devid=0; node_type=100; node_id=40; node_num=25)
    ................
    [ERROR] KERNEL(5044,sklogd):2024-07-29-10:33:24.874.211 [klogd.c:247][257384.473533] [ascend] [ERROR] [tsdrv] [tsdrv_hb_cq_callback 332] <kworker/0:0:20353> receive ts exception msg, call excep_code=0xb4060006, time=1722249204.850014098s, devid=0 tsid=0
    ```

## Applicable Products

<!-- npu="950" id5 -->
- Ascend 950PR&950DT products: Supported
<!-- end id5 -->
<!-- npu="A3" id6 -->
- Atlas A3 products: Supported
<!-- end id6 -->
<!-- npu="910b" id7 -->
- Atlas A2 products: Supported
<!-- end id7 -->
<!-- npu="910" id8 -->
- Atlas training products: Not supported
<!-- end id8 -->
<!-- npu="310p" id9 -->
- Atlas inference products: Supported
<!-- end id9 -->
