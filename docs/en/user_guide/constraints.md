# System Constraints and Limitations

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-12-21T08:25:15.385Z pushedAt=2026-12-23T02:04:11.993Z nl=2 -->

## General Constraints

- Collective communication is not supported in Ascend virtualization instance scenarios.
  > An Ascend virtualization instance refers to a vNPU (virtual NPU instance) created by partitioning the NPU configured on a physical machine or VM through resource virtualization and mounting it to the target environment. The virtualization management approach enables unified allocation and reclamation of resources with different specifications, meeting the operational requirements of multiple users repeatedly applying for and releasing resources.
- When the ACL Graph feature is used, if a captured Graph instance contains communication operators, all Ranks in the communicator must execute the same Graph instance generated from the same capture session during the execution phase. Pairing Graph instances generated from different capture sessions to execute communication operations is not supported. Even if the internal operator sequences of these Graph instances are identical, communication operator execution exceptions will occur.
- In single-machine multi-container scenarios, it is recommended to configure the same IP address for all containers to avoid performance degradation compared with bare-metal environments in performance comparison tests.

<!-- npu="950" id3 -->
## Ascend 950PR&950DT Products

- In scenarios where Ascend computing modules are adapted to third-party x86 servers, the operating system kernel version must be later than 5.18. If this requirement is not met, the haveged entropy supplement tool must be manually installed and its service started.
- Single-card multi-process scenarios:
    Because CCU does not support multi-process use, in the multi-process on a single card scenario, it is required that the creation of the first communicator on different NPUs belongs to the same group of service processes, so that the CCU is occupied by the service of the same group of processes.<br>If the expansion mode of the communication operator is AICPU_TS (default value), it is recommended that the number of concurrent processes on a single card not exceed 6. When it is exceeded: in the scenario where the communication operations of each process are independent of each other (not dependent on data of other processes), the operations triggered later will queue and wait, resulting in performance degradation; in the scenario where multiple processes jointly participate in the same collective communication (such as AllReduce, which requires all Ranks to execute simultaneously), there is still a risk that the collective communication cannot be completed and tasks may deadlock because the AI CPU cores are fully occupied.<br>If the expansion mode of the communication operator is AIV, concurrent multi-process execution on a single card is not recommended, and it is recommended that multiple processes be executed serially.<br>Please refer to the preceding recommendations for configuration. The expansion mode of the communication operator can be set through the environment variable `HCCL_OP_EXPANSION_MODE`.
- In the graph mode (Ascend IR) or graph capture (aclgraph) scenario, when the communication algorithm adopts the default AI CPU mode, if the number of concurrent graphs on a single card exceeds the AI CPU upper limit reserved by the system for collective communication (the upper limit defaults to 6, but the actual available quantity may be reduced due to usage by other services): when AI CPU in-order launch ([HCCL_AICPU_ORDER_LAUNCH_ENABLE](./hccl_env/HCCL_AICPU_ORDER_LAUNCH_ENABLE.md) is enabled by default) is in effect and the core control query API is available with valid values, the graphs triggered later will queue and wait for the preceding communication operators to complete execution, manifested as communication performance degradation; when in-order launch is disabled, or when core control automatically degrades because the API is unavailable or the value is abnormal, communication blocking may still occur because the AI CPU cores are fully occupied. In addition, if the AI CPU cores are occupied by other non-HCCL services (such as Tiling operators) for a long time, causing the number of cores obtainable by HCCL to be insufficient, long-time communication waiting may also occur. If it is suspected that core control has not taken effect, the log keywords `core control symbols are nullptr` or `invalid cpu cnt` can be used to confirm whether the system is in the degraded state.
- A new CCU scheduling mode is added, but it is limited by the CCU hardware resource specification. It is recommended to use it flexibly based on actual service scenarios.
    Applicable CCU scenarios: For communication operators within 64P (within 16P for the AlltoAllV operator), you can consider enabling the CCU mode to improve communication performance. CCU resources cannot be reused across communicators. In multi-communicator scenarios, evaluate whether the CCU hardware resources are sufficient.
    CCU configuration methods: HCCL collective communication uses the AI CPU mode by default. To enable the CCU, the following two configuration methods are provided:
        1. When the CCU scheduling mode is enabled through an environment variable, the AlltoAllV operator can automatically apply for additional CCU instances when device resources permit. When the CCU resources that meet the requirements cannot be obtained, HCCL falls back to the AI CPU mode. For the configuration method and expansion constraints, see [*HCCL_OP_EXPANSION_MODE*](./hccl_env/HCCL_OP_EXPANSION_MODE.md).
        2. Configure CCU enabling at the communicator granularity. This allows CCU communicators to be managed independently and CCU resources to be planned and used as needed. For the configuration method, see [HcclCommInitClusterInfoConfig](https://gitcode.com/cann/hcomm/blob/9.3.0/docs/en/api_ref/comm_mgr_c/HcclCommInitClusterInfoConfig.md).
    CCU hardware resource specification:

    | CCU Mode | Resource Category | Unit | Hardware Resource Specification |
    | --- | --- | --- | --- |
    | Scheduling mode | Channel | count | 120 |
    | Scheduling mode | Loop | count | 68 |
    | Scheduling mode | CCU Buffer | KB | 2048 |
<!-- end id3 -->

<!-- npu="A3" id4 -->
## Atlas A3 Products

- If your driver firmware is version 25.0.RC1 or later, single-card multi-process service scenarios are supported, meaning that multiple service processes can share one NPU simultaneously. Note that multi-process execution may have a certain impact on resource overhead and communication performance. If too many processes run on the same NPU, service execution may fail due to insufficient resources. If your driver firmware does not meet the version requirement, single-process execution is used.

    If the expansion mode of the communication operator is AI_CPU (default value), it is recommended that the number of concurrent processes on a single card not exceed 6. If the expansion mode of the communication operator is AIV, concurrent execution of multiple processes on a single card is not recommended, and  it is advised that multiple processes be executed serially. Follow the configuration recommendations above; otherwise, there is a risk of task deadlock. The expansion mode of the communication operator can be set through the environment variable `HCCL_OP_EXPANSION_MODE`.

- It is recommended that the number of servers in each SuperPoD be consistent, and the number of AI processors in each server be consistent. Inconsistency may cause performance degradation.
- In graph mode (Ascend IR) or graph capture (aclgraph) scenarios, when the communication algorithm uses the default AI CPU mode, the number of concurrent graphs on a single card must not exceed 6. Otherwise, communication may be blocked due to AI CPU cores being fully occupied.
<!-- end id4 -->

<!-- npu="910b" id5 -->
## Atlas A2 Products

- If your driver firmware is version 25.0.RC1 or later, single-card multi-process service scenarios are supported, meaning that multiple service processes can share one NPU simultaneously. Note that multi-process execution may have a certain impact on resource overhead and communication performance. If too many processes run on the same NPU, service execution may fail due to insufficient resources. If your driver firmware does not meet the version requirement, single-process execution is used.

    If the expansion mode of the communication operator is HOST (default value), the number of concurrent single-card processes should not exceed 8. If the expansion mode of the communication operator is AIV, concurrent execution of multiple processes on a single card is not recommended, and  it is recommended that multiple processes be executed serially. Follow the configuration recommendations above; otherwise, there is a risk of task deadlock. The operator expansion mode for the Atlas A2 products can be set through the environment variable `HCCL_OP_EXPANSION_MODE`.

- In a single-server scenario, there is no limit on the number of AI processors participating in collective communication. In a server cluster scenario, the number of AI processors participating in collective communication must be (1 to 8) * n, where n is the number of servers participating in training. It is recommended that the number of AI processors participating in collective communication in each server be consistent; otherwise, performance degradation may occur.
<!-- end id5 -->

<!-- npu="910" id1 -->
## Atlas Training Products

- Single-card multi-process service scenarios are not supported, meaning that multiple service processes cannot share a single NPU simultaneously.
- In the single-server scenario, the number of AI processors that actually participate in collective communication is required to be only 1/2/4/8, and cards 0-3 and cards 4-7 each form a network group. When 2 or 4 cards are used for training, creating a device cluster across network groups is not supported. In the server cluster scenario, the number of AI processors participating in collective communication is required to be only 1\*n, 2\*n, 4\*n, 8\*n (n is the number of servers participating in training), and when n is a power of 2, the cluster performance is optimal. It is recommended that users preferentially adopt this method for cluster networking. <!-- end id1 -->

<!-- npu="310p" id2 -->
## Atlas Inference Products

- Single-card multi-process service scenarios are not supported, meaning that multiple service processes cannot share a single NPU simultaneously.
- Only single-server scenarios are supported. For details about the maximum number of NPUs supported by each collective communication operation, see the [specific API](../api_ref/comm_op_interface/README.md).
- Communicator initialization must be performed before any other operations involving Device memory allocation. Otherwise, initialization may fail due to insufficient P2P memory.
<!-- end id2 -->
