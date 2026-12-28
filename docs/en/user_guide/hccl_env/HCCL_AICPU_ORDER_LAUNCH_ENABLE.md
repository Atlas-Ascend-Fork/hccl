# HCCL_AICPU_ORDER_LAUNCH_ENABLE

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-12-22T14:54:09.525Z pushedAt=2026-12-23T13:41:35.836Z nl=2 -->

## Function

Enables AI CPU ordered launch (OrderLaunch). When enabled, AI CPU communication operators occupy cores and execute in the order they are dispatched. When disabled, the expansion process no longer guarantees cross-operator order, and the launch behavior falls back to that before ordered launch was introduced.

This switch applies to troubleshooting and version fallback. It can disable the order preservation chain with one click.

HCCL_AICPU_ORDER_LAUNCH_ENABLE supports the following values:

- `1` (default): Enables AI CPU ordered launch.
- `0`: Disables AI CPU ordered launch.

Only the exact `1`/`0` is accepted. The default value is 1 (enabled). `TRUE`/`FALSE` and case variants are not supported. Setting an invalid value causes communicator initialization to fail and reports error code EI0001.

## Configuration Example

Configure it before starting a service process:

```bash
export HCCL_AICPU_ORDER_LAUNCH_ENABLE=0
```

This configuration disables AI CPU ordered launch and restores the launch behavior before ordered launch was introduced.

## Constraints

- This process-level environment variable is parsed and cached during communicator initialization. All communicators in a process share the same value. Restart the process for the modification to take effect.
- This switch is parsed by the HCOMM communicator management module. HCCL consumes it through the HcclConfigGetInfo query item `HCCL_CONFIG_TYPE_AICPU_ORDER_LAUNCH_ENABLE` (uint32_t, `1` = enabled/`0` = disabled). For details, see the HCOMM [HcclConfigGetInfo](https://gitcode.com/cann/hcomm/blob/9.3.0/docs/en/api_ref/comm_mgr_c/HcclConfigGetInfo.md).
- The expansion thread coverage in the Prepare phase of graph mode (Ascend IR) is not affected by this switch (it dispatches tasks, not serving as an order preservation synchronization chain).
- AI CPU core occupation control (limiting the concurrent core occupation of collective communication operators by the reserved core count, with operators exceeding the limit queued to wait) depends on the order preservation chain of ordered launch. After this switch is disabled, core occupation control does not take effect. In graph mode (Ascend IR) or graph capture (aclgraph) use cases, if the number of concurrent graphs exceeds the AI CPU limit, communication may still be blocked because AI CPU cores are fully occupied. For details, see [HCCL_OP_EXPANSION_MODE](HCCL_OP_EXPANSION_MODE.md). In addition, when the core occupation control query API is unavailable or the value is abnormal, core occupation automatically degrades to no core occupation control (same behavior as disabled). A one-time WARNING log is printed during degradation. You can troubleshoot by the log keywords `core control symbols are nullptr` or `invalid cpu cnt`.

## Applicable Products

<!-- npu="950" id1 -->
- Ascend 950PR&950DT products: Supported
<!-- end id1 -->
<!-- npu="A3" id2 -->
- Atlas A3 products: Not supported
<!-- end id2 -->
<!-- npu="910b" id3 -->
- Atlas A2 products: Not supported
<!-- end id3 -->
<!-- npu="910" id5 -->
- Atlas training products: Not supported
<!-- end id5 -->
<!-- npu="310p" id4 -->
- Atlas inference products: Not supported
<!-- end id4 -->
