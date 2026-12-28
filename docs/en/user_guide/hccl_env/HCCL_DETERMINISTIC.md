# HCCL_DETERMINISTIC

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-12-22T14:55:25.308Z pushedAt=2026-12-23T13:41:35.860Z nl=2 -->

## Function

Configures whether to enable deterministic computation or order preservation for reduction operators. Reduction operators include AllReduce, ReduceScatter, ReduceScatterV, and Reduce. Reduction order preservation refers to strict deterministic computation, which ensures consistent reduction order on top of determinism.

After deterministic computation or order preservation is enabled for reduction operators, the operators will produce the same output across multiple executions under the same hardware and input conditions.

HCCL_DETERMINISTIC supports the following values:

- `false` (default): Disables deterministic computation.
  <!-- npu="950" id6 -->
  - For Ascend 950PR&950DT products, all reduction-type communication operators are forced to `true` regardless of this configuration.
  <!-- end id6 -->
  <!-- npu="A3" id4 -->
  - For Atlas A3 products:
    - If the expansion mode of the reduction operators is AI CPU: All reduction operators are forced to use deterministic computation, regardless of this configuration.
    - If the expansion mode of the reduction operators is Vector Core: Only AllReduce and ReduceScatter involve non-deterministic computation, which is disabled by default.
  <!-- end id4 -->
  <!-- npu="910b" id5 -->
  - For Atlas A2 products: Deterministic computation is disabled by default for all reduction operators.
  <!-- end id5 -->

- `true`: Enables deterministic computation for reduction operators.
  <!-- npu="950" id9 -->
  - For Ascend 950PR&950DT products: Deterministic computation is enforced for all reduction operators and is not affected by this config.
  <!-- end id9 -->
  <!-- npu="A3" id8 -->
  - For Atlas A3 products:
    - If the expansion mode of the reduction operators is AI CPU: All reduction operators are forced to use deterministic computation, regardless of this configuration.
    - Takes effect on AllReduce and ReduceScatter only when the expansion mode of the reduction operators is Vector Core.
  <!-- end id8 -->
  <!-- npu="910b" id7 -->
  - For Atlas A2 products: The AllReduce, ReduceScatter, ReduceScatterV, and Reduce operators are supported.
  <!-- end id7 -->

- `strict`: Enables strict deterministic computation for reduction operators, that is, enabling order preservation (the reduction order of all bits is consistent on the basis of determinism). When this parameter is configured, the following conditions must be met:
  - Run only in INF/NaN mode, not the saturation mode.
  - Compared with deterministic computation, enabling order preservation causes a certain degree of performance degradation but is recommended for inference tasks.
  <!-- npu="950" id12 -->
  - For Ascend 950PR&950DT products:
    - Reduction operators AllReduce and ReduceScatter are supported.
    - The communication scale requires rank size ≥ 3.
    - Order preservation is supported when the expansion mode of the reduction operator is AI CPU or Vector Core.
      - In CCU_MS mode (Ascend 950DT only, single-server use case), configuring order preservation for AllReduce falls back to AI CPU to enable order preservation.
      - In CCU_MS mode, ReduceScatter can directly use CCU_MS to enable order preservation when all the following conditions are met. Otherwise, it falls back to AI CPU to enable order preservation:
        - Single-layer full-mesh topology.
        - Rank size ≤ 8.
        - Only the sum reduction operation is supported.
        - Non-in-place use cases.
        - The data type is float16, float32, or bfp16.
      - In CCU_SCHED mode, configuring order preservation falls back to AI CPU to enable order preservation.
    - Links using the RoCE protocol are not supported.
  <!-- end id12 -->
  <!-- npu="A3" id11 -->
  - For Atlas A3 products:
    - Only multi-node symmetric distribution is supported. Asymmetric distribution (i.e., asymmetric device count) is not supported.
    - Reduction operators AllReduce and ReduceScatter are supported. Data types float16, float32, and bfp16 are supported. Only the sum reduction operation is supported.
    - The communication scale requires rank size ≥ 3.
    - If multiple AI servers exist within a SuperPoD, they can communicate only via SDMA communication using HCCS links, not RDMA communication using RoCE. This means that you can't set the environment variable [HCCL_INTER_HCCS_DISABLE](HCCL_INTER_HCCS_DISABLE.md) to "TRUE".
  <!-- end id11 -->
  <!-- npu="910b" id10 -->
  - For Atlas A2 products:
    - Only multi-node symmetric distribution is supported. Asymmetric distribution (i.e., asymmetric device count) is not supported.
    - Reduction operators AllReduce, ReduceScatter, and ReduceScatterV are supported.
  <!-- end id10 -->

In general, you don't need to enable deterministic computation for reduction operators. When model execution results vary across multiple runs or during precision tuning, you can use this environment variable to enable deterministic computation for auxiliary debugging and tuning. However, once enabled, the operator execution slows, leading to performance degradation.

If deterministic computation is enabled through this environment variable while the operator expansion mode is set to `AIV` (see [HCCL_OP_EXPANSION_MODE](HCCL_OP_EXPANSION_MODE.md)), deterministic computation takes precedence, and the `AIV` expansion mode may not take effect in certain cases.

## Configuration Example

```bash
export HCCL_DETERMINISTIC=true
```

## Constraints

If you call the HCCL C API to initialize a communicator with specific configurations and configure the deterministic computation switch through `hcclDeterministic` of `HcclCommConfig`, the communicator-level configuration takes precedence.

## Applicable Products

<!-- npu="950" id3 -->
- Ascend 950PR&950DT products: Supported
<!-- end id3 -->
<!-- npu="A3" id2 -->
- Atlas A3 products: Supported
<!-- end id2 -->
<!-- npu="910b" id1 -->
- Atlas A2 products: Supported
<!-- end id1 -->
<!-- npu="910" id13 -->
- Atlas training products: Not supported
<!-- end id13 -->
<!-- npu="310p" id14 -->
- Atlas inference products: Not supported
<!-- end id14 -->
