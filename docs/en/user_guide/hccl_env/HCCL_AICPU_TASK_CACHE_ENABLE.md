# HCCL_AICPU_TASK_CACHE_ENABLE

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-12-22T14:54:18.853Z pushedAt=2026-12-23T13:41:35.838Z nl=2 -->

## Function

Enables AI CPU task cache for HCCL operators, parsed once by the HCOMM communicator manager during initialization of the configuration manager. HCCL obtains the parse result through the communicator configuration API `HcclConfigGetInfo`. Reusing cached tasks reduces operator expansion overhead, but occupies a certain amount of device memory.

- `true` or `1`: Enables caching.
- `false` or `0`: Disables caching.

The value is case-insensitive. Leading and trailing whitespace is removed before parsing. If the variable is not set, is an empty string, or contains only whitespace, it is treated as unconfigured. Any other value reports a parameter error during environment variable initialization.

This variable has no independent default value. When not configured, it inherits the cache switch result of [HCCL_OP_EXPANSION_MODE](HCCL_OP_EXPANSION_MODE.md). If the device supports this switch and the HCOMM runtime is 9.3.0 official release or later that provides this config, the explicitly valid value queried by HCCL overrides the old switch. For example, under these conditions, the cache switch disabled by `HCCL_OP_EXPANSION_MODE=AICPU_CacheDisable` can be re-enabled by setting this variable to `1`.

## Configuration Example

In an environment where the device supports this switch and the HCOMM runtime is 9.3.0 official release or later that provides this config, configure the following before starting the service process:

```bash
export HCCL_OP_EXPANSION_MODE=AICPU_TS
export HCCL_AICPU_TASK_CACHE_ENABLE=0
```

This config keeps the AI CPU expansion mode and disables caching.

## Constraints

- HCCL queries this config only when the HCOMM runtime version is 9.3.0 official release or later. If the version is earlier than 9.3.0 official release or the version cannot be obtained, the cache switch result of `HCCL_OP_EXPANSION_MODE` is inherited even if this variable is explicitly set.
- This variable is parsed and cached when the HCOMM configuration manager is first successfully initialized. All communicators in the process share the same value. After modifying or unsetting this variable, restart the process for the change to take effect.
- It only controls caching and does not change the operator expansion mode. After caching is enabled, whether the cache is used still depends on admission conditions such as the device, operator, algorithm, and networking.
- When the value of `HCCL_OP_EXPANSION_MODE` is invalid, initialization still reports an error. This variable cannot make it a valid configuration.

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
<!-- npu="910" id4 -->
- Atlas training products: Not supported
<!-- end id4 -->
<!-- npu="310p" id5 -->
- Atlas inference products: Not supported
<!-- end id5 -->
