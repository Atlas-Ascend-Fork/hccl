# HCCL_CONNECT_TIMEOUT

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-12-22T14:54:57.267Z pushedAt=2026-12-23T13:41:35.847Z nl=2 -->

## Function

In distributed training or inference tasks, processes on different devices may become desynchronized due to other factors before collective communication initialization. This environment variable limits the timeout wait period for socket connection establishment between different devices, during which each device process waits for other devices to establish their connections and synchronize.

This environment variable must be configured as an integer with a value range of [120, 7200] and a default value of 120, in seconds.

**Note**:

- In a single-root use case (only one root node exists in the communicator), the actual connection establishment timeout is the value of this environment variable plus 20 seconds. For example, if this environment variable is set to 150 seconds, the actual timeout is 170 seconds. The additional 20 seconds are used to notify each node of the reason for communicator initialization failure.
- In a multi-level root use case (each level in multi-level networking has its own root node), the actual connection establishment timeout is the value of this environment variable plus 40 seconds. For example, if this environment variable is set to 150 seconds, the actual timeout is 190 seconds. The additional 40 seconds are used to notify each node of the reason for communicator initialization failure.

> [!NOTE]
> The value of this environment variable affects the exception reporting time for connection failures.

## Configuration Example

```bash
export HCCL_CONNECT_TIMEOUT=200
```

## Constraints

None.

## Applicable Products

<!-- npu="950" id5 -->
- Ascend 950PR&950DT products: Supported
<!-- end id5 -->
<!-- npu="A3" id4 -->
- Atlas A3 products: Supported
<!-- end id4 -->
<!-- npu="910b" id3 -->
- Atlas A2 products: Supported
<!-- end id3 -->
<!-- npu="910" id1 -->
- Atlas training products: Supported
<!-- end id1 -->
<!-- npu="310p" id2 -->
- Atlas inference products: Supported
<!-- end id2 -->
