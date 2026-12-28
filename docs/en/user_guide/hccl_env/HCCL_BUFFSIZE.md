# HCCL_BUFFSIZE

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-12-22T14:54:48.579Z pushedAt=2026-12-23T13:41:35.845Z nl=2 -->

## Function

Controls the size of the shared data buffer used by a communicator. It must be set to an integer greater than or equal to 1. The default value is 200, in MB.

In collective communication, the send buffer and receive buffer of each communicator are both HCCL_BUFFSIZE in size, totaling 2 x HCCL_BUFFSIZE. If many communicators exist in a cluster, the overall buffer occupation increases, which may impact the normal storage of model data. In this case, decrease the value of this environment variable to reduce the buffer space occupied by communicators. If the business model data volume is small but the communication data volume is large, increase the value of this environment variable to enlarge the buffer space occupied by communicators, thereby improving data communication efficiency.

The recommended config for LLMs is:

\(MicrobatchSize \* SequenceLength \* hiddenSize \* sizeof \(DataType\)\)/\(1024\*1024\), rounded up.

This environment variable is typically used in the following cases:

- Networks with dynamic shapes.
- Developers call the HCCL C APIs for framework integration.

Note the following:

- The memory requested by this environment variable is exclusive to HCCL and cannot be reused with other service memory.
- Each communicator occupies memory of size `2 x HCCL_BUFFSIZE`, used for sending and receiving respectively.
- This resource is managed at the communicator granularity. Each communicator exclusively owns a set of memory of size `2 x HCCL_BUFFSIZE`, ensuring that concurrent operators across multiple communicators do not interfere with each other.
- For collective communication operators, performance may degrade when the data volume exceeds the value of `HCCL_BUFFSIZE`. It is recommended that the value of `HCCL_BUFFSIZE` be greater than the data volume.

## Configuration Example

```bash
export HCCL_BUFFSIZE=200
```

## Constraints

If you call the HCCL C API to initialize a communicator with specific configurations and configure the shared data buffer size through `hcclBufferSize` of `HcclCommConfig`, the communicator-level configurations take precedence.

## Applicable Products

<!-- npu="950" id3 -->
- Ascend 950PR&950DT products: Supported
<!-- end id3 -->
<!-- npu="A3" id4 -->
- Atlas A3 products: Supported
<!-- end id4 -->
<!-- npu="910b" id5 -->
- Atlas A2 products: Supported
<!-- end id5 -->
<!-- npu="910" id1 -->
- Atlas training products: Supported
<!-- end id1 -->
<!-- npu="310p" id2 -->
- Atlas inference products: Supported
<!-- end id2 -->
