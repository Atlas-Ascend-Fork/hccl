# HCCL_HOST_SOCKET_PORT_RANGE

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-12-22T14:55:59.276Z pushedAt=2026-12-23T13:41:35.867Z nl=2 -->

## Function

When the communicator is created based on root node information, you can use this environment variable to configure the communication port used by HCCL on the host.

<!-- npu="950" id6 -->
- For Ascend 950PR&950DT products, by default the first half of the communication ports on the host are used for channel link establishment, and the second half are used for cluster information collection.
<!-- end id6 -->
<!-- npu="A3,910b" id7 -->
- For Atlas A3 products and Atlas A2 products, this environment variable configures the communication port range on the host during communicator creation.
<!-- end id7 -->

This environment variable can be set as a specific port, a port range, or the string `auto`.

- If a specific port number or port range is specified, the port number value range is \[1, 65535\], and ensure that the specified port is not occupied by other processes. Note that ports 1 to 1023 are system-reserved and should be avoided. The recommended number of planned ports is as follows:

  Specific port numbers and port ranges can be used in combination, separated by commas (,). However, port numbers or port ranges between commas must not overlap. For details, see [Configuration Example](#configuration-example).

  <!-- npu="950" id8 -->
  - For Ascend 950PR&950DT products, the recommended number of planned ports is no less than twice the number of HCCL processes on a single NPU.
  <!-- end id8 -->
  <!-- npu="A3,910b" id9 -->
  - For Atlas A3 products and Atlas A2 products, the recommended number of planned ports is no less than the number of HCCL processes on a single NPU.
  <!-- end id9 -->

- If set to `auto`, the host communication port used by HCCL is dynamically allocated by the operating system.

## Configuration Example

```bash
# Method 1: Configure as a port range.
export HCCL_HOST_SOCKET_PORT_RANGE="60000-60050"
# Method 2: Use a specific port number together with a port range, separated by English ",".
export HCCL_HOST_SOCKET_PORT_RANGE="60000,60050-60100,60150-60160"
# Method 3: Specify specific port numbers, separated by English ",".
export HCCL_HOST_SOCKET_PORT_RANGE="56000,56005,56007,56008,56100,56105,56107,56108"
# Method 4: The operating system dynamically allocates port numbers.
export HCCL_HOST_SOCKET_PORT_RANGE="auto"
```

## Constraints

- In single-device multi-process use cases (where multiple processes share one NPU), configure this environment variable. Otherwise, services may fail due to port conflicts. Note that multi-process running incurs resource overheads and affects communication performance.
- This environment variable takes precedence over [HCCL_IF_BASE_PORT](HCCL_IF_BASE_PORT.md). Setting this environment variable means it decides the communication ports used by HCCL on the host.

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
<!-- npu="910" id4 -->
- Atlas training products: Not supported
<!-- end id4 -->
<!-- npu="310p" id5 -->
- Atlas inference products: Not supported
<!-- end id5 -->
