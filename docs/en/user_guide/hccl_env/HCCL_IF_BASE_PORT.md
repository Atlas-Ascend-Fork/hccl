# HCCL_IF_BASE_PORT

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-12-22T14:56:16.583Z pushedAt=2026-12-23T13:41:35.872Z nl=2 -->

## Function

When a communicator is created based on root node information, use this environment variable to specify the start port number of the host NIC. After configuration, HCCL calculates the port used by each NPU based on "start port + physical device ID". These ports are used for both cluster information collection and control plane link establishment. The actual number of occupied ports depends on the product form and the number of NPUs per server.

When communicators are created by group based on information of multiple root nodes, use this environment variable to specify the start port number of the host NIC. After configuration, HCCL calculates the port used by each NPU based on "start port + physical device ID" and "start port + physical device ID + 32". The former is used for cluster information collection and control plane link establishment, and the actual number of occupied ports depends on the product form and the number of NPUs per server. The latter is the additional port used for mesh link establishment between roots during communicator creation, where 32 is the fixed offset of the inter-root mesh port relative to the intra-group service port (used to separate the two port ranges and avoid port overlap). The method of creating communicators by group based on multi-root-node information corresponds to the HcclGetRootInfoScalable and HcclCommInitRootInfoScalable APIs. For details, see [HcclGetRootInfoScalable](https://gitcode.com/cann/hcomm/blob/9.3.0/docs/en/api_ref/comm_mgr_c/HcclGetRootInfoScalable.md).

This environment variable must be set to an integer in the range \[1024, 65520\]. Ensure that the allocated ports are not occupied. In a multi-root use case, also ensure that "start port + physical device ID + 32" does not exceed 65535 (that is, the actual upper limit is 65503 – physical device ID).

## Configuration Example

```bash
export HCCL_IF_BASE_PORT=50000
```

## Constraints

In distributed use cases, HCCL uses certain ports of the host server for cluster information collection and control plane link establishment. The operating system must reserve these ports.

- If you do not specify ports through the HCCL_IF_BASE_PORT environment variable, HCCL selects ports in the range 60000-60031 by default. Run the following command to reserve the operating system ports in this range:

    ```bash
    sysctl -w net.ipv4.ip_local_reserved_ports=60000-60031
    ```

- If the port is specified through HCCL_IF_BASE_PORT, for example, port 50000, HCCL uses ports 50000–50031. Run the following command to reserve this range of operating system ports:

    ```bash
    sysctl -w net.ipv4.ip_local_reserved_ports=50000-50031
    ```

- When communicators are created by group based on multi-root-node information, only when HCCL_IF_BASE_PORT takes effect (that is, HCCL_HOST_SOCKET_PORT_RANGE is not configured), the port "start port + physical device ID + 32" is also used, and the upper bound of the reserved range must be increased by 32 ports. When HCCL_IF_BASE_PORT is not configured, the inter-root mesh port is still allocated within the default port range, and no additional expansion is required. If HCCL_HOST_SOCKET_PORT_RANGE is configured, the host-side port is determined by this range, and the mesh port is allocated from this range without adding the offset. For example, when HCCL_IF_BASE_PORT specifies the start port as 50000, ports 50000-50063 must be reserved:

    ```bash
    sysctl -w net.ipv4.ip_local_reserved_ports=50000-50063
    ```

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
