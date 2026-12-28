# HCCL_HOST_RDMA_UDP_PORTS_LIST

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-12-22T14:56:16.431Z pushedAt=2026-12-23T13:41:35.869Z nl=2 -->

## Function

When using a host-side RoCE NIC, use this environment variable to configure the UDP source port list by NPU physical device ID and specify the UDP source ports used by multiple QPs (Queue Pairs).

In addition, you can manually create the `/etc/hcomm.cfg` file to configure the QP count and UDP source port list.

This environment variable is configured in the following format:

```text
<phy_dev_id>:<src_port0>,<src_port1>,...,<src_portN>[;<phy_dev_id>:<src_port0>,<src_port1>,...,<src_portN>]
```

- `phy_dev_id` indicates the NPU physical device ID, configured as a non-negative decimal integer. Each NPU physical device ID can be configured only once.
- `src_port` indicates the UDP source port, configured as a decimal integer ranging from 1 to 65535. Ports 1 to 1023 are system-reserved ports and should be avoided. A maximum of 32 UDP source ports can be configured for each NPU physical device ID.
- Configurations of multiple NPU physical devices are separated by semicolons (`;`), and multiple UDP source ports of the same NPU physical device are separated by commas (`,`). The configuration must not contain spaces.
- The value of this environment variable must not exceed 32 x 1024 characters.

HCCL selects the corresponding UDP source port list based on the NPU physical device ID currently in use. If the number of QPs is greater than the number of UDP source ports, the ports are used cyclically starting from the first port in the list. If the number of QPs is smaller than the number of UDP source ports, only the first ports matching the number of QPs are used.

To specify both the QP count and UDP source ports simultaneously, use [HCCL_RDMA_QPS_PER_CONNECTION](HCCL_RDMA_QPS_PER_CONNECTION.md) together with this environment variable. The former configures the number of QPs used, and this environment variable specifies the UDP source port list. By default, this environment variable is not configured. In this case, the system selects UDP source ports according to other configurations or the default mode.

## Configuration Example

```bash
export HCCL_RDMA_QPS_PER_CONNECTION=2
export HCCL_HOST_RDMA_UDP_PORTS_LIST="0:10000,10015;1:10016,10031"
```

Use two QPs. NPU physical device 0 uses UDP source ports 10000 and 10015. NPU physical device 1 uses UDP source ports 10016 and 10031.

## Constraints

- This environment variable takes effect only when using a host-side RoCE NIC.
- When only one UDP source port is configured for the current NPU physical device through `HCCL_HOST_RDMA_UDP_PORTS_LIST`, `HCCL_RDMA_QPS_PER_CONNECTION` is not set, and no other QP count configuration takes effect, the number of QPs created is determined by the number of bus paths supported by the host-side RoCE NIC.
- If the NPU physical device ID in use is not configured for this environment variable, this environment variable does not specify UDP source ports.
- This environment variable has lower priority than the UDP source port configuration in `/etc/hcomm.cfg` and higher priority than the environment variable [HCCL_RDMA_QP_PORT_CONFIG_PATH](HCCL_RDMA_QP_PORT_CONFIG_PATH.md). If `/etc/hcomm.cfg` does not provide the configuration for the NPU physical device currently in use, the UDP source port list matching that device in this environment variable is used first. If this environment variable does not provide the configuration for that device, the configuration matching the current IP pair in HCCL_RDMA_QP_PORT_CONFIG_PATH or the default method is used.
- If the configuration format or value is invalid, communicator initialization fails.

## Setting the Configuration File

When using a host-side RoCE NIC, configure the QP count and UDP source port list by NPU physical device ID through `/etc/hcomm.cfg` to enable RDMA communication to use multiple QPs.

HCCL selects the matching configuration based on the NPU physical device ID currently used. The configuration of the same physical device applies to the communication performed by the device through the host-side RoCE NIC.

### Configuration Format

The configuration file path is fixed at `/etc/hcomm.cfg`. The configuration format for each NPU physical device is as follows:

```text
udp_port_mode_<phy_dev_id>=multi_qp
multi_qp_count_<phy_dev_id>=<qp_count>
multi_qp_udp_ports_<phy_dev_id>=<src_port0>,<src_port1>,...,<src_portN>
```

- `phy_dev_id` is the NPU physical device ID, configured as a non-negative decimal integer with a value range of \[0,4294967295\]. Except for device ID 0, it cannot contain leading zeros. For example, device ID 1 cannot be written as `01`. The configuration items of the same device use the same physical device ID.
- `udp_port_mode` is the UDP port configuration mode. Currently, only `multi_qp` is supported.
- `qp_count` is the QP count, configured as a decimal integer with a value range of \[1,32\]. When `qp_count` is `1`, the number of QPs created is determined by the number of bus paths supported by the host-side RoCE NIC.
- `src_port` specifies the UDP source port, configured as a decimal integer with a value range of \[1, 65535\]. Ports 1 to 1023 are reserved for the system. Avoid using these ports. The value of `multi_qp_udp_ports` can be empty. When specifying ports, each NPU physical device can specify 1 to 32 UDP source ports. Use commas (`,`) between ports. The list cannot contain spaces.
- Each config occupies a single line. Empty lines and comment lines starting with `#` are ignored. Inline comments cannot be added after a config value.

When the UDP source port list is not empty, if the QP count is greater than the number of ports, ports are used cyclically starting from the first port in the list. If the QP count is less than the number of ports, only the first N ports are used, where N is the QP count.

### Configuration Example

Add the following content to `/etc/hcomm.cfg`:

```text
# NPU physical device 0
udp_port_mode_0=multi_qp
multi_qp_count_0=4
multi_qp_udp_ports_0=10000,10015,10030,10045

# NPU physical device 1
udp_port_mode_1=multi_qp
multi_qp_count_1=1
multi_qp_udp_ports_1=
```

NPU physical device 0 uses four QPs, with UDP source ports 10000, 10015, 10030, and 10045 in sequence. NPU physical device 1 creates QPs based on the number of bus paths supported by the host-side RoCE NIC.

### Constraints

- This configuration takes effect only when using a host-side RoCE NIC.
- For each configured NPU physical device, `udp_port_mode`, `multi_qp_count`, and `multi_qp_udp_ports` must be provided simultaneously. When the port list is left empty, the line `multi_qp_udp_ports_<phy_dev_id>=` must still be retained. An empty list indicates the default mode, in which UDP source ports are allocated by the driver.
- If any device lacks a required item, the physical device ID format is invalid, or the value is invalid, communicator initialization fails and does not fall back to other configuration modes. When the same configuration item is configured repeatedly, the value that appears first is used.
- If the file does not exist or cannot be opened, the file configuration is not used, and other configurations or the default method will be used. If the NPU physical device ID currently in use is not configured in the file, the device uses other configurations or the default method.
- When using a host-side RoCE NIC, the selection order of the QP count and UDP source port list is as follows. In the table, priority decreases from top to bottom. Only the configuration matching the current device or IP pair is used.

    | Configuration | Order |
    | --- | --- |
    | QP count | QP count explicitly specified by the communication channel > `multi_qp_count` in `/etc/hcomm.cfg` > Number of ports in the file specified by [HCCL_RDMA_QP_PORT_CONFIG_PATH](HCCL_RDMA_QP_PORT_CONFIG_PATH.md) > [HCCL_RDMA_QPS_PER_CONNECTION](HCCL_RDMA_QPS_PER_CONNECTION.md) (default: 1). When the value selected in this order is 1, the number of QPs created is determined by the number of bus paths supported by the host-side RoCE NIC. |
    | UDP source port list | Port list of the current device (when explicitly left empty in `/etc/hcomm.cfg`, UDP source port numbers are allocated by the driver) > Port list matching the current IP pair in the file specified by [HCCL_RDMA_QP_PORT_CONFIG_PATH](HCCL_RDMA_QP_PORT_CONFIG_PATH.md) > Default mode (UDP source ports allocated by the driver) |

- The configuration is read when the configuration manager is initialized for the first time in the process and is cached after success. After modifying the file, restart the communication service process for the new configuration to take effect.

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
