# HCCL_LOGIC_SUPERPOD_ID

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-12-22T14:56:40.586Z pushedAt=2026-12-23T13:41:35.885Z nl=2 -->

## Function

For SuperPod networking of Atlas A3 products and Ascend 950PR&950DT products, if not using a rank table file to configure cluster resource information, use this environment variable to specify the SuperPoD ID of the current process. This partitions one physical SuperPoD into multiple logical SuperPoDs.

The value of this environment variable is of the string type, with a maximum length of 128 bytes. The default value is an empty string.

If this environment variable is not configured, the value of `super_pod_id` in the environment is obtained as the SuperPoD ID. For Atlas A3 products, run the `npu-smi info -t spod-info -i <id> -c <chip_id>` command to view this value. For Ascend 950PR&950DT products, run the `npu-smi info -t spod-info -i <id>` command to view this value.

## Configuration Example

```bash
export HCCL_LOGIC_SUPERPOD_ID=super_pod_id_1
```

## Constraints

- This environment variable applies only when no rank table is used to configure cluster information in SuperPoD networking. If a rank table is used, the configuration in the rank table takes precedence.
- This environment variable is used to divide a physical SuperPoD into multiple logical SuperPoDs. It does not support configuring ranks that belong to different physical SuperPoDs into a single logical SuperPoD.

## Applicable Products

<!-- npu="950" id1 -->
- Ascend 950PR&950DT products: Supported
<!-- end id1 -->
<!-- npu="A3" id2 -->
- Atlas A3 products: Supported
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
