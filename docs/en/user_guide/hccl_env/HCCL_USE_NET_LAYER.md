# HCCL_USE_NET_LAYER

<!-- npu="950" id6 -->
<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-12-22T14:59:06.110Z pushedAt=2026-12-23T13:41:35.931Z nl=2 -->

## Function

On Ascend 950PR&950DT products, specifies the network topology layer (Net Layer) that a communicator allows communication to use. When creating an independent communicator (a communicator that is directly initialized and does not require a parent communicator), if `HcclCommConfig.hcclUseNetLayer` is not empty, this field is used first, and reading and validation of the environment variable are skipped. When the field is empty, `HCCL_USE_NET_LAYER` is read. When the environment variable is not set or is an empty string, the default layer selection policy is used.

The variable value is a string of up to 31 bytes. Layer numbers range from `0` to `7` and are separated by English commas. For example, `0,2` indicates that only layer 0 and layer 2 are allowed, and `not(0,2)` indicates that these two layers are excluded. Duplicate layer numbers and ASCII blanks between tokens are allowed. The order of layer numbers does not affect the layer selection result. An expression can only be a layer number list or a layer number list wrapped in `not(...)`. Chinese punctuation, ranges (such as `0-2`), nesting, and mixed use of positive selection and exclusion (such as `0,not(2)`) are not supported.

## Configuration Example

First, in an independent run, keep the environment variable unset and the communicator layer selection field empty, and create the domain using the same topology and rank as the target application. Each rank can use the HCOMM operator development API `HcclRankGraphGetLayers` to query the layer number of this rank. In the following code, `comm` is a successfully created communicator handle:

```cpp
#include <cinttypes>
#include <cstdio>
#include <hccl/hccl_rank_graph.h>

HcclResult PrintLayers(HcclComm comm)
{
    uint32_t *netLayers = nullptr;
    uint32_t netLayerNum = 0;
    HcclResult ret = HcclRankGraphGetLayers(comm, &netLayers, &netLayerNum);
    if (ret != HCCL_SUCCESS) {
        return ret;
    }
    for (uint32_t i = 0; i < netLayerNum; ++i) {
        std::printf("layer=%" PRIu32 "\n", netLayers[i]);
    }
    return HCCL_SUCCESS;
}
```

The returned layer number array is managed by the library, and the caller does not need to release it. A communicator with layer selection configured returns only the layers that this rank is allowed to use.

For example, when the layer numbers queried by each rank are both 0 and 2, set the following variable before starting a new application process to exclude layer 0 and use only layer 2:

```bash
export HCCL_USE_NET_LAYER='not(0)'
```

## Constraints

- `HcclCommInitRootInfo`, `HcclCommInitRootInfoConfig`, `HcclCommInitClusterInfo`, and `HcclCommInitClusterInfoConfig` support explicit layer selection.
- `HcclCommInitAll` has no communicator configuration parameter, and the layer selection configuration comes from the process environment variable. If this variable specifies a valid explicit layer selection, `HcclCommInitAll` in the same process returns `HCCL_E_NOT_SUPPORT` even if the selection is set only for a cross-server communicator. When mixing the two domain creation methods, keep the environment variable unset and configure the target communicator separately through the Config API that supports layer selection.
- In the multi-root domain creation process, `HcclGetRootInfoScalable` is used to obtain root information. In the case of a valid explicit layer selection configuration, `HcclCommInitRootInfoScalable` returns `HCCL_E_NOT_SUPPORT`.
- The layers in positive selection or exclusion must all exist, and the result must retain at least one available layer. When the syntax is invalid, the value contains only blanks, the value is too long, a nonexistent layer is referenced, or the result is empty, `HCCL_E_PARA` is returned.
- When explicit layer selection is used, the valid layer sets of all ranks in the same communicator must be consistent. During normal RootInfo domain creation, if the valid layer sets reported by the ranks differ, the root broadcasts `HCCL_E_PARA`, and the participating ranks return this error during communicator initialization.
- When `HcclCommInitClusterInfo` or `HcclCommInitClusterInfoConfig` is used, each rank validates and builds the graph based on the configuration of this process and its own topology information in the rank table. This path does not exchange the layer selection results of the processes. Even if all ranks create the domain successfully, this does not confirm that the valid layer sets are consistent. Query and verify the layer numbers on each rank before executing collective communication.
- When creating a child communicator, HCOMM builds the subgraph from the parent domain topology based on the passed child domain member ranks. Candidate layers are taken from the topology layers visible to this rank in the parent graph, and no additional candidate layer list needs to be passed. The child domain inherits the layers within the range allowed by the parent domain, and explicit child domain parameters can only further narrow this range. The environment variable is not read again when creating the child domain.
- After the environment variable is successfully parsed for the first time, the process reuses the result, including the unset state. Set it before the application starts. Domain creation success only indicates that the layer selection passed the domain creation validation. If the allowed layers cannot meet the requirements of a collective communication operator, the operation may later fail in the algorithm matching, routing, or execution phase, and it will not fall back to disabled layers. The specific error code depends on the failure path. During troubleshooting, first verify the valid layers of each rank, and then check the phase and error code of the first failure of the operator.
<!-- end id6 -->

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
