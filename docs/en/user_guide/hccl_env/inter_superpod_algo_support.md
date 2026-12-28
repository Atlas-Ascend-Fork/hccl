# Inter-SuperPoD Communication Algorithm Support List

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-12-22T14:59:50.119Z pushedAt=2026-12-23T13:41:35.946Z nl=2 -->

The support lists in this section apply only to Atlas A3 products.

- **Ring**

  | Operator | Data type | Networking Mode | Deterministic Computation Supported | Handling for Unsupported Operators |
  | --- | --- | --- | --- | --- |
  | ReduceScatter | int8, int16, int32, int64, float16, float32, bfp16 | - Single-operator<br>  - Graph (Ascend IR) | Yes | Auto selects NHR or H-D_R algorithm. |
  | AllGather | int8, int16, int32, int64, float16, float32, bfp16 | - Single-operator<br>  - Graph (Ascend IR) | Yes | Auto selects NHR or H-D_R algorithm. |
  | AllReduce | int8, int16, int32, int64, float16, float32, bfp16 | - Single-operator<br>  - Graph (Ascend IR) | Yes | Auto selects NHR or H-D_R algorithm. |
  | Reduce | int8, int16, int32, int64, float16, float32, bfp16 | - Single-operator<br>  - Graph (Ascend IR) | Yes | Auto selects NHR or H-D_R algorithm. |
  | ReduceScatterV | int8, int16, int32, int64, float16, float32, bfp16 | - Single-operator | Yes | Auto selects NHR or H-D_R algorithm. |
  | Scatter | int8, int16, int32, int64, float16, float32, bfp16 | - Single-operator | Yes | Auto selects NHR or H-D_R algorithm. |
  | AllGatherV | int8, int16, int32, int64, float16, float32, bfp16 | - Single-operator | Yes | Auto selects NHR or H-D_R algorithm. |

- **H-D_R**

  | Operator | Data type | Networking Mode | Deterministic Computation Supported | Handling for Unsupported Operators |
  | --- | --- | --- | --- | --- |
  | AllReduce | int8, int16, int32, int64, float16, float32, bfp16 | - Single-operator<br>  - Graph (Ascend IR) | Yes | Auto selects NHR or ring algorithm. |
  | Broadcast | int8, int16, int32, int64, float16, float32, bfp16 | - Single-operator<br>  - Graph (Ascend IR) | Yes | Auto selects NHR or ring algorithm. |
  | Reduce | int8, int16, int32, int64, float16, float32, bfp16 | - Single-operator<br>  - Graph (Ascend IR) | Yes | Auto selects NHR or ring algorithm. |

- **NHR**

  | Operator | Data type | Networking Mode | Deterministic Computation Supported | Handling for Unsupported Operators |
  | --- | --- | --- | --- | --- |
  | ReduceScatter | int8, int16, int32, int64, float16, float32, bfp16 | - Single-operator<br>  - Graph (Ascend IR) | Yes | Auto selects H-D_R or ring algorithm. |
  | AllGather | int8, int16, int32, int64, float16, float32, bfp16 | - Single-operator<br>  - Graph (Ascend IR) | Yes | Auto selects H-D_R or ring algorithm. |
  | AllReduce | int8, int16, int32, int64, float16, float32, bfp16 | - Single-operator<br>  - Graph (Ascend IR) | Yes | Auto selects H-D_R or ring algorithm. |
  | Broadcast | int8, int16, int32, int64, float16, float32, bfp16 | - Single-operator<br>  - Graph (Ascend IR) | Yes | Auto selects H-D_R or ring algorithm. |
  | ReduceScatterV | int8, int16, int32, int64, float16, float32, bfp16 | - Single-operator | Yes | Auto selects H-D_R or ring algorithm. |
  | Scatter | int8, int16, int32, int64, float16, float32, bfp16 | - Single-operator | Yes | Auto selects H-D_R or ring algorithm. |
  | AllGatherV | int8, int16, int32, int64, float16, float32, bfp16 | - Single-operator | Yes | Auto selects H-D_R or ring algorithm. |

- **NB**

  | Operator | Data type | Networking Mode | Deterministic Computation Supported | Handling for Unsupported Operators |
  | --- | --- | --- | --- | --- |
  | ReduceScatter | int8, int16, int32, int64, float16, float32, bfp16 | - Single-operator<br>  - Graph (Ascend IR) | Yes | Auto selects NHR, H-D_R, or ring algorithm. |
  | AllGather | int8, int16, int32, int64, float16, float32, bfp16 | - Single-operator<br>  - Graph (Ascend IR) | Yes | Auto selects NHR, H-D_R, or ring algorithm. |
  | AllReduce | int8, int16, int32, int64, float16, float32, bfp16 | - Single-operator<br>  - Graph (Ascend IR) | Yes | Auto selects NHR, H-D_R, or ring algorithm. |
  | Broadcast | int8, int16, int32, int64, float16, float32, bfp16 | - Single-operator<br>  - Graph (Ascend IR) | Yes | Auto selects NHR, H-D_R, or ring algorithm. |
  | ReduceScatterV | int8, int16, int32, int64, float16, float32, bfp16 | - Single-operator | Yes | Auto selects NHR, H-D_R, or ring algorithm. |
  | Scatter | int8, int16, int32, int64, float16, float32, bfp16 | - Single-operator | Yes | Auto selects NHR, H-D_R, or ring algorithm. |
  | AllGatherV | int8, int16, int32, int64, float16, float32, bfp16 | - Single-operator | Yes | Auto selects NHR, H-D_R, or ring algorithm. |

- **Pipeline**

  | Operator | Data type | Networking Mode | Deterministic Computation Supported | Handling for Unsupported Operators |
  | --- | --- | --- | --- | --- |
  | AllGather | int8, int16, int32, int64, float16, float32, bfp16 | - Single-operator (takes effect only when zero-copy is enabled) | Yes | Auto selects NHR, H-D_R, or ring algorithm. |
  | ReduceScatter | int8, int16, int32, float16, float32, bfp16 | - Single-operator (takes effect only when zero-copy is enabled) | Yes | Auto selects NHR, H-D_R, or ring algorithm. |
