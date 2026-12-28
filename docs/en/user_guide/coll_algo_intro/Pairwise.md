# Pairwise

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-12-21T08:15:58.521Z pushedAt=2026-12-21T09:17:17.988Z nl=2 -->

## Algorithm Description

Typically, each node has only one RDMA NIC. If the Mesh algorithm is used over RDMA links to perform AllToAll, the "many-to-many" problem arises, where each node receives data from and sends data to multiple nodes simultaneously. Multiple data streams contend for resources on the same link, which may lead to overall performance degradation.

The Pairwise algorithm is a step-by-step execution version of the Mesh algorithm. Through proper planning, it decomposes the communication into multiple steps, where each step only receives data from one node and sends data to one node. For example, for a node with rankid i, the first step receives data from node \(i-1\) and sends data to node \(i+1\); the second step receives data from node \(i-2\) and sends data to node \(i+2\); and so on.

![](figures/pairwise.png)

## Time Consumption Calculation

Define $n_{ij}$ as the amount of data that node $i$ needs to send to node $j$.

For step k, node i sends data of size n<sub>i,i+k</sub> to node i+k, and the time consumed in step k is:
$\alpha + \beta\cdot\underset{i}{\max}(n_{i,i+k})$

Hence, the total time consumption to complete the entire PairWise exchange is:

$(p-1)\alpha + \beta\cdot\underset{k}{\Sigma}\underset{i}{\max}(n_{i,i+k})$

## Applicable Conditions

Currently, only AlltoAll, AlltoAllV, and AlltoAllVC (AI CPU) support the Pairwise algorithm. The following conditions must be met:

- The level0 topology is MESH_1D.
- A single server has 8 devices (deviceNumPerModule = 8).
- level0 is symmetric (level0Symmetric = true).
- The highest level has only one network instance that covers all ranks (the highest level is fully connected).
- rankSize > 64 and is a multiple of 16.
- (AlltoAllV/AlltoAllVC only) rankSize ≤ 128.

When the three operators fall outside the preceding ranges, the Mesh algorithm is automatically used as a fallback.
