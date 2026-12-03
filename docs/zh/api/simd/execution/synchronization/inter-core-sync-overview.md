# 核间同步能力概述

核间同步的使用场景通常是：一个核计算所依赖的数据，需要等待其他相关核的计算全部完成后才能获取。

以1个AIC配2个AIV的场景为例，AIC需要依赖AIV的计算结果。由于整体矢量较大，必须拆分为多个部分，
由每个AIV分别完成部分计算；每个AIV将其部分计算结果通过原子累加写入GM。
AIC必须读取所有AIV均完成累加后的最终结果，因此需要通过核间同步来保证AIC读取结果时的时序正确性。

![核间同步业务场景示例图](../../../figures/inter_core_sync_scenario_example.svg)

## 核的层级结构

AIC/AIV按group划分。一个group内包含1个block和N个subblock（$N\ge1$），
其中block表示“主核”，每个subblock表示一个“从核”。下图灰色区域表示一个group。

![block和subblock之间关系](../../../figures/block_subblock_relationship_3510.svg)

一次block调度对应一个group：`block_dim`决定启动多少个group，
`block_idx`标识当前group。Mix算子的一个group包含1个block（AIC）和N个subblock（AIV），
`get_subblock_id()` 在AIV上从0开始编号，在AIC上取值为0。

## 支持的核间同步场景

算子按计算特征可分为三类：Cube算子（矩阵计算）、Vector算子（矢量计算）和Mix算子（同时包含矩阵和矢量计算）。
算子类型决定了其所需的核间同步方式和group配置。
其中Mix算子同时包含AIC与AIV两段执行代码，group配置可以是1：1（1个AIC配1个AIV）
或1：2（1个AIC配2个AIV）；Cube算子和Vector算子为单类核执行，不涉及block/subblock划分。

| 算子类型 | 执行核 | block/subblock | 1：N |
| --- | --- | --- | --- |
| Cube算子 | 仅AIC | AIC为block，无subblock | 不涉及 |
| Vector算子 | 仅AIV | AIV为block，无subblock | 不涉及 |
| Mix算子 | AIC与AIV | AIC为block，AIV为subblock | 1：1 |
| Mix算子 | AIC与AIV | AIC为block，AIV为subblock | 1：2 |

下表列出核间同步接口及其支持的同步场景。

| 接口名称 | 同步范围 | 对应模式 | 功能简述 |
| --- | --- | --- | --- |
| [`cube_sync_block_arrive`](./cube-sync-block-arrive.md)<br>[`cube_sync_block_wait`](./cube-sync-block-wait.md)<br>[`vec_sync_block_arrive`](./vec-sync-block-arrive.md)<br>[`vec_sync_block_wait`](./vec-sync-block-wait.md) | 组间同步，即不同group之间所有block（所有AIC或所有AIV）之间的同步。 | 模式0（同步等待全部AIC或全部AIV执行结束） | `*_sync_block_arrive`为生产者，负责发送通知；<br>`*_sync_block_wait`为消费者，负责阻塞等待通知到达。 |
| [`vec_sync_block_arrive`](./vec-sync-block-arrive.md)<br>[`vec_sync_block_wait`](./vec-sync-block-wait.md) | 组内subblock间的同步，即同一group内不同subblock（AIV）之间的同步。 | 模式1（单个AI Core内，全部AIV之间的同步） | `vec_sync_block_arrive`为生产者，负责发送通知；<br>`vec_sync_block_wait`为消费者，负责阻塞等待通知到达。 |
| [`cube_sync_block_arrive`](./cube-sync-block-arrive.md)<br>[`cube_sync_block_wait`](./cube-sync-block-wait.md)<br>[`vec_sync_block_arrive`](./vec-sync-block-arrive.md)<br>[`vec_sync_block_wait`](./vec-sync-block-wait.md) | 同一group内block（AIC）与所有subblock（AIV）之间的同步。 | 模式2（单个AI Core内，AIC与全部AIV之间的同步） | `*_sync_block_arrive`为生产者，负责发送通知；<br>`*_sync_block_wait`为消费者，负责阻塞等待通知到达。 |
| [`cube_sync_intra_arrive`](./cube-sync-intra-arrive.md)<br>[`cube_sync_intra_wait`](./cube-sync-intra-wait.md)<br>[`vec_sync_intra_arrive`](./vec-sync-intra-arrive.md)<br>[`vec_sync_intra_wait`](./vec-sync-intra-wait.md) | 同一group内block（AIC）与单个subblock（AIV）之间的同步。 | 模式4（单个AI Core内，AIC核与单个AIV之间同步） | `*_sync_intra_arrive`为生产者，负责发送通知；<br>`*_sync_intra_wait`为消费者，负责阻塞等待通知到达。 |

四种模式的计数与阻塞过程见[关键特性说明](./key-features.md)。
各接口的配对要求与约束条件见对应接口页的「约束说明」。
