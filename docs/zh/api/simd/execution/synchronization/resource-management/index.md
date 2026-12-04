# 核间同步


本目录介绍协调AIC与AIV之间、以及不同AI Core之间执行顺序的公开接口。

## 适用范围

片上内存（L1 Buffer、UB、L0 Buffer等）的数据依赖由框架自动管理；
GM等workspace上的同步可以使用本章节开放的同步接口。

## 能力概述

| 入口 | 内容 |
| --- | --- |
| [核间同步能力概述](../inter-core-sync-overview.md) | 核间同步的使用场景、核的层级结构、支持的核间同步场景与配对约束 |
| [关键特性说明](../key-features.md) | 四种核间同步控制模式各自的计数与阻塞过程 |
| [系统同步能力概述](../system-sync-overview.md) | AI Core同步的分类、四种核间同步控制模式，以及核间同步接口总表 |

## 接口

| 接口 | 所在核 | 角色 | 对应模式 |
| --- | --- | --- | --- |
| [`cube_sync_block_arrive`](../cube-sync-block-arrive.md) | AIC | 生产者，负责发送通知 | 模式0、模式2 |
| [`cube_sync_block_wait`](../cube-sync-block-wait.md) | AIC | 消费者，负责阻塞等待通知到达 | 模式0、模式2 |
| [`cube_sync_intra_arrive`](../cube-sync-intra-arrive.md) | AIC | 生产者，负责向单个AIV发送通知 | 模式4 |
| [`cube_sync_intra_wait`](../cube-sync-intra-wait.md) | AIC | 消费者，负责阻塞等待单个AIV的通知到达 | 模式4 |
| [`vec_sync_block_arrive`](../vec-sync-block-arrive.md) | AIV | 生产者，负责发送通知 | 模式0、模式1、模式2 |
| [`vec_sync_block_wait`](../vec-sync-block-wait.md) | AIV | 消费者，负责阻塞等待通知到达 | 模式0、模式1、模式2 |
| [`vec_sync_intra_arrive`](../vec-sync-intra-arrive.md) | AIV | 生产者，负责向AIC发送通知 | 模式4 |
| [`vec_sync_intra_wait`](../vec-sync-intra-wait.md) | AIV | 消费者，负责阻塞等待AIC的通知到达 | 模式4 |
| [`global_sync_all`](../global-sync-all.md) | AIC与AIV | 核间同步易用性接口，一次调用完成本次kernel启动内全部AI Core之间的同步 | 模式0 + 模式2 |
