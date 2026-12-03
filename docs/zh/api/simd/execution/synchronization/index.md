# 同步控制

本目录介绍硬件流水类型、核间同步接口和GroupSync。CANNBot-DSL会自动处理大多数核内数据依赖；只有需要显式控制设备顺序或跨核协作时，才使用这些接口。

## 目录

| 入口 | 内容 |
| --- | --- |
| [核间同步能力概述](./inter-core-sync-overview.md) | 核间同步的使用场景通常是 |
| [关键特性说明](./key-features.md) | 本章节配合时序图介绍四种核间同步控制模式各自实现的原理 |
| [系统同步能力概述](./system-sync-overview.md) | 在编程中，同步是指协调多个执行单元（如线程、进程等）对共享资源的访问顺序和时机来确保程序的正确性 |
| [GroupSync](./group-sync.md) | `GroupSync`使用GM工作区协调多个生产者和消费者按轮次复用槽位 |
| [acquire](./acquire.md) | 获取生产者凭据，等待指定轮次对应槽位可复用 |
| [commit](./commit.md) | 提交一次生产者完成通知 |
| [wait](./wait.md) | 获取消费者凭据，等待指定轮次的生产者全部完成 |
| [release](./release.md) | 提交一次消费者完成通知，允许后续轮次复用槽位 |
| [cube_sync_block_arrive](./cube-sync-block-arrive.md) | 在指定`pipe`的前序指令完成后发送核间同步通知，参与范围由`mode`指定 |
| [cube_sync_block_wait](./cube-sync-block-wait.md) | 本接口等待核间同步通知，在对应`flag_id`的计数器非0后解除指定`pipe`后续指令的阻塞，并消费一次通知 |
| [cube_sync_intra_arrive](./cube-sync-intra-arrive.md) | 在指定`pipe`的前序指令完成后，向同一group内指定AIV发送同步通知 |
| [cube_sync_intra_wait](./cube-sync-intra-wait.md) | 本接口等待同一group内指定AIV的同步通知，在对应计数器非0后解除指定`pipe`后续指令的阻塞，并消费一次通知 |
| [vec_sync_block_arrive](./vec-sync-block-arrive.md) | 在指定`pipe`的前序指令完成后发送核间同步通知，参与范围由`mode`指定 |
| [vec_sync_block_wait](./vec-sync-block-wait.md) | 本接口等待核间同步通知，在对应`flag_id`的计数器非0后解除指定`pipe`后续指令的阻塞，并消费一次通知 |
| [vec_sync_intra_arrive](./vec-sync-intra-arrive.md) | 在指定`pipe`的前序指令完成后，向同一group内AIC发送同步通知 |
| [vec_sync_intra_wait](./vec-sync-intra-wait.md) | 本接口等待同一group内AIC的同步通知，在对应计数器非0后解除指定`pipe`后续指令的阻塞，并消费一次通知 |
| [global_sync_all](./global-sync-all.md) | 本接口先等待各执行核的前序流水操作完成，再完成本次Kernel启动内全部参与核之间的同步 |

流水类型定义见[PIPE](../../data-structures/pipeline.md)。

[核间同步](./resource-management/index.md)的说明见对应页面。
