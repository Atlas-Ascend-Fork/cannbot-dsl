# 概述

以下同步接口后续版本会废弃，当前仍可调用。默认情况下，同一进程首次调用每个接口时，框架会提示对应的迁移方法。

## 接口迁移

### 核内同步

| 原接口 | 推荐写法 | 等待范围 |
| --- | --- | --- |
| [cbd.vec_sync_pipe](../vec-sync-pipe.md) | `cbd.vec_pipe_barrier(pipe)` | 本AIV的指定流水 |
| [cbd.vec_sync_all](../vec-sync-all.md) | `cbd.vec_pipe_barrier(cbd.PIPE.ALL)` | 本AIV的所有流水 |
| [cbd.cube_sync_pipe](../cube-sync-pipe.md) | `cbd.cube_pipe_barrier(pipe)` | 本AIC的指定流水 |
| [cbd.cube_sync_all](../cube-sync-all.md) | `cbd.cube_pipe_barrier(cbd.PIPE.ALL)` | 本AIC的所有流水 |

各核支持的流水取值见[vec_pipe_barrier](../vec-pipe-barrier.md)和[cube_pipe_barrier](../cube-pipe-barrier.md)。

### 缓冲区互斥

> [!CAUTION]注意
> 以下四个接口在后续版本可能存在变更，暂不支持应用于生产环境。

| 执行核 | 获取缓冲区 | 释放缓冲区 |
| --- | --- | --- |
| AIV | `cbd.vec_get_buf` | `cbd.vec_release_buf` |
| AIC | `cbd.cube_get_buf` | `cbd.cube_release_buf` |

读写双方使用同一块由`Buffer`或`RingBuffer`管理的片上缓冲区时，框架会自动保证写完后再读、读完后再覆盖。详见[缓冲区自动同步](../../../../../guide/programming/model/memory-model.md#自动同步原理)。

如果还需要限制多个执行单元同时访问其他共享资源，须另行保证互斥，不能直接删除原有的获取和释放操作。

### 核间同步

根据参与核和通知方向选择[BlockSync](../block-sync.md#选择同步场景)的同步场景。原接口的发送端和接收端分别改为`sync.arrive(pipe)`和`sync.wait(pipe)`。两端使用相同的`scenario`和`flag_id`，各自保留原来的流水参数。

| 原同步方式 | `cbd.BlockSync`的`scenario` |
| --- | --- |
| 模式0，所有AIC或所有AIV之间的全核同步 | `all_cube_to_cube`或`all_vec_to_vec` |
| 模式1，同一Block内两个AIV之间的同步 | `block_vec_to_vec` |
| 模式2，同一Block内，AIC通知全部AIV | `block_cube_to_vec` |
| 模式2，同一Block内，全部AIV通知AIC | `block_vec_to_cube` |
| 模式4，同一Block内，AIC通知指定AIV | `block_cube_to_vec0`或`block_cube_to_vec1` |
| 模式4，同一Block内，指定AIV通知AIC | `block_vec0_to_cube`或`block_vec1_to_cube` |

例如，AIC通过FIXPIPE将结果写回GM，只有本组的AIV1需要读回。原接口在AIC侧使用`sync_id=19`，在AIV1侧使用`sync_id=3`。

改用`sync = cbd.BlockSync("block_cube_to_vec1", flag_id=3)`时，两端共用AIV1的编号3。框架根据`vec1`计算AIC侧的编号。

| 参与核 | 原调用 | 使用`BlockSync`时的调用 |
| --- | --- | --- |
| AIC | `cbd.cube_sync_intra_arrive(cbd.PIPE.FIXPIPE, 19)` | `sync.arrive(cbd.PIPE.FIXPIPE)` |
| AIV1 | `cbd.vec_sync_intra_wait(cbd.PIPE.MTE2, 3)` | `sync.wait(cbd.PIPE.MTE2)` |

### 全核同步

[global_sync_all](../global-sync-all.md#约束说明)同时等待本核的前序操作和其他参与核。迁移时，各参与核先执行全流水同步，再使用`BlockSync`进行核间同步。

## 核间接口与参与核

| 接口 | 所在核 | 角色 | 对应模式 |
| --- | --- | --- | --- |
| [cube_sync_block_arrive](../cube-sync-block-arrive.md) | AIC | 生产者，负责发送通知 | 模式0、模式2 |
| [cube_sync_block_wait](../cube-sync-block-wait.md) | AIC | 消费者，负责阻塞等待通知到达 | 模式0、模式2 |
| [cube_sync_intra_arrive](../cube-sync-intra-arrive.md) | AIC | 生产者，负责向单个AIV发送通知 | 模式4 |
| [cube_sync_intra_wait](../cube-sync-intra-wait.md) | AIC | 消费者，负责阻塞等待单个AIV的通知到达 | 模式4 |
| [vec_sync_block_arrive](../vec-sync-block-arrive.md) | AIV | 生产者，负责发送通知 | 模式0、模式1、模式2 |
| [vec_sync_block_wait](../vec-sync-block-wait.md) | AIV | 消费者，负责阻塞等待通知到达 | 模式0、模式1、模式2 |
| [vec_sync_intra_arrive](../vec-sync-intra-arrive.md) | AIV | 生产者，负责向AIC发送通知 | 模式4 |
| [vec_sync_intra_wait](../vec-sync-intra-wait.md) | AIV | 消费者，负责阻塞等待AIC的通知到达 | 模式4 |
| [global_sync_all](../global-sync-all.md) | 本次启动的全部参与核 | 全核同步 | Cube算子、Vector算子使用模式0，Mix算子使用模式0和模式2 |
