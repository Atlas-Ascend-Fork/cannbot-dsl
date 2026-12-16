# 概述

> [!NOTE]说明
> 本组接口在当前版本中仍可使用。新代码建议采用下表中的推荐写法。

## 接口迁移

### 核内同步

| 原调用 | 推荐写法 | 等待范围 |
| --- | --- | --- |
| [`cbd.vec_sync_pipe(pipe)`](../vec-sync-pipe.md) | [cbd.vec_pipe_barrier(pipe)](../vec-pipe-barrier.md) | 本AIV的指定流水 |
| [`cbd.vec_sync_all()`](../vec-sync-all.md) | [cbd.vec_pipe_barrier(cbd.PIPE.ALL)](../vec-pipe-barrier.md) | 本AIV的所有流水 |
| [`cbd.cube_sync_pipe(pipe)`](../cube-sync-pipe.md) | [cbd.cube_pipe_barrier(pipe)](../cube-pipe-barrier.md) | 本AIC的指定流水 |
| [`cbd.cube_sync_all()`](../cube-sync-all.md) | [cbd.cube_pipe_barrier(cbd.PIPE.ALL)](../cube-pipe-barrier.md) | 本AIC的所有流水 |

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

改用`cbd.BlockSync("block_cube_to_vec1", flag_id=3)`时，两端共用AIV1的编号3。框架根据`vec1`计算AIC侧的编号。

| 参与核 | 原调用 | 使用`BlockSync`时的调用 |
| --- | --- | --- |
| AIC | `cbd.cube_sync_intra_arrive(cbd.PIPE.FIXPIPE, 19)` | [arrive(cbd.PIPE.FIXPIPE)](../block-sync-arrive.md) |
| AIV1 | `cbd.vec_sync_intra_wait(cbd.PIPE.MTE2, 3)` | [wait(cbd.PIPE.MTE2)](../block-sync-wait.md) |

### 全核同步

[global_sync_all](../global-sync-all.md#约束说明)同时等待本核的前序操作和其他参与核。迁移时，各参与核先执行全流水同步，再使用`BlockSync`进行核间同步。

## 核间接口与参与核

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
| [`global_sync_all`](../global-sync-all.md) | 本次启动的全部参与核 | 全核同步 | Cube算子、Vector算子使用模式0，Mix算子使用模式0和模式2 |
