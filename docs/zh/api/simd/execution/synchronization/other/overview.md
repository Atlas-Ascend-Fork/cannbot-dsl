# 概述

> [!NOTE]说明
> 本组接口在当前版本中仍可使用。新代码建议采用下表中的推荐写法。

## 接口迁移

### 核内同步

| 原调用 | 推荐写法 | 等待范围 |
| --- | --- | --- |
| [`cbd.vec_sync_pipe(pipe)`](../vec-sync-pipe.md) | [cbd.vec_pipe_barrier(pipe)](../vec-pipe-barrier.md) | 本 AIV 的指定流水 |
| [`cbd.vec_sync_all()`](../vec-sync-all.md) | [cbd.vec_pipe_barrier(cbd.PIPE.ALL)](../vec-pipe-barrier.md) | 本 AIV 的所有流水 |
| [`cbd.cube_sync_pipe(pipe)`](../cube-sync-pipe.md) | [cbd.cube_pipe_barrier(pipe)](../cube-pipe-barrier.md) | 本 AIC 的指定流水 |
| [`cbd.cube_sync_all()`](../cube-sync-all.md) | [cbd.cube_pipe_barrier(cbd.PIPE.ALL)](../cube-pipe-barrier.md) | 本 AIC 的所有流水 |

### 核间同步

根据参与核和通知方向选择 [BlockSync](../block-sync.md#选择同步场景) 的同步场景。原接口的发送端和接收端分别改为 `sync.arrive(pipe)` 和 `sync.wait(pipe)`。两端使用相同的 `scenario` 和 `flag_id`，各自保留原来的流水参数。

| 原同步方式 | `cbd.BlockSync` 的 `scenario` |
| --- | --- |
| 模式 0，所有 AIC 或所有 AIV 之间的全核同步 | `all_cube_to_cube` 或 `all_vec_to_vec` |
| 模式 1，同一 Block 内两个 AIV 之间的同步 | `block_vec_to_vec` |
| 模式 2，同一 Block 内，AIC 通知全部 AIV | `block_cube_to_vec` |
| 模式 2，同一 Block 内，全部 AIV 通知 AIC | `block_vec_to_cube` |
| 模式 4，同一 Block 内，AIC 通知指定 AIV | `block_cube_to_vec0` 或 `block_cube_to_vec1` |
| 模式 4，同一 Block 内，指定 AIV 通知 AIC | `block_vec0_to_cube` 或 `block_vec1_to_cube` |

例如，AIC 通过 FIXPIPE 将结果写回 GM，只有本组的 AIV1 需要读回。原接口在 AIC 侧使用 `sync_id=19`，在 AIV1 侧使用 `sync_id=3`。

改用 `cbd.BlockSync("block_cube_to_vec1", flag_id=3)` 时，两端共用 AIV1 的编号 3。框架根据 `vec1` 计算 AIC 侧的编号。

| 参与核 | 原调用 | 使用 `BlockSync` 时的调用 |
| --- | --- | --- |
| AIC | `cbd.cube_sync_intra_arrive(cbd.PIPE.FIXPIPE, 19)` | [arrive(cbd.PIPE.FIXPIPE)](../block-sync-arrive.md) |
| AIV1 | `cbd.vec_sync_intra_wait(cbd.PIPE.MTE2, 3)` | [wait(cbd.PIPE.MTE2)](../block-sync-wait.md) |

### 全核同步

[global_sync_all](../global-sync-all.md#约束说明) 同时等待本核的前序操作和其他参与核。迁移时，各参与核先执行全流水同步，再使用 `BlockSync` 进行核间同步。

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
| [`global_sync_all`](../global-sync-all.md) | 本次启动的全部参与核 | 全核同步 | Cube 算子、Vector 算子使用模式 0，Mix 算子使用模式 0 和模式 2 |
