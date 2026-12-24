# 概述

本目录汇总CANNBot-DSL中已废弃的接口及调用方式。下表标明废弃项，并列出替代接口或迁移方式。具体废弃范围、适用产品及迁移约束请参见对应的接口文档。

## API列表

**表1** 废弃接口

| 接口名称 | 接口描述 |
| --- | --- |
| [matmul（普通模式）（废弃）](./matmul.md) | 普通模式仍兼容旧版整数写法。新代码请使用[matmul（普通模式）](../simd/compute/matrix/mmad/matmul.md#参数说明)中的枚举写法。 |
| [matmul（MX模式）（废弃）](./matmul-mx.md) | MX模式仍兼容旧版整数写法。新代码请使用[matmul（MX模式）](../simd/compute/matrix/mmad/matmul-mx.md#参数说明)中的枚举写法。 |
| [copy_options（废弃）](./copy-options.md) | 搬运配置仍兼容旧版整数写法。新代码请使用[copy_options](../simd/data-movement/basic/copy-options.md#参数说明)中的枚举写法。 |
| [cube_sync_pipe（废弃）](./cube-sync-pipe.md) | 请使用[`cube_pipe_barrier(pipe)`](../simd/execution/synchronization/cube-pipe-barrier.md)同步当前AIC的指定流水。 |
| [cube_sync_all（废弃）](./cube-sync-all.md) | 请使用[`cube_pipe_barrier(cbd.PIPE.ALL)`](../simd/execution/synchronization/cube-pipe-barrier.md)同步当前AIC的所有流水。 |
| [vec_sync_pipe（废弃）](./vec-sync-pipe.md) | 请使用[`vec_pipe_barrier(pipe)`](../simd/execution/synchronization/vec-pipe-barrier.md)同步当前AIV的指定流水。 |
| [vec_sync_all（废弃）](./vec-sync-all.md) | 请使用[`vec_pipe_barrier(cbd.PIPE.ALL)`](../simd/execution/synchronization/vec-pipe-barrier.md)同步当前AIV的所有流水。 |
| [cube_sync_block_arrive（废弃）](./cube-sync-block-arrive.md) | AIC发送通知时，请按[同步场景](../simd/execution/synchronization/block-sync.md#选择同步场景)使用[`BlockSync.arrive(pipe)`](../simd/execution/synchronization/block-sync-arrive.md)。 |
| [cube_sync_block_wait（废弃）](./cube-sync-block-wait.md) | AIC等待通知时，请按[同步场景](../simd/execution/synchronization/block-sync.md#选择同步场景)使用[`BlockSync.wait(pipe)`](../simd/execution/synchronization/block-sync-wait.md)。 |
| [cube_sync_intra_arrive（废弃）](./cube-sync-intra-arrive.md) | AIC向同一Block内的指定AIV发送通知时，请按[同步场景](../simd/execution/synchronization/block-sync.md#选择同步场景)使用[`BlockSync.arrive(pipe)`](../simd/execution/synchronization/block-sync-arrive.md)。 |
| [cube_sync_intra_wait（废弃）](./cube-sync-intra-wait.md) | AIC等待同一Block内的指定AIV发出通知时，请按[同步场景](../simd/execution/synchronization/block-sync.md#选择同步场景)使用[`BlockSync.wait(pipe)`](../simd/execution/synchronization/block-sync-wait.md)。 |
| [vec_sync_block_arrive（废弃）](./vec-sync-block-arrive.md) | AIV发送通知时，请按[同步场景](../simd/execution/synchronization/block-sync.md#选择同步场景)使用[`BlockSync.arrive(pipe)`](../simd/execution/synchronization/block-sync-arrive.md)。 |
| [vec_sync_block_wait（废弃）](./vec-sync-block-wait.md) | AIV等待通知时，请按[同步场景](../simd/execution/synchronization/block-sync.md#选择同步场景)使用[`BlockSync.wait(pipe)`](../simd/execution/synchronization/block-sync-wait.md)。 |
| [vec_sync_intra_arrive（废弃）](./vec-sync-intra-arrive.md) | AIV向同一Block内的AIC发送通知时，请按[同步场景](../simd/execution/synchronization/block-sync.md#选择同步场景)使用[`BlockSync.arrive(pipe)`](../simd/execution/synchronization/block-sync-arrive.md)。 |
| [vec_sync_intra_wait（废弃）](./vec-sync-intra-wait.md) | AIV等待同一Block内的AIC发出通知时，请按[同步场景](../simd/execution/synchronization/block-sync.md#选择同步场景)使用[`BlockSync.wait(pipe)`](../simd/execution/synchronization/block-sync-wait.md)。 |
| [global_sync_all（废弃）](./global-sync-all.md) | 各参与核先执行全流水同步，再使用[BlockSync](../simd/execution/synchronization/block-sync.md)进行核间同步。 |
| [vec_get_buf（废弃）](./buffer-mutex.md) | AIV获取逻辑缓冲区。对于框架管理的片上缓冲区，请改用[缓冲区自动同步](../../guide/programming/model/memory-model.md#自动同步的适用范围)。 |
| [vec_release_buf（废弃）](./buffer-mutex.md) | AIV释放逻辑缓冲区。对于框架管理的片上缓冲区，请改用[缓冲区自动同步](../../guide/programming/model/memory-model.md#自动同步的适用范围)。 |
| [cube_get_buf（废弃）](./buffer-mutex.md) | AIC获取逻辑缓冲区。对于框架管理的片上缓冲区，请改用[缓冲区自动同步](../../guide/programming/model/memory-model.md#自动同步的适用范围)。 |
| [cube_release_buf（废弃）](./buffer-mutex.md) | AIC释放逻辑缓冲区。对于框架管理的片上缓冲区，请改用[缓冲区自动同步](../../guide/programming/model/memory-model.md#自动同步的适用范围)。 |
| [full_mask（废弃）](./full-mask.md) | 请改用[`cbd.reg.create_mask()`](../simd/compute/vector/mask/create-mask.md)生成全有效掩码。若原调用指定了位宽，请通过`elem_bits`传入相同的值。 |
