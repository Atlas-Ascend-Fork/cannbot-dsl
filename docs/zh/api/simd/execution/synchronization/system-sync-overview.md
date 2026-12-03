# 系统同步能力概述

在编程中，同步是指协调多个执行单元（如线程、进程等）对共享资源的访问顺序和时机来确保程序的正确性。
如果没有同步来严格控制执行顺序，则会出现结果不一致、行为不可预测等多种问题。

核间同步是指在一次kernel启动内，协调AIC与AIV之间、以及不同AI Core之间的执行顺序，
通过四种同步控制模式实现。下图展示了四种同步控制模式，其中group配置以1：2
（即每个block由1个AIC与2个AIV构成，详见[核间同步能力概述](./inter-core-sync-overview.md)）为例，
各模式的功能描述如下。

![四种核间同步控制模式示意图](../../../figures/3510_sync_control_mode_diagram.svg)

- 模式0：AI Core核间的同步控制。对于AIC全核场景，同步所有的AIC核，直到所有的AIC核都执行到
  `cube_sync_block_arrive`时，`cube_sync_block_wait`后续的指令才会执行；对于AIV全核场景，
  同步所有的AIV核，直到所有的AIV核都执行到`vec_sync_block_arrive`时，
  `vec_sync_block_wait`后续的指令才会执行。
- 模式1：AI Core内部，AIV核之间的同步控制。如果两个AIV核都运行了`vec_sync_block_arrive`，
  `vec_sync_block_wait`后续的指令才会执行。
- 模式2：AI Core内部，AIC与AIV之间的同步控制。在AIC核执行`cube_sync_block_arrive`之后，
  两个AIV上`vec_sync_block_wait`后续的指令才会继续执行；两个AIV都执行`vec_sync_block_arrive`后，
  AIC上`cube_sync_block_wait`后续的指令才能执行。
- 模式4：AI Core内部，AIC与单个AIV之间的同步控制。在单个AIV核执行`vec_sync_intra_arrive`之后，
  AIC上`cube_sync_intra_wait`后续的指令才会继续执行；AIC执行`cube_sync_intra_arrive`后，
  单个AIV上`vec_sync_intra_wait`后续的指令才能执行。AIV0与AIV1可单独触发AIC等待。
  本模式由 `*_sync_intra_*` 接口实现。

| 接口名称 | 同步范围 | 对应模式 | 功能简述 |
| --- | --- | --- | --- |
| [`cube_sync_block_arrive`](./cube-sync-block-arrive.md)<br>[`cube_sync_block_wait`](./cube-sync-block-wait.md)<br>[`vec_sync_block_arrive`](./vec-sync-block-arrive.md)<br>[`vec_sync_block_wait`](./vec-sync-block-wait.md) | 组间同步，即不同group之间所有block（所有AIC或所有AIV）之间的同步。 | 模式0（同步等待全部AIC或全部AIV执行结束） | `*_sync_block_arrive`为生产者，负责发送通知；<br>`*_sync_block_wait`为消费者，负责阻塞等待通知到达。 |
| [`vec_sync_block_arrive`](./vec-sync-block-arrive.md)<br>[`vec_sync_block_wait`](./vec-sync-block-wait.md) | 组内subblock间的同步，即同一group内不同subblock（AIV）之间的同步。 | 模式1（单个AI Core内，全部AIV之间的同步） | `vec_sync_block_arrive`为生产者，负责发送通知；<br>`vec_sync_block_wait`为消费者，负责阻塞等待通知到达。 |
| [`cube_sync_block_arrive`](./cube-sync-block-arrive.md)<br>[`cube_sync_block_wait`](./cube-sync-block-wait.md)<br>[`vec_sync_block_arrive`](./vec-sync-block-arrive.md)<br>[`vec_sync_block_wait`](./vec-sync-block-wait.md) | 同一group内block（AIC）与所有subblock（AIV）之间的同步。 | 模式2（单个AI Core内，AIC与全部AIV之间的同步） | `*_sync_block_arrive`为生产者，负责发送通知；<br>`*_sync_block_wait`为消费者，负责阻塞等待通知到达。 |
| [`cube_sync_intra_arrive`](./cube-sync-intra-arrive.md)<br>[`cube_sync_intra_wait`](./cube-sync-intra-wait.md)<br>[`vec_sync_intra_arrive`](./vec-sync-intra-arrive.md)<br>[`vec_sync_intra_wait`](./vec-sync-intra-wait.md) | 同一group内block（AIC）与单个subblock（AIV）之间的同步。 | 模式4（单个AI Core内，AIC核与单个AIV之间同步） | `*_sync_intra_arrive`为生产者，负责发送通知；<br>`*_sync_intra_wait`为消费者，负责阻塞等待通知到达。 |
| [`global_sync_all`](./global-sync-all.md) | 本次kernel启动内全部AI Core之间的同步。 | 模式0 + 模式2 | 核间同步易用性接口，一次调用依次完成模式2、模式0、模式0、模式2四次同步，完成全部AIC与全部AIV的全核同步。 |

各模式具体的计数与阻塞过程，请参考[关键特性说明](./key-features.md)。
