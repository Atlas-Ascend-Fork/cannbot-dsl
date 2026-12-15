# 概述

在同一个矩阵计算核（AIC）或矢量计算核（AIV）内，不同流水可以并行执行。核内同步用于保证有数据依赖的指令按要求的顺序读写数据。

## 何时需要手动同步

使用 `Buffer` 或 `RingBuffer` 管理片上缓冲区时，CANNBot-DSL 默认根据读写依赖自动插入同步指令，保证写完后再读、读完后再覆盖。详见[缓冲区自动同步](../../../../../guide/programming/model/memory-model.md#自动同步原理)。

核内需要手动同步的常见场景包括以下三种。

- **不同流水通过 GM 传递数据**。一条流水将数据写入全局内存（GM）工作区，另一条流水[从同一工作区读回数据](../vec-sync-notify.md#调用示例)前，需等待写入完成。
- **读取其他执行单元更新的特殊寄存器**。例如，标量单元调用 [get_squeeze_status](../../special-registers/get-squeeze-status.md#调用示例) 前，需等待矢量单元更新寄存器。
- **同一流水的写后写依赖**。两次写入的区域重叠，且都不读取原值时，框架不会自动保证写入顺序。若需保留后一次写入的结果，例如[先将缓冲区清零，再写入有效数据](../vec-pipe-barrier.md#单流水同步)，需在两次写入之间进行单流水同步。

## 如何选择核内同步方式

| 同步方式 | 适用场景 | AIC 接口 | AIV 接口 |
| --- | --- | --- | --- |
| 多流水同步 | 一条流水需要等待另一条流水完成操作 | [cube_sync_notify](../cube-sync-notify.md#调用示例) 与 [cube_sync_wait](../cube-sync-wait.md) | [vec_sync_notify](../vec-sync-notify.md) 与 [vec_sync_wait](../vec-sync-wait.md) |
| 单流水同步 | 同一流水的后续指令必须等待前序指令完成，`pipe` 设为该流水 | [cube_pipe_barrier](../cube-pipe-barrier.md#调用示例) | [vec_pipe_barrier](../vec-pipe-barrier.md) |
| 全流水同步 | 需要等待本核所有流水的前序指令完成，`pipe` 设为 `cbd.PIPE.ALL` | [cube_pipe_barrier](../cube-pipe-barrier.md) | [vec_pipe_barrier](../vec-pipe-barrier.md#全流水同步) |

以下两类访存操作有专门的同步接口。

- **标量访存**。需要等待标量单元完成对指定存储空间的访问时，使用 [data_barrier](../data-barrier.md)。
- **矢量访存**。同一矢量函数（VF）内的指令读写重叠的 UB 区域，且寄存器依赖无法保证读写顺序时，使用 [vmem_bar](../../../compute/vector/synchronization/vmem-bar.md)。
