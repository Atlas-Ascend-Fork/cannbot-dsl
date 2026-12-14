# 概述

同一核内的搬运和计算可以并行执行。两条流水读写同一块由 `Buffer` 或 `RingBuffer` 管理的片上缓冲区时，框架自动保证写完后再读、读完后再覆盖。

## 数据搬运与同步

在[同一个 AIV 上的连续搬运示例](../vec-sync-notify.md#调用示例)中，数据依次经过 UB 缓冲区和 GM 工作区。

- **通过 UB 缓冲区传递数据**。MTE2 将输入写入 UB 缓冲区 `send`，MTE3 从 `send` 读取数据并写入 GM 工作区 `workspace`。框架自动保证 MTE3 在 MTE2 写完 `send` 后再读取。
- **通过 GM 工作区传递数据**。接下来，MTE2 要读回 MTE3 刚写入的 `workspace`。这两次搬运依赖的是 GM 中的数据，需用 [vec_sync_notify](../vec-sync-notify.md) 和 [vec_sync_wait](../vec-sync-wait.md) 使 MTE2 等待 MTE3 写完。

[AIC 上的搬运](../cube-sync-notify.md#调用示例)遵循相同原则。FIXPIPE 将计算结果写入 GM 工作区后，MTE2 读回前需要等待 FIXPIPE 写入完成。

> [!CAUTION]同一流水连续写入
> 同一流水中的搬运指令按顺序发射、异步执行。第二次搬运开始时，第一次搬运可能还未写完。
>
> 当 MTE2 连续两次从 GM 搬入数据，且两次写入的区域重叠时，框架不会自动在两次搬运之间插入同步。要让重叠区域保留第二次写入的数据，需在两次搬运之间手动进行[单流水同步](../vec-pipe-barrier.md#单流水同步)。

## Scalar 读取 VF 的结果

矢量函数（VF）执行后，标量单元（Scalar）可以从 UB 读取计算结果，也可以从特殊寄存器读取指令的执行状态。

- **读取 UB 中的数据**。在 [vstore_first 示例](../../../compute/vector/store/vstore-first.md#scalar-读取-ub-中的元素)中，VF 写入 `ub[0]`，Scalar 随后读取 `ub[0]`。框架根据对同一 UB 缓冲区的读写自动同步。
- **读取特殊寄存器中的状态**。在 [get_squeeze_status 示例](../../special-registers/get-squeeze-status.md#调用示例)中，VF 将筛选出的元素写入 UB，地址寄存器（AR）记录写入的有效字节数。Scalar 通过 `get_squeeze_status()` 查询这个字节数。

> [!NOTE]说明
> UB 缓冲区的自动同步不包括对 AR 的访问。调用 `get_squeeze_status()` 前，需使用 [vec_sync_notify](../vec-sync-notify.md) 和 [vec_sync_wait](../vec-sync-wait.md) 使 Scalar 等待 Vector 更新 AR。
