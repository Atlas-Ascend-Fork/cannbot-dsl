# Cube与Vector混合计算

矩阵乘的结果需要继续做激活、归约或量化时，可以在同一个核函数中组合矩阵计算和矢量计算。这类算子称为Mix算子。本节以[矩阵计算](./matrix/matrix-compute.md)和[矢量计算](./vector/compute.md)为基础，介绍两类计算核如何分配任务、传递数据和同步。

## Block与子核

在Ascend 950PR&950DT系列产品上，Mix算子的每个Block包含一个矩阵计算核（AIC）和两个矢量计算核（AIV）。三个核使用相同的Block编号，子核编号为0和1的两个AIV分别记为AIV0和AIV1。

| 执行资源 | 主要计算 | 任务编号 |
| --- | --- | --- |
| AIC | 矩阵乘加 | Block编号 |
| AIV0、AIV1 | 逐元素、归约、量化等矢量计算 | Block编号与子核编号 |

例如，以下表达式为各AIV连续编号：

```python
aiv_index = cbd.get_block_idx() * cbd.get_subblock_dim() + cbd.get_subblock_id()
```

在1∶2配置下，Block 1的两个AIV分别取得编号2和3。它们可以据此分别处理同一矩阵块的上半部分和下半部分。

Host在启动核函数时指定Block数量。以Mix算子为例，启动8个Block时，共有8个AIC和16个AIV参与计算。

## 在计算阶段之间传递数据

同一Block内，AIC和AIV可以通过片上缓冲区传递中间结果。如果后续计算需要其他Block的结果，可以将中间结果写入GM工作区。

| 中间结果的存储位置 | 数据传递示例 | 同步方式 |
| --- | --- | --- |
| 同一Block内配对的AIC和AIV使用的片上缓冲区 | 矩阵结果从L0C搬入UB供AIV使用，或将矢量计算结果从UB搬入L1供AIC使用 | 使用`Buffer`或`RingBuffer`管理缓冲区时，框架自动同步 |
| GM工作区 | AIC将矩阵结果写入GM，AIV再从GM搬入UB，或由AIV写入GM，AIC再搬入L1 | 由开发者显式进行核间同步，即使读写双方属于同一Block |

## 使用RingBuffer组织片上数据

使用`RingBuffer`连续处理多个数据块时，写入方调用`next_write()`取得本次写入的Tensor，读取方调用`next_read()`取得对应的Tensor。两端应按相同的数据块顺序访问缓冲区。

例如，矩阵乘加完成后，AIC通过[mem_copy](../../../api/simd/data-movement/basic/mem-copy.md)将结果从L0C搬入UB，AIV从UB读取数据进行计算。框架保证AIV在搬入完成后读取，并在AIV读完后才允许AIC再次写入同一块UB。这与[核内复用缓冲区](./memory-model.md#ringbuffer轮转时的同步)遵循相同的读写规则。

## 使用GM工作空间连接阶段

前后两个计算阶段采用不同的任务划分时，可以将中间结果写入GM工作区。例如，多个AIV各自写入一部分数据，AIC需要读取这些数据组成的完整矩阵块。

AIC读取前要等待所有负责该矩阵块的AIV写完。下一轮仍要使用同一块工作区时，AIV还需等待AIC读完。参与同步的核由矩阵块的读写范围决定，具体用法见[使用BlockSync进行核间同步](../advanced/synchronization.md#使用blocksync进行核间同步)。

## 将矩阵计算结果按行分配给两个AIV

在同一Block内，使用[partition](../../../api/simd/data-structures/tensor-types/tensor/partition.md)沿行方向划分矩阵结果。Fixpipe将两个行块从L0C分别搬入两个AIV各自的UB。

![AIC将L0C中的结果按行分给两个AIV，两个AIV各自读取UB中的行块并继续计算。](../../figures/cube-vector-stage-handoff.svg)

例如，一个结果块有32行，每个AIV接收16行。各AIV按接收的行数分配UB缓冲区，再对各自的16行数据进行量化。

> [!NOTE]说明
> 开发者决定每个AIV处理哪些行，并按分区后的形状分配UB缓冲区。框架根据这些缓冲区的读写自动同步，无需再调用`BlockSync`。

使用多块缓冲区安排预取时，容量和读写顺序的选择见[片上存储复用与流水](../advanced/onchip-memory.md)。矩阵乘加与结果搬出的并行执行见[UnitFlag](../../../api/simd/compute/matrix/mmad-features/key-features-unit-flag.md)。

## 验证混合计算

- 检查各阶段的逻辑形状、物理布局和分区范围是否匹配。
- 验证参与计算的各核之间的数据划分，包含尾块和部分核没有有效数据的情况。
- 使用GM工作空间时，检查写入、读取及存储复用之间的核间依赖。
- 结合性能分析确认预取和计算是否实际重叠。

多个计算阶段的通用设计方法见[融合算子设计](../advanced/fusion-design.md)。
