# 数据搬运总体说明

数据搬运用于在GM、UB、L1 Buffer、L0A Buffer、L0B Buffer、L0C Buffer等存储空间之间传输数据。常用搬运通过[`mem_copy`](./basic/mem-copy.md)完成，需要指定额外搬运选项时使用[`copy_options`](./basic/copy-options.md)。

## 硬件架构与存储单元

在NPU架构版本3510中，AIC负责矩阵计算，AIV负责矢量计算。输入和结果通常存放在GM，计算所需的数据按用途搬到对应的片上存储。

![NPU架构版本3510下的AI Core硬件架构与同步关系](../../figures/npu_3510_hw_arch_sync.svg)

矢量计算通常从GM将输入搬到UB，处理后再写回GM。矩阵输入从GM经L1 Buffer分别搬到L0A Buffer和L0B Buffer，计算结果保存在L0C Buffer。结果可直接写回GM，也可搬到UB做矢量后处理，或回到L1 Buffer供后续矩阵计算。矢量侧准备的数据也可从UB搬到L1 Buffer，供矩阵计算使用。

| 存储单元 | 主要用途 |
| --- | --- |
| GM | 保存Kernel的输入、输出及共享数据。 |
| UB | 保存矢量计算的输入、输出和中间结果，也可接收AIC搬出的矩阵结果。 |
| L1 Buffer | 暂存矩阵输入，为L0A Buffer和L0B Buffer提供数据。 |
| L0A Buffer、L0B Buffer | 分别存放矩阵乘的左、右操作数。 |
| L0C Buffer | 存放矩阵乘的累加结果。 |
| BIAS | 存放矩阵乘使用的偏置。 |
| Fixpipe Buffer | 存放矩阵结果搬出时使用的逐通道量化或激活参数。 |
| SIMD寄存器 | 矢量数据寄存器和掩码寄存器分别保存数据和掩码，通过加载、存储操作与UB交换数据。 |

## 搬运方向说明

| 分类 | 搬运方向 | 典型用途 | 数据类型说明 |
| --- | --- | --- | --- |
| 矢量数据搬运 | [GM→UB](./vector/gm-to-ub.md) | 将输入搬到UB，供矢量计算使用。 | [普通DMA与NDDMA](./vector/gm-to-ub.md#支持的数据类型) |
| 矢量数据搬运 | [UB→GM](./vector/ub-to-gm.md) | 将矢量处理结果写回GM。 | [普通搬出与原子写回](./vector/ub-to-gm.md#支持的数据类型) |
| 矢量数据搬运 | [UB→UB](./vector/ub-to-ub.md) | 在UB内复制数据。 | [同类型复制](./vector/ub-to-ub.md#支持的数据类型) |
| 矢量数据搬运 | [UB→L1 Buffer](./vector/ub-to-l1.md) | 将矢量侧准备的数据交给矩阵侧。 | [普通搬运与多源拼接](./vector/ub-to-l1.md#支持的数据类型) |
| 矢量数据搬运 | [L1 Buffer→UB](./vector/l1-to-ub.md) | 将L1 Buffer中的数据搬到指定 AIV 的UB。 | [支持的元素类型](./vector/l1-to-ub.md#支持的数据类型) |
| 矩阵数据搬入 | [GM→L1 Buffer](./matrix/load/gm-to-l1.md) | 将矩阵输入搬到L1 Buffer，可按需要转换排布。 | [各布局的元素类型](./matrix/load/gm-to-l1.md#支持的数据类型) |
| 矩阵数据搬入 | [L1 Buffer→L0A Buffer/L0B Buffer](./matrix/load/l1-to-l0a-l0b.md) | 为矩阵乘准备左、右操作数。 | [矩阵数据与MX缩放因子](./matrix/load/l1-to-l0a-l0b.md#支持的数据类型) |
| 矩阵数据搬入 | [L1 Buffer→BIAS](./matrix/load/l1-to-bias.md) | 搬入矩阵乘使用的偏置。 | [浮点与整数偏置](./matrix/load/l1-to-bias.md#支持的数据类型) |
| 矩阵结果搬出 | [L0C Buffer→GM](./matrix/store/l0c-to-gm.md) | 将矩阵计算结果写回GM。 | [L0C源类型与GM目的类型](./matrix/store/l0c-to-gm.md#支持的数据类型) |
| 矩阵结果搬出 | [L0C Buffer→UB](./matrix/store/l0c-to-ub.md) | 将矩阵结果交给矢量侧继续处理。 | [单目标转换与双目标限制](./matrix/store/l0c-to-ub.md#支持的数据类型) |
| 矩阵结果搬出 | [L0C Buffer→L1 Buffer](./matrix/store/l0c-to-l1.md) | 将矩阵结果留在片上，供后续矩阵计算使用。 | [L0C源类型与L1目的类型](./matrix/store/l0c-to-l1.md#支持的数据类型) |

各通路的对齐、步长和容量要求见对应方向页，读写与存储复用的同步要求见[数据搬运通用约束](./constraints.md)。

特征图和权重搬入、窗口展开及结果写回参见[卷积搬运流程](./convolution/flow.md)。
