# 概述

## 同步控制概述

在 Ascend 950PR&950DT系列产品上，计算单元和搬运单元可以并行执行。后一条指令开始执行时，前一条指令可能还在读写数据。存在数据依赖时，需要通过同步保证访问顺序。

### 自动同步与手动同步

使用 `Buffer` 或 `RingBuffer` 管理片上缓冲区时，CANNBot-DSL 默认根据搬运与计算对同一块缓冲区的读写进行**自动同步**。

- **读取数据**。缓冲区中的数据写完后，读取方才能使用。
- **复用缓冲区**。所有读取方都读完当前数据后，写入方才能覆盖。

[同一核内的搬运与计算](../../../../guide/programming/model/memory-model.md#搬运与计算的依赖)遵循这两条规则。同一 Block 内配对的矩阵计算核（AIC）与矢量计算核（AIV）通过[框架管理的 UB 或 L1](../../../../guide/programming/model/cube-and-mix.md#在计算阶段之间传递数据)传递数据时，同样无需为这些依赖调用同步接口。

当程序还需要控制其他操作的执行顺序时，开发者需按同步范围选择接口。下表列出常见的**手动同步**需求。

| 同步需求 | 同步方式 |
| --- | --- |
| 不同流水或不同核通过全局内存（GM）工作区传递中间结果 | 同一核内使用[多流水同步](./intra-core/overview.md#数据搬运与同步)，不同核之间使用[核间同步](./inter-core-sync-overview.md#如何选择核间同步方式) |
| 读取其他执行单元更新的特殊寄存器 | 按接口要求等待状态更新完成，见 [Scalar 读取 VF 的结果](./intra-core/overview.md#scalar-读取-vf-的结果) |
| 后续指令必须等待指定流水或本核所有流水的前序指令完成 | 根据等待范围选择[单流水同步](./vec-pipe-barrier.md#单流水同步)或[全流水同步](./vec-pipe-barrier.md#全流水同步) |
| 同一矢量函数（VF）内，矢量指令读写重叠的 UB 区域，寄存器依赖无法保证所需的访问顺序 | 使用 [vmem_bar](../../compute/vector/synchronization/vmem-bar.md) 控制访存顺序 |

> [!NOTE]说明
> 从 GM 搬入输入、向 GM 写回输出时，搬入和搬出可以通过同一块 UB 缓冲区传递数据，框架会自动同步。如果另一条流水要从 GM 读回刚写出的结果，则需手动同步。

### 核内同步与核间同步

同一 AIC 或 AIV 内各执行单元之间的同步称为[核内同步](./intra-core/overview.md)。不同核之间的同步称为[核间同步](./inter-core-sync-overview.md)，包括同一 Block 内的 AIC 与 AIV 之间的同步。

下图展示 Ascend 950PR&950DT系列产品上的计算单元、搬运单元和存储位置。

![Ascend 950PR&950DT系列产品上的计算单元、搬运单元和存储位置](../../../figures/npu_3510_hw_arch_sync.svg)

### 核内同步原理

#### 为什么需要核内同步

同一 AIV 上，Vector 单元和 DMA 搬运单元可以并行执行。以矢量加法为例，输入和输出都要经过统一缓冲区（Unified Buffer，UB）。图中的编号与下面的步骤一一对应。

1. MTE2 将输入从 GM 搬入 UB。
2. Vector 单元读取 UB 中的输入，将加法结果写入 UB。
3. MTE3 将结果从 UB 搬回 GM。

![矢量加法数据流。GM 经 MTE2 搬入 UB，Vector 单元从 UB 读取输入并写回结果，MTE3 再将结果从 UB 搬回 GM。](../../../figures/intra-core-vector-dataflow.svg)

下图按时间顺序展示三个单元的配合。MTE2 写完输入后，Vector 单元才能读取输入。Vector 单元写完结果后，MTE3 才能搬出结果。

![矢量加法的核内流水时序。Vector 等待 MTE2 搬入数据，MTE3 等待 Vector 写完结果。](../../../figures/intra-core-vector-timing.svg)

> [!NOTE]说明
> 在[矢量加法示例](../../../../guide/programming/model/vector/compute.md#矢量加法示例)中，搬入和计算共用输入缓冲区，计算和搬出共用输出缓冲区。框架自动处理图中的两处依赖。

#### 硬件流水

| 流水 | 典型操作 |
| --- | --- |
| `cbd.PIPE.S` | 标量计算与标量访存 |
| `cbd.PIPE.V` | Vector 单元执行矢量计算 |
| `cbd.PIPE.M` | 矩阵计算 |
| `cbd.PIPE.MTE1` | 将 L1 中的操作数搬入 L0A 或 L0B |
| `cbd.PIPE.MTE2` | 将 GM 数据搬入 UB 或 L1 |
| `cbd.PIPE.MTE3` | 将 UB 数据搬出到 GM |
| `cbd.PIPE.FIXPIPE` | 从 L0C 搬出矩阵计算结果 |

完整枚举见 [PIPE](../../data-structures/pipeline.md)。

### 核间同步原理

#### 多核求和中的核间同步

以多核求和为例，每个 AIV 先对自己负责的数据求和，再通过原子加法将结果累加到 GM 的同一位置。

![各 AIV 将求和结果累加到 GM，AIC 等待所有 AIV 完成累加后读取总和](../../../figures/inter_core_sync_scenario_example.svg)

原子加法保证每次累加都生效，但一个 AIV 完成累加时，其他 AIV 可能仍在计算。AIC 需要通过 [BlockSync](./block-sync.md#选择同步场景) 等待所有 AIV 完成累加，再从 GM 读取总和。

#### 核间同步控制模式

Mix 算子同时包含矩阵计算和矢量计算。在 Ascend 950PR&950DT系列产品上，Mix 算子的 AIC 与 AIV 配比为 1∶2，即每个 Block 包含一个 AIC 和两个 AIV。下图展示四种硬件同步模式中参与同步的核。Block 和子核的编号见[核间同步能力概述](./inter-core-sync-overview.md#支持的核间同步场景)。

![模式 0、1、2、4 对应的参与核和通知范围](../../../figures/3510_sync_control_mode_diagram.svg)

| 模式 | 同步范围 | `BlockSync` 场景示例 |
| --- | --- | --- |
| 0 | 所有 AIC 或所有 AIV 之间的全核同步 | `all_cube_to_cube`、`all_vec_to_vec` |
| 1 | 同一 Block 内两个 AIV 之间的同步 | `block_vec_to_vec` |
| 2 | 同一 Block 内 AIC 与全部 AIV 之间的同步 | `block_cube_to_vec`、`block_vec_to_cube` |
| 4 | 同一 Block 内 AIC 与单个 AIV 之间的同步 | `block_cube_to_vec1`、`block_vec1_to_cube` |

各模式的同步原理见[关键特性说明](./key-features.md)。

## API 列表

### 核内同步

| 接口 | 用途 |
| --- | --- |
| [vec_sync_notify](./vec-sync-notify.md) 与 [vec_sync_wait](./vec-sync-wait.md) | **多流水同步**。同一 AIV 内，目的流水等待源流水完成前序指令的读写操作 |
| [cube_sync_notify](./cube-sync-notify.md) 与 [cube_sync_wait](./cube-sync-wait.md) | **多流水同步**。同一 AIC 内，目的流水等待源流水完成前序指令的读写操作 |
| [vec_pipe_barrier](./vec-pipe-barrier.md)、[cube_pipe_barrier](./cube-pipe-barrier.md) | **单流水同步、全流水同步**。等待指定流水或本核所有流水的前序指令完成 |
| [data_barrier](./data-barrier.md) | **内存访问屏障**。等待本核标量单元完成此前对指定存储空间的访问 |
| [vmem_bar](../../compute/vector/synchronization/vmem-bar.md) | 在同一 VF 内，对访问重叠 UB 地址且存在数据依赖的矢量读写指令进行同步 |

多流水同步时，源流水完成前序操作后发出通知，目的流水等到通知后再执行后续操作。

SIMT 线程之间的协作见[同步与内存栅栏](../../../simt/synchronization/index.md)。

### 核间同步

| 接口 | 用途 |
| --- | --- |
| [BlockSync](./block-sync.md) | 按 `scenario` 指定的范围进行核间同步。生产者调用 [arrive](./block-sync-arrive.md) 发送通知，消费者调用 [wait](./block-sync-wait.md) 等待通知 |
| [GroupSync](./group-sync.md) | 在 GM 工作空间 `workspace` 中记录各块缓冲区的写入和读取完成次数，支持多轮复用缓冲区 |

## 其他同步接口

已有代码使用 `cube_sync_block_arrive` 等接口时，可查阅[接口迁移](./other/overview.md#接口迁移)。
