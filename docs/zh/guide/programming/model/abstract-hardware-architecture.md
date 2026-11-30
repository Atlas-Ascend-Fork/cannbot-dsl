# 抽象硬件架构

AI Core是昇腾处理器执行计算的核心。一个处理器包含多个AI Core，可并行处理不同的数据块。本节从SIMD编程角度，以NPU架构版本3510（Ascend 950PR&950DT系列产品）为例，介绍计算、存储和搬运单元的组成及协作方式。

Host与Device的分工及核函数启动方式见[异构系统](./hardware-model.md)。

## 概览

AI Core的抽象硬件架构包含计算单元、存储单元和搬运单元三类组件。下图展示这些组件的位置、连接关系以及指令流和数据流。

<figure class="guide-diagram guide-diagram--asc" tabindex="0" aria-label="NPU架构版本3510的AI Core硬件架构，包含AIC、AIV、计算单元、存储单元、搬运单元及其连接。">

![NPU架构版本3510的AI Core硬件架构，包含AIC、AIV、计算单元、存储单元、搬运单元及其连接。](./figures/ascend-3510-hardware-architecture.svg)

<figcaption>AI Core硬件架构（NPU架构版本3510）</figcaption>
</figure>

::: info 说明
图中绿色组件为计算单元，蓝色组件为存储单元，黄色组件为搬运单元。灰色实线表示数据流向，橙色虚线表示指令流向。
:::

Host提交核函数的执行任务后，AI Core根据指令序列执行操作。计算单元完成标量、矢量或矩阵运算，存储单元保存操作数和中间结果，搬运单元负责在存储层级之间传输数据。不同执行单元通过指令队列接收任务，可以并行处理不同的数据块。

## 计算单元

AI Core中的计算单元主要包括Scalar、Vector和Cube。

| 计算单元 | 作用 | CANNBot-DSL中的用法 |
| --- | --- | --- |
| Scalar（标量单元） | 执行地址计算、循环控制等标量运算，向计算和搬运单元发射指令 | 计算数据块地址，控制分支和循环 |
| Vector（矢量单元） | 执行矢量运算 | 在`vf(mode="simd")`区域内调用`vadd`等寄存器矢量接口 |
| Cube（矩阵单元） | 执行矩阵乘加 | 调用`matmul`完成矩阵乘法及累加 |

3510架构采用Cube与Vector分离的结构。Cube Core（矩阵计算核，简称Cube核）对应AIC；Vector Core（矢量计算核，简称Vector核）对应AIV。每个核均包含独立的Scalar单元，分别调度核内的计算和搬运。

SIMD矢量计算使用寄存器保存操作数和中间结果，矩阵计算使用矩阵操作数和累加结果。

## 存储单元和搬运单元

### 存储单元

从核函数使用数据的角度，存储可分为全局内存（Global Memory，GM）和片上存储（Local Memory）。

- **GM**位于AI Core之外，保存算子的输入、输出和工作空间，是数据搬入片内和结果搬出的主要来源及目的位置。
- **Local Memory**用于暂存数据分块和中间结果。矢量计算和矩阵计算使用不同的片上存储资源。

下表列出编写矢量、矩阵算子时使用的主要存储单元。

| 存储单元 | 作用 |
| --- | --- |
| UB（Unified Buffer，统一缓冲区） | AIV内用于暂存矢量计算输入和输出的存储空间 |
| 矢量寄存器 | 保存SIMD矢量指令的操作数及中间计算结果 |
| L1 Buffer | 暂存矩阵计算所需的数据，可用于数据复用 |
| L0A Buffer、L0B Buffer | 分别保存Cube计算的两个输入矩阵 |
| L0C Buffer | 保存Cube计算结果；执行矩阵累加时，也保存已有的累加值 |
| BT Buffer、FP Buffer | 分别保存矩阵偏置及Fixpipe处理所需的参数 |
| SSBuffer | 用于AIC与AIV之间的少量标量数据交换 |

例如，SIMD矢量加法先将GM中的输入搬到UB，通过`vload`加载到矢量寄存器，再调用`vadd`计算。结果通过`vstore`写入UB，随后搬回GM。UB为矢量计算提供数据暂存空间，寄存器则直接保存矢量指令的操作数和结果。

通过`Buffer(MemLoc.UB, ...)`可在UB中分配缓冲区。Tensor的布局和缓冲区声明方式见[Tensor与缓冲区](./data-organization/tensor-and-buffers.md)。

<span id="矢量访存的数据粒度"></span>

矢量寄存器按元素类型保存一组数据。寄存器宽度、DataBlock及加载起点的对齐要求在[矢量计算的数据访问](./vector/vector-memory.md#ub与寄存器之间的数据访问)中结合示例介绍。

### 搬运单元

DMA（Direct Memory Access，直接内存访问）搬运单元负责GM与片上存储之间，以及不同片上存储之间的数据传输。MTE（Memory Transfer Engine，数据传递引擎）用于执行相应路径的搬运。3510架构中的主要搬运单元及其典型用途如下。

| 搬运单元 | 典型用途 |
| --- | --- |
| MTE1 | 将L1中的矩阵数据搬入L0A、L0B等存储 |
| MTE2 | 将GM中的数据搬入L1或UB |
| MTE3 | 将UB中的结果搬回GM |
| FIXPIPE | 处理并搬出L0C中的矩阵计算结果 |

在CANNBot-DSL中，使用`mem_copy`指定源和目的Tensor。框架根据存储位置、布局及搬运参数生成相应指令。UB与矢量寄存器之间的数据加载、写回分别使用`vload`和`vstore`。

## 执行流程与同步机制

理解不同单元的协作，需要区分指令流、数据流和同步依赖。

- **指令流**：Scalar将指令发送到计算和搬运单元的队列，各单元执行对应任务。
- **数据流**：搬运单元传输数据，计算单元读取操作数并写入结果。
- **同步依赖**：计算读取UB输入前，等待搬入完成；结果搬出前，等待计算写入完成。

同一数据块的搬运与计算需要满足依赖关系，不同数据块之间则可以重叠执行。同步约束任务的执行顺序，数据传输由搬运指令完成。

CANNBot-DSL根据Tensor的访问关系，为受自动同步管理的缓冲区建立搬运与计算之间的依赖。使用`Buffer`和`RingBuffer`组织计算时的处理方式见[缓冲区自动同步](./memory-model.md)。

选择每个核处理的数据范围和分块大小时，需要结合上述存储资源与计算路径。

## SIMD数据路径

下图概括矩阵、矢量计算的数据路径。箭头表示数据流向；搬运支持的布局、数据类型和参数见[mem_copy](../../../api/data-movement/mem-copy.md)。

<figure class="guide-diagram guide-diagram--asc" tabindex="0" aria-label="矩阵输入分别经L1、L0A和L0B进入Cube，L0C保存累加结果并搬出。">

![矩阵输入分别经L1、L0A和L0B进入Cube，L0C保存累加结果并搬出。](../../figures/simd-matrix-data-path.svg)

<figcaption>矩阵数据路径</figcaption>
</figure>

<figure class="guide-diagram guide-diagram--asc" tabindex="0" aria-label="矢量数据经GM、UB和Register File完成加载、计算和写回。">

![矢量数据经GM、UB和Register File完成加载、计算和写回。](../../figures/regbase-programming-model.svg)

<figcaption>寄存器矢量数据路径</figcaption>
</figure>

两条计算路径还可通过L1到UB、UB到L1及L0C到UB等搬运传递数据。

矩阵路径还可以向UB交接结果，供Vector侧继续处理，见[Cube与Vector混合计算](./cube-and-mix.md)。
