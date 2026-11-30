# Cube矩阵计算编程

<span id="矩阵计算"></span>
<span id="cube-and-mix-s0"></span>
<span id="hardware-model-s11"></span>
<span id="四步流程"></span>
<span id="矩阵乘法与数据准备"></span>
<span id="数据准备与执行流程"></span>

Cube计算单元位于Cube Core（Cube核，简称AIC）中，执行矩阵乘加。L0A Buffer保存左矩阵，L0B Buffer保存右矩阵，L0C Buffer保存初始累加值和计算结果。本组章节以NPU架构版本3510为例，介绍矩阵算子的编写方法。

## 开发方式与框架能力

使用CANNBot-DSL编写矩阵算子时，代码主要围绕Tensor、缓冲区和矩阵数据块组织。分形知识用于理解数据如何存放、补齐占用多少空间，以及哪些布局适合当前计算。

| 开发者确定的内容 | 框架完成的工作 |
| --- | --- |
| 数据块形状、类型、存储位置与缓冲区深度 | 按默认布局推导物理存储，并安排对齐的缓冲区地址 |
| 源、目的Tensor及所需的数据处理 | 根据两端的形状、类型和布局选择支持的搬运与格式转换 |
| 计算顺序和缓冲区复用顺序 | 根据Buffer、RingBuffer的实际读写关系生成同步 |

::: info 说明
常规矩阵计算可以从[完整示例](./matrix-multiply.md#cube矩阵计算示例)入手，使用默认缓冲区布局，由框架处理分形存储和搬运配置。建议先了解分形与补齐的基本含义；调整数据块、改变布局或精细规划存储时，再结合相应分形排布确定访问范围和存储占用。
:::

## Cube矩阵计算核心步骤

矩阵计算通常经过数据搬入、数据加载、矩阵计算和数据搬出四个阶段：

<figure class="guide-diagram guide-diagram--compact guide-diagram--asc" tabindex="0" aria-label="矩阵计算经过数据搬入、数据加载、乘加计算和结果搬出四个阶段">

![GM输入经L1、L0A和L0B参与矩阵乘加，结果从L0C搬回GM。](../../../figures/matrix-compute-stages.svg)

<figcaption>Cube矩阵计算的基本步骤</figcaption>
</figure>

1. 数据搬入：将GM中的输入矩阵搬入L1 Buffer。
2. 数据加载：将当前计算需要的数据从L1 Buffer加载至L0A Buffer、L0B Buffer。
3. 矩阵计算：执行矩阵乘加，将结果保存在L0C Buffer。
4. 数据搬出：将L0C Buffer中的结果搬出到GM，或交给后续计算阶段。

<figure class="guide-diagram guide-diagram--asc" tabindex="0" aria-label="两个输入经MTE2搬入L1，再由MTE1加载至L0A和L0B；Cube将结果保存在L0C，Fixpipe搬出结果">

![L1暂存两个输入矩阵，L0A和L0B提供操作数，L0C保存累加结果，Fixpipe将结果搬回GM。](../../../figures/matrix-cube-data-path.svg)

<figcaption>矩阵计算使用的存储空间与数据通路</figcaption>
</figure>

MTE2负责GM→L1搬运，MTE1负责L1→L0A、L0B加载，Cube执行矩阵乘加，Fixpipe负责L0C结果搬出。在CANNBot-DSL中，使用`mem_copy`描述数据搬运，使用`matmul`描述矩阵乘加。

::: info 说明
图中蓝色表示存储空间，绿色表示计算单元，黄色表示搬运单元。箭头表示数据流向；不同数据块可以使用不同缓冲区，按程序安排重叠搬运与计算。
:::
