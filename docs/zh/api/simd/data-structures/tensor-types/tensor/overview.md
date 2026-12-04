# 概述

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 定义

`Tensor`表示一段存储中的多维数据，可用于声明Kernel的输入和输出，也可用于描述片上缓冲区中的数据视图。元素类型决定如何解释存储中的数据，逻辑布局决定如何按坐标访问元素，物理布局记录数据在存储中的实际排列。

多个Tensor视图可以共享同一份存储。例如，切片可以选出原Tensor的一部分，`reshape`可以为同一份数据指定新的逻辑形状。通过共享视图写入元素时，原Tensor对应位置的值也会改变。

## 基本用法

### 属性

| 属性 | 类型 | 简要说明 |
| --- | --- | --- |
| `shape` | `Shape` | 逻辑形状，记录各维长度，与`t.layout.shape`等同，可以包含嵌套元组。 |
| `rank` | `int` | 逻辑形状的顶层维数。例如，`((2, 3), 4)`的顶层维数为`2`。 |
| `stride` | `Stride` | 各维坐标增加`1`时的存储偏移，单位为元素，结构与`shape`一致。 |
| `dtype` | `DType` | 单个元素的数据类型，可用于指定同类型缓冲区的元素类型。取值见[数据类型](../../data-types.md)。 |
| `memloc` | `MemLoc` | 数据所在的[存储位置](#存储位置)。 |
| `layout` | `Layout` | 通过`t.layout.shape`查看逻辑形状。视图支持逐维跨度时，可通过`t.layout.stride`查看逻辑跨度。 |
| `physical_layout` | `Layout` | 通过`t.physical_layout.shape`和`t.physical_layout.stride`查看数据在存储中的实际形状和跨度。 |
| `data_format` | `str` | 返回当前Tensor视图的排布格式。该属性可读取时，取值为`"nd"`、`"nz"`或`"zn"`。各格式的定义和示意见编程指南[片上存储与分形布局](../../../../../guide/programming/model/matrix/matrix-memory.md#关键分形格式)。 |

### 存储位置

| 取值 | 含义 |
| --- | --- |
| `cannbotdsl.MemLoc.GM` | 全局内存，用于存放输入、输出等数据。 |
| `cannbotdsl.MemLoc.UB` | 统一缓冲区，用于向量和标量计算的输入、输出及中间数据。 |
| `cannbotdsl.MemLoc.L1` | L1 Buffer，用于缓存矩阵计算等操作的数据。 |
| `cannbotdsl.MemLoc.L0A` | 矩阵计算的左操作数缓冲区。 |
| `cannbotdsl.MemLoc.L0B` | 矩阵计算的右操作数缓冲区。 |
| `cannbotdsl.MemLoc.L0C` | 矩阵计算的累加结果缓冲区。 |
| `cannbotdsl.MemLoc.L0A_MX` | MX矩阵计算中左操作数的缩放因子存储空间。 |
| `cannbotdsl.MemLoc.L0B_MX` | MX矩阵计算中右操作数的缩放因子存储空间。 |
| `cannbotdsl.MemLoc.BIAS` | 矩阵计算的偏置缓冲区。 |
| `cannbotdsl.MemLoc.RegFile` | 寄存器存储空间。 |
| `cannbotdsl.MemLoc.SSBUF` | 核间通信存储空间，用于在AIC与AIV之间传递控制信息、地址或少量标量数据。 |
| `cannbotdsl.MemLoc.FBUF` | 量化参数缓冲区，用于存放缩放系数等量化参数。 |
| `cannbotdsl.MemLoc.FBUF_ACT` | 激活系数缓冲区，用于存放激活计算使用的系数表。 |

各片上空间的完整容量见[片上存储空间容量](../../../data-movement/constraints.md#搬运量与存储边界)。

## 约束说明

### 坐标

单元素下标须为从`0`开始的有效整数，坐标结构须与逻辑形状一致。

### 切片规则

边界须非负，步长须为正，`stop`不包含在切片内。保留整维用`None`，不使用完整的`:`。

静态维度上的常量边界会裁剪到维度长度。运行时边界须满足`0 ≤ start ≤ stop ≤ 维度长度`。

### 元素赋值

赋值须用完整整数坐标。常量须在元素类型的取值范围内，运行时标量须与元素类型一致。普通赋值支持GM和UB，UB须在SIMD VF外写入。SSBUF用于核间标量通信。

### 形状变换后的跨度

`reshape`、`flatten`或`unflatten`改变形状后，只有以下两种ND视图可读取`stride`和`data_format`：

- 行主序连续，除首维外各维长度和全部跨度均为编译期整数常量。
- 源形状、目标形状及源跨度均为编译期正整数，且拆分或合并未跨越存储间隔。判断间隔时忽略长度为`1`的轴。

其余情况可通过`physical_layout`查看存储布局。
