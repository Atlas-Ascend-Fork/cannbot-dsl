<span id="编程模型概述"></span>

# 程序组织与执行

本节以AI Core算子为例，介绍Host函数与核函数的组织方式，以及程序从编译到设备执行的过程。

## 显式描述数据与计算

<span id="overview-s1"></span>

CANNBot-DSL是一个**显式**的DSL：开发者决定数据如何分块、使用哪些存储资源，以及如何组织搬运和计算。对于SIMD程序，还需安排数据进入矢量或矩阵计算所需的存储；SIMT程序则可以按线程描述元素访问和计算。

这种写法使数据复用、搬运和计算安排直接体现在程序中。调优时可以结合生成代码和性能数据，分析块大小、存储占用与执行顺序。

::: info 说明
使用Buffer或RingBuffer管理片上缓冲区时，DSL框架会根据缓冲区的读写关系，自动处理[搬运与计算之间的同步](./memory-model.md#搬运与计算的依赖)。
:::

## 程序组成

<span id="introduction-s0"></span>
<span id="introduction-s1"></span>
<span id="introduction-s4"></span>

算子程序需要完成输入检查、Tiling参数计算、任务启动和设备计算。可以按以下职责组织代码：

| 代码 | 主要作用 |
| --- | --- |
| 算子入口 | 检查输入规格，准备输出与工作空间，计算或取得Tiling参数 |
| Tiling参数计算 | 根据输入形状、计算任务和可用存储，确定块大小、缓冲深度及启动规模 |
| Host侧`@host`函数 | 组织核函数调用和启动配置 |
| Device侧`@kernel`核函数 | 按Tiling配置划分任务，组织数据搬运、计算和结果写回 |

Tiling参数可以由普通Python函数计算，再保存在算子对象中，供Host函数和核函数使用。公共的设备处理步骤可以拆成辅助函数，便于在不同数据块上复用。

<figure class="guide-diagram guide-diagram--asc" tabindex="0" aria-label="算子入口准备输入输出和Tiling参数，Host函数启动核函数，核函数按配置处理数据块">

![算子入口根据输入规格生成Tiling配置，由Host函数设置启动规模，核函数完成各数据块的搬入、计算与搬出。](../../figures/operator-program-organization.svg)

<figcaption>算子程序的组织方式</figcaption>
</figure>

## 装饰器与函数

使用装饰器声明函数在DSL程序中的作用：

| 装饰器 | 声明的函数 | 主要作用 | 执行位置 |
| --- | --- | --- | --- |
| `@host` | Host函数 | 组织核函数启动和启动配置 | Host |
| `@kernel` | AI Core核函数 | 描述设备上的数据访问与计算 | Device |
| `@jit` | DSL辅助函数 | 封装可被其他DSL函数复用的处理逻辑 | 从Host函数调用时在Host执行，从核函数调用时在Device执行 |

下面用单元素加法展示三类函数的调用关系。`src`、`dst`分别为至少包含一个`int64`元素的输入、输出Tensor：

```python
import cannbotdsl as cbd


@cbd.jit
def add_one(value):
    return value + 1


@cbd.kernel
def add_one_kernel(src: cbd.Tensor, dst: cbd.Tensor):
    dst[0] = add_one(src[0])


@cbd.host
def run(src: cbd.Tensor, dst: cbd.Tensor):
    add_one_kernel[1](src, dst)
```

`run`通过`add_one_kernel[1](src, dst)`启动一个逻辑Block。核函数读取`src[0]`，调用`add_one`计算后写入`dst[0]`。本例的`add_one`由核函数调用，因此在Device执行。

::: info 说明
装饰器前的`cbd`是`cannbotdsl`的导入别名。方括号中的`1`为启动的逻辑Block数，圆括号中的`src`、`dst`为传给核函数的实参。
:::

在快速入门的矢量加法中，Host函数同样负责启动核函数；核函数完成两个输入的搬入、加法计算和结果搬出：

<figure class="guide-diagram guide-diagram--compact guide-diagram--asc" tabindex="0" aria-label="Host函数启动设备上的矢量加法任务，核函数完成输入搬运、计算和结果写回。">

![Host函数启动设备上的矢量加法任务，核函数完成输入搬运、计算和结果写回。](./figures/add-execution.svg)

<figcaption>单核矢量加法的执行过程</figcaption>
</figure>

完整的缓冲区分配、矢量计算与调用代码见[SIMD矢量加法快速入门](../../getting-started/add-simd.md)。

## 编译与执行

<span id="introduction-s2"></span>

编译器根据DSL源码和参数规格生成可执行程序。调用程序时，Host提交计算任务，设备使用本次传入的数据执行核函数。

<figure class="guide-diagram guide-diagram--asc" tabindex="0" aria-label="DSL源码与参数规格生成程序，再由Host提交到设备执行。">

![DSL源码与参数规格生成程序，再由Host提交到设备执行。](../../figures/compile-and-run.svg)

<figcaption>从DSL程序到设备执行</figcaption>
</figure>

## 并行计算方式

<span id="compute-s0"></span>
<span id="compute-s6"></span>

多个Block执行同一份核函数，并根据各自的编号处理不同的数据。

核内的Scalar单元执行地址计算、循环控制等标量逻辑，配合矢量和矩阵计算。

SIMD中的矢量和矩阵计算分别使用Vector与Cube资源。同一核函数可以进行[Cube与Vector混合计算](./cube-and-mix.md)，也可以[组合SIMD与SIMT区域](../advanced/simd-simt-mixing.md#在同一核函数中组合计算区域)。

## AI CPU与AI Core协作

<span id="aicpu-s1"></span>

有些算子需要先根据设备输入的数据确定后续任务的计算范围。AI CPU位于Device上，其核函数可读取GM（Global Memory）中的数据，执行这类标量计算和控制任务，再将生成的任务参数交给AI Core使用。

例如，处理变长序列时，可以由AI CPU读取各条序列的实际长度，生成各核的任务范围，再由AI Core按这些范围执行计算。

<figure class="guide-diagram guide-diagram--asc" tabindex="0" aria-label="Host、AI Core和AI CPU的运行位置与数据交互">

![Host代码启动Device上的AI Core与AI CPU核函数，核函数通过设备内存传递数据。](./figures/heterogeneous-system.svg)

<figcaption>Host、AI Core和AI CPU的运行位置与数据交互</figcaption>
</figure>

## 继续阅读

<span id="compute-s7"></span>
<span id="introduction-s5"></span>

- [Tensor与缓冲区](data-organization/tensor-and-buffers.md)：了解数据如何通过Tensor描述，以及如何分配片上缓冲区。
- [缓冲区自动同步](./memory-model.md)：了解搬运、计算和缓冲区复用的依赖。
- [SIMD抽象硬件架构](./abstract-hardware-architecture.md)或[SIMT抽象硬件架构](./simt-architecture.md)：按计算方式继续学习。
