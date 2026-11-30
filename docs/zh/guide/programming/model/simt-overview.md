# SIMT编程概述

SIMT（Single Instruction, Multiple Threads，单指令多线程）以线程为单位描述计算。各线程执行同一份程序，拥有自己的局部值，并根据线程编号和输入数据分别计算访问位置。对于离散数据访问、逐线程分支等场景，可以尝试使用SIMT编程。

在CANNBot-DSL中，使用`@kernel`定义核函数，在`vf(mode="simt")`区域中编写逐线程执行的代码。SIMT区域被编译为Device程序，在Vector Core（Vector核，简称AIV）上执行。

## 从数据并行到线程并行

多个线程组成线程块（Thread Block，简称Block），多个线程块组成网格（Grid）。线程块中的线程可以通过共享内存交换数据，并通过线程块屏障协调访问。不同线程块可以独立执行，执行先后不由块编号决定。

以Gather为例，输出`y[i]`取自输入`x[indices[i]]`。可以让每个线程负责一个输出位置：线程先读取自己的索引，再取得相应输入元素，最后写入输出。

| 程序需要确定的内容 | Gather中的对应关系 |
| --- | --- |
| 线程任务 | 当前线程负责哪个输出位置`i` |
| 数据访问 | 从`indices[i]`取得索引，再读取`x[indices[i]]` |
| 结果保存 | 写入当前线程负责的`y[i]` |

同一线程也可以循环处理多个元素。线程布局与Tensor形状分别确定，例如一维线程布局可以处理二维矩阵，线程在循环中计算对应的行、列坐标。

## 计算与存储

线程通过寄存器保存局部变量和计算结果；输入、输出通常位于全局内存（Global Memory，GM）。需要在同一线程块内交换或复用一批数据时，可以使用位于UB（Unified Buffer，统一缓冲区）的共享内存。

线程块按Warp组织执行。在3510架构中，每个Warp包含32个线程。Warp调度、分支和存储访问共同影响执行效率，相关资源见[抽象硬件架构](./simt-architecture.md)。

## CANNBot-DSL中的两种编程方式

**纯SIMT核函数**通过Host启动配置指定Grid和Block。`vf(mode="simt")`中的代码由这些线程执行，适合直接按线程访问GM。

**混合核函数中的SIMT区域**在区域入口通过`thread=N`指定线程数。外层Kernel可以准备UB数据、执行SIMD计算或组织其他阶段，再将Tensor交给SIMT处理。

<figure class="guide-diagram guide-diagram--asc" tabindex="0" aria-label="纯SIMT与混合编程的组织方式">

![纯SIMT与混合编程的组织方式](./figures/simt-programming-forms.svg)

<figcaption>纯SIMT与混合编程的组织方式</figcaption>
</figure>

| 编程方式 | Host启动形式 | SIMT区域 |
| --- | --- | --- |
| 纯SIMT | `kernel[dim3(grid), dim3(block)](...)` | `vf(mode="simt")` |
| 混合方式 | `kernel[block_count](...)` | `vf(mode="simt", thread=N)` |

::: info 说明
两种方式都使用Tensor描述数据。框架根据Tensor的元素类型、形状、步长及下标生成访问代码。纯SIMT区域使用Host已经启动的线程；进入该区域不会再次创建一套线程。
:::

## 数据访问与计算组织

SIMT算子可以直接访问GM，也可以先将数据搬入UB。两种方式解决不同的数据访问需求：

| 数据路径 | 适用的组织方式 | 典型示例 |
| --- | --- | --- |
| GM → 线程计算 → GM | 线程根据输入索引访问不同位置，直接写入各自输出 | Gather |
| GM → UB → SIMT计算 → GM | 按块准备数据，通过共享缓冲区交接搬运与计算 | Add |

<figure class="guide-diagram guide-diagram--asc" tabindex="0" aria-label="SIMT直接GM访问与UB分块计算">

![SIMT直接GM访问与UB分块计算](./figures/simt-data-paths.svg)

<figcaption>SIMT直接GM访问与UB分块计算</figcaption>
</figure>

::: info 说明
使用Buffer、RingBuffer组织第二种路径时，CANNBot-DSL根据受管理缓冲区的读写生成搬运与计算区域之间的同步。线程之间交换数据、并发更新同一位置以及下标边界，仍需在算子代码中处理。
:::

## 开发步骤

1. **划分线程任务**：确定每个线程负责的元素或数据范围，配置Grid和Block，或指定混合Kernel中SIMT区域的线程数。
2. **组织存储与数据访问**：选择直接访问GM或经UB处理的数据路径，确定Tensor形状、缓冲区大小及有效范围。
3. **编写计算与协作**：完成当前线程的计算；需要跨线程使用数据时，组织Warp操作、线程块屏障或原子更新。
4. **编译与验证**：通过Host入口启动，检查输出及边界，再结合访存和资源使用情况调整线程配置。

完整入门代码见[Gather算子快速入门](../../getting-started/gather-simt.md)。SIMD与SIMT分阶段协作见[SIMD与SIMT混合编程](../advanced/simd-simt-mixing.md)。
