# 抽象硬件架构

SIMT程序在Vector Core（Vector核，简称AIV）上执行。每个AIV具有SIMT计算资源、寄存器和UB；核外的GM保存各核使用的输入、输出和工作空间。本节以NPU架构版本3510说明这些资源与程序执行的关系。

## 计算与存储资源

<figure class="guide-diagram guide-diagram--asc" tabindex="0" aria-label="SIMT计算资源与普通GM读取的数据路径">

![SIMT计算资源与普通GM读取的数据路径](./figures/simt-abstract-hardware-architecture.svg)

<figcaption>SIMT计算资源与普通GM读取的数据路径</figcaption>
</figure>

| 资源 | 作用 | 与程序的关系 |
| --- | --- | --- |
| Warp调度器 | 向计算单元发射就绪Warp的指令 | 在线程因访存等操作等待时，调度其他就绪Warp |
| SIMT计算单元 | 执行线程的算术、访存和控制流指令 | 各线程分别计算自己的数值和访问位置 |
| 寄存器 | 保存线程局部值、地址及中间结果 | 由编译器分配，各线程分别使用 |
| UB共享内存 | 保存同一线程块共享的数据 | 用于数据复用及线程间交换 |
| Data Cache | 缓存SIMT访问的GM数据 | 使用部分UB空间 |
| L2 Cache | 缓存GM数据，由多个核共享 | 位于GM与核内Data Cache之间 |
| GM | 保存输入、输出、工作空间和线程栈 | 由持有对应地址的设备任务访问 |

::: info 说明
图中蓝色表示存储，绿色表示计算资源，橙色表示寄存器。UB共享缓冲区和Data Cache是不同用途的空间，均占用UB资源；图中面积不表示容量比例。
:::

## 数据访问路径

普通GM读取经L2 Cache、核内Data Cache，将数据送入线程寄存器。线程对寄存器中的数值进行计算，再写入相应输出。读取UB共享数据时，线程直接访问所在核的UB缓冲区。

| 访问 | 主要数据路径 | DSL中的表达 |
| --- | --- | --- |
| 普通GM读取 | GM → L2 Cache → Data Cache → 线程寄存器 | 对GM Tensor取下标 |
| 共享数据读取 | UB共享内存 → 线程寄存器 | 对UB Tensor取下标 |
| 成块准备输入 | GM → UB，再由线程读取 | 在SIMT区域前使用`mem_copy` |

::: info 说明
缓存由底层硬件和编译运行环境管理；Tensor下标表达需要访问的数据。显式选择L2访问的接口另见[缓存访问](./simt-memory.md#缓存与数据交接)，不应将普通GM读取的数据路径理解为所有接口都经过Data Cache。
:::

## Warp调度与执行

线程块中的线程按线性编号划分为Warp，每个Warp包含32个线程。Warp是SIMT指令调度与执行的基本单位；增加线程数会增加Warp数量，不表示所有线程同时在硬件上执行。

一个Warp等待GM数据时，调度器可以发射其他就绪Warp的指令，让计算与访存等待相互穿插。这种执行方式有助于隐藏访存延迟。

<figure class="guide-diagram guide-diagram--asc" tabindex="0" aria-label="Warp等待访存时，调度其他就绪Warp执行">

![Warp等待访存时，调度其他就绪Warp执行](./figures/simt-warp-scheduling.svg)

<figcaption>Warp等待访存时，调度其他就绪Warp执行</figcaption>
</figure>

图中仅示意指令发射顺序。程序无需手工创建或轮换Warp，线程数及每个线程使用的资源会影响可供调度的工作量。

## Warp执行与线程分支

Warp内的线程保留各自的局部值，可以根据数据进入不同分支。硬件分别执行各条分支路径，并仅让属于当前路径的线程参与，之后继续共同的后续代码。这称为分支发散（Warp Divergence）。

例如，一个Warp执行`if lane < 16:`时，Lane 0～15进入真分支，Lane 16～31进入假分支：

<figure class="guide-diagram guide-diagram--compact guide-diagram--asc" tabindex="0" aria-label="Warp分支与活跃线程">

![Warp分支与活跃线程](./figures/simt-warp-branches.svg)

<figcaption>Warp分支与活跃线程</figcaption>
</figure>

同一Warp中的分支路径越分散，单条路径上的活跃线程通常越少。设计线程任务时，可以让相邻线程处理相近的数据，减少同一Warp内差异较大的分支。

::: warning 注意
Warp内线程不应依靠隐含执行顺序交换数据。读取其他线程的结果时，使用Warp交换接口，或通过共享内存及适当的同步完成交接。
:::

## 线程数与资源占用

寄存器资源有限，线程数量、局部变量和中间结果共同影响资源使用。编译器无法将所有局部值保存在寄存器中时，会将其中一部分放入GM上的线程栈，称为寄存器溢出（Register Spilling），增加额外访存。

| 调整 | 需要同时考虑的因素 |
| --- | --- |
| 增加线程数 | 是否带来更多就绪Warp，以及每线程计算量和资源压力 |
| 增加每线程处理的元素 | 是否减少重复索引计算，以及局部值能否及时释放 |
| 增加UB缓冲区 | 是否提高数据复用，以及是否挤占Data Cache所需空间 |

线程数可以从32的整数倍开始选择，再通过性能分析比较。当前DSL纯SIMT启动配置支持每块1～1024个线程，具体配置方式见[线程架构与核函数](./simt-programming.md)。

::: info 说明
局部值的寄存器和栈存储由编译器安排。框架负责受管理UB缓冲区的地址规划；线程配置、缓冲区容量及算法的数据复用方式由算子确定。更多存储说明见[内存层级与数据访问](./simt-memory.md)。
:::
