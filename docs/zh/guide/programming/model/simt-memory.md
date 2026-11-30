# 内存层级与数据访问

SIMT的存储组织围绕三个问题展开：输入和输出保存在哪里，线程之间怎样共享数据，当前线程的临时值怎样保存。GM用于输入、输出及工作空间，UB用于同一线程块共享的数据，寄存器与线程栈用于线程局部值。

<span id="缓存与寄存器占用"></span>

## 存储与共享范围

<figure class="guide-diagram guide-diagram--asc" tabindex="0" aria-label="SIMT内存层级与共享范围">

![SIMT内存层级与共享范围](./figures/simt-memory-hierarchy.svg)

<figcaption>SIMT内存层级与共享范围</figcaption>
</figure>

| 存储 | 物理位置 | 共享范围 | 生命周期与使用方式 |
| --- | --- | --- | --- |
| GM数据 | Device Memory | 持有对应地址的设备任务 | 启动前准备，任务使用期间保持有效 |
| 共享内存 | UB | 当前线程块 | 使用Buffer、RingBuffer等管理，供线程交换或复用数据 |
| 寄存器 | Vector核 | 当前线程 | 保存局部变量和中间结果，由编译器分配 |
| 线程私有栈 | GM | 当前线程 | 保存线程私有临时数据，由编译器安排 |

同一线程块中的线程可以访问同一个UB Tensor。不同线程块各自使用的块内共享缓冲区不能直接互相访问。

<span id="按元素访问gm"></span>

## 按线程访问GM

直接访问GM时，线程通过Tensor下标读取输入、写入输出。以一维Gather为例，`x`是被索引的输入，`indices`保存索引，`y`保存结果：

| Tensor | 形状与类型 | 示例内容 |
| --- | --- | --- |
| `x` | `(5,)`，`float32` | `[10, 20, 30, 40, 50]` |
| `indices` | `(4,)`，`int32` | `[4, 1, 1, 0]` |
| `y` | `(4,)`，`float32` | 计算后为`[50, 20, 20, 10]` |

```python
import cannbotdsl as cbd

@cbd.kernel
def gather_elements(x: cbd.Tensor, indices: cbd.Tensor, y: cbd.Tensor):
    with cbd.vf(mode="simt"):
        start = cbd.simt.block_idx()[0] * cbd.simt.thread_dim()[0] + cbd.simt.thread_idx()[0]
        step = cbd.simt.grid_dim()[0] * cbd.simt.thread_dim()[0]
        for i in range(start, y.shape[0], step):
            source_index = indices[i]
            y[i] = x[source_index]

@cbd.host
def run_gather(x: cbd.Tensor, indices: cbd.Tensor, y: cbd.Tensor):
    gather_elements[cbd.dim3(1), cbd.dim3(32)](x, indices, y)
```

本例只有4个有效输出，线程0～3各写入一个结果，其余线程不进入循环。线程1和线程2读取相同的`x[1]`，但写入不同输出位置，因此不需要为这两次读取增加同步。

<figure class="guide-diagram guide-diagram--asc" tabindex="0" aria-label="Gather按输出位置分配线程，按索引读取输入">

![Gather按输出位置分配线程，按索引读取输入](./figures/simt-gather-access.svg)

<figcaption>Gather按输出位置分配线程，按索引读取输入</figcaption>
</figure>

::: info 说明
框架根据Tensor的元素类型、布局和下标生成地址。示例中的索引均合法；当算子支持负索引或需要规定越界行为时，应在算子代码中转换或检查索引。
:::

相邻线程连续访问相邻元素，有利于利用访存带宽。Gather的输入位置由索引决定，可能分散，但输出仍可按连续位置分配给线程。

<span id="访问片上共享数据"></span>

## 通过UB复用数据

UB共享内存适合保存按块准备的数据。外层Kernel使用`mem_copy`搬入，SIMT线程对UB Tensor进行计算，再由`mem_copy`搬出。

下面计算64个非负`float32`元素的平方根，`src`、`dst`均为形状`(64,)`的GM Tensor：

```python
@cbd.kernel
def sqrt_tile(src: cbd.Tensor, dst: cbd.Tensor):
    data = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.float32, cbd.make_layout((64,)))
    cbd.mem_copy(data, src)
    with cbd.vf(mode="simt", thread=64):
        i = cbd.simt.thread_idx()[0]
        data[i] = cbd.simt.sqrt(data[i])
    cbd.mem_copy(dst, data)

@cbd.host
def run_sqrt(src: cbd.Tensor, dst: cbd.Tensor):
    sqrt_tile[1](src, dst)
```

<figure class="guide-diagram guide-diagram--compact guide-diagram--asc" tabindex="0" aria-label="GM搬入、SIMT计算与GM搬出共享同一个UB Tensor">

![GM搬入、SIMT计算与GM搬出共享同一个UB Tensor](./figures/simt-buffer-handoff.svg)

<figcaption>GM搬入、SIMT计算与GM搬出共享同一个UB Tensor</figcaption>
</figure>

::: info 说明
CANNBot-DSL根据`data`的实际读写，在搬入、SIMT计算与搬出之间生成同步。本例各线程只更新自己的元素，线程之间没有数据交换；若读取其他线程写入的UB元素，还需使用线程块同步。
:::

### 使用RingBuffer处理多个数据块

连续处理多个数据块时，RingBuffer提供可轮转的UB缓冲区。以下为Add算子中一次计算的核心过程，`inputs0`、`inputs1`为两路输入RingBuffer，`outputs`为输出RingBuffer。三路均按128个`float32`元素声明，`count`为本次有效元素数，范围为1～128：

```python
input0 = inputs0.next_read()
input1 = inputs1.next_read()
result = outputs.next_write()
with cbd.vf(mode="simt", thread=32):
    tid = cbd.simt.thread_idx()[0]
    for i in range(tid, count, 32):
        result[i] = input0[i] + input1[i]
```

进入这段代码前，已将两路输入的前`count`个元素搬入相应缓冲区。32个线程循环覆盖本次数据，计算后将`outputs.next_read()`的前`count`个元素搬回GM。输入、计算和搬出的有效长度保持一致。

::: info 说明
RingBuffer负责提供轮转的存储，框架根据实际Tensor读写处理复用依赖。数据块大小、缓冲深度和预取顺序由算子确定；增加深度会增加UB占用，不等同于必然获得更高性能。
:::

## UB空间与容量规划

SIMT使用的UB不只有用户缓冲区。共享缓冲区、运行时动态共享空间、底层内部预留及Data Cache共同使用UB资源：

<figure class="guide-diagram guide-diagram--asc" tabindex="0" aria-label="UB中的用户缓冲区、动态空间、内部预留与Data Cache">

![UB中的用户缓冲区、动态空间、内部预留与Data Cache](./figures/simt-ub-resources.svg)

<figcaption>UB中的用户缓冲区、动态空间、内部预留与Data Cache</figcaption>
</figure>

| 空间用途 | 开发者关注的内容 |
| --- | --- |
| Buffer、RingBuffer等用户缓冲区 | 所有输入、输出、中间数据及缓冲深度的存储占用 |
| 动态共享空间 | 纯SIMT启动第三项`dyn_ub_buf`指定的字节数 |
| 内部预留 | 编译和运行环境用于参数传递等用途的空间 |
| Data Cache | SIMT普通GM访问所需的缓存空间 |

例如，Add使用两路输入、一路输出，每块128个`float32`元素，每路`depth=2`，用户缓冲区共占`3 × 2 × 128 × 4 = 3072`字节。这只是用户数据占用，还需要为SIMT其他用途保留空间。

::: warning 注意
`get_mem_size("ub")`返回编译目标的静态UB容量，不等于当前SIMT程序可全部用于用户缓冲区的容量。框架规划缓冲区地址，算子仍需结合缓存、内部预留及其他缓冲区选择块大小；不要将UB总容量全部分配给用户数据。
:::

## 寄存器与栈空间

### 线程局部值

SIMT区域中读取的数值和局部变量分别属于当前线程。以下`value`和`result`是当前线程的局部值，`src`、`dst`是各线程访问的数据Tensor：

```python
value = src[i]
result = value * value + 1.0
dst[i] = result
```

编译器安排这些值的寄存器存储。中间结果在寄存器中继续参与计算，不需要每一步都写回UB或GM。

### 栈空间与资源压力

线程私有临时对象、函数调用状态，以及无法保留在寄存器中的局部值，会使用GM上的栈空间。分支控制还需要保存相应执行状态。栈访问增加GM流量，复杂控制流和较多同时存活的临时值会增加资源压力。

函数间参数传递也使用寄存器，超出可用传参寄存器的部分可能使用内部中转空间。开发者通常无需手工分配这些空间，但应控制单线程的临时数据规模，避免为只使用一次的数据保留大量中间值。

::: info 说明
Python变量名不直接对应固定数量的硬件寄存器。寄存器分配与栈使用由编译器根据实际程序决定；调整线程数、局部值及循环组织后，应结合编译结果和性能分析判断效果。
:::

## 缓存与数据交接

普通GM读写与显式L2访问具有不同的缓存行为。`simt.l2cache_load`、`simt.l2cache_store`用于相应的L2访问；线程之间通过GM发布数据时，还需要配合内存顺序和完成通知。

缓存访问不能代替线程同步；线程块屏障也不能作为跨核缓存维护使用。数据交换的范围及顺序见[线程协作与同步](./simt-cooperation.md#内存访问顺序)，接口要求见[SIMT内存访问](../../../api/simt/memory/index.md)。

<span id="数值类型与常用接口"></span>
<span id="compute-s23"></span>
<span id="compute-s24"></span>

## 数值类型与常用操作

| 计算目的 | 代表操作 |
| --- | --- |
| 当前线程的数值计算 | 算术表达式，`sqrt`、`exp`、`log`、`fma`等 |
| 数值类型转换 | `simt.cast`；按相同位宽解释比特时使用`simt.bitcast` |
| 同一线程内的短向量计算 | `make_short_vector`及相应向量运算 |
| Warp内交换或归约 | `shfl*`、`reduce_add`、`reduce_max`等 |
| 并发更新共享位置 | `atomic_add`等原子操作 |

短向量是同一线程持有的多个值，例如`float32x2`包含两个`float32`值，不代表两个线程。数据类型及各操作要求见[SIMT数据类型](../../../api/simt/data-types.md)及对应API。
