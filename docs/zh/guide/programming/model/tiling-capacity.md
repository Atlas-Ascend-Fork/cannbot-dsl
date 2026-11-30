# 核内分块与存储容量

一个Block负责的数据通常需要分多次处理。每次搬入多少数据、保留哪些中间结果，会影响片上缓冲区的大小。本节以矢量加法为例，说明如何根据缓冲区占用选择分块，再介绍矩阵计算中的多级分块。

<span id="确定一次处理的数据"></span>

## 存储分配与块大小

使用Buffer时，开发者指定存储位置、数据类型和布局，CANNBot-DSL框架据此分配存储并处理地址对齐。RingBuffer还通过`depth`指定缓冲区数量。

::: info 说明
框架负责按声明分配存储，块大小和缓冲区数量由开发者确定。选择配置时，应核算同时使用的输入、输出及临时缓冲区。分配不能满足目标存储容量时，框架会在编译阶段报告错误。
:::

例如，将每块128个元素改成256个元素，会增大每个缓冲区的容量；将RingBuffer的`depth`从1改成2，会分配两块同样大小的缓冲区。选择分块时，需要一起考虑这些配置。

<span id="核算缓冲区容量"></span>

## 以矢量加法核算UB占用

矢量加法需要保存两块输入和一块输出。使用`import cannbotdsl as cbd`导入接口后，在核函数中为三者分别声明一个UB缓冲区，元素类型均为`float32`：

```python
layout = cbd.make_layout((128,))
x_ub = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.float32, layout)
y_ub = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.float32, layout)
out_ub = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.float32, layout)
```

省略`stride`时，`make_layout((128,))`生成连续布局。每个`float32`元素占4字节，因此每个缓冲区声明的容量为`128 × 4 = 512`字节。下表按三块缓冲区的声明容量合计：

| 缓冲区 | 用途 | 字节数 |
| --- | --- | --- |
| `x_ub` | 暂存第一个输入的数据块 | 512 |
| `y_ub` | 暂存第二个输入的数据块 | 512 |
| `out_ub` | 暂存计算结果 | 512 |
| 合计 | 三块缓冲区 | 1536 |

每个Block循环处理分配到的数据块，并复用这组三块缓冲区。

### 改用双缓冲

若为两个输入和输出分别使用深度为2的RingBuffer，声明改为：

```python
x_buffers = cbd.RingBuffer(cbd.MemLoc.UB, cbd.dtypes.float32, layout, depth=2)
y_buffers = cbd.RingBuffer(cbd.MemLoc.UB, cbd.dtypes.float32, layout, depth=2)
out_buffers = cbd.RingBuffer(cbd.MemLoc.UB, cbd.dtypes.float32, layout, depth=2)
```

每个RingBuffer包含两块512字节的缓冲区，三组共占`3 × 2 × 512 = 3072`字节。

<figure class="guide-diagram guide-diagram--compact guide-diagram--asc" tabindex="0" aria-label="三块单缓冲合计1536字节，三组深度为2的RingBuffer合计3072字节">

![两个输入和一个输出各使用单缓冲时共1536字节，改用双缓冲后共3072字节。](../../figures/tiling-buffer-footprint.svg)

<figcaption>相同块大小下，缓冲深度影响存储占用</figcaption>
</figure>

::: info 说明
增加缓冲区数量，可以在一块缓冲区仍被使用时，为后续数据保留另一块空间。搬运与计算的安排见[片上存储复用与流水](../advanced/onchip-memory.md#安排缓冲区与预取)。
:::

<span id="结合接口要求选择配置"></span>

## 查询容量并检查配置

使用[get_mem_size](../../../api/compilation/host/platform/get-mem-size.md)查询编译目标的片上存储容量。在Host侧，可以先检查所选分块需要多少空间：

```python
import cannbotdsl as cbd

ub_capacity = cbd.get_mem_size("ub")
block_size = 128
depth = 2
required_bytes = 3 * depth * cbd.dtypes.float32.bytes_for(block_size)

if required_bytes > ub_capacity:
    raise ValueError("所选分块与缓冲深度超出UB容量")
```

`required_bytes`为上例三组双缓冲的合计占用。若算子还声明了其他UB缓冲区，需要将它们一起计算。量化计算中的缩放因子、临时结果等辅助缓冲区，也应计入相应存储的占用。增大块大小或缓冲深度后，应重新检查配置。

::: warning 注意
`get_mem_size("ub")`返回编译目标对应的UB容量。算子中的其他UB占用也需要预留空间；NZ等存储格式还需计入布局补齐带来的容量开销。
:::

<span id="data-and-layout-s10"></span>
<span id="存储容量与复用"></span>

## 按存储层级组织矩阵分块

矩阵乘法会在多个存储层级保留数据。L1可以保存较大的输入块，L0A、L0B保存本次乘加的操作数，L0C保存累加结果。各层缓冲区应分别核算容量。

以下示例沿用[矩阵计算](./matrix/matrix-accumulation.md#多核计算与两级分块)中的两级分块：输入为`float16`，A每次搬入16行64列，B每次搬入48行64列；L0A、L0B每次各取其中32列参与乘加。

```python
a_l1 = cbd.Buffer(cbd.MemLoc.L1, cbd.dtypes.float16, cbd.make_layout((16, 64)))
b_l1 = cbd.Buffer(cbd.MemLoc.L1, cbd.dtypes.float16, cbd.make_layout((48, 64)))
a_l0 = cbd.Buffer(cbd.MemLoc.L0A, cbd.dtypes.float16, cbd.make_layout((16, 32)))
b_l0 = cbd.Buffer(cbd.MemLoc.L0B, cbd.dtypes.float16, cbd.make_layout((48, 32)))
acc = cbd.Buffer(cbd.MemLoc.L0C, cbd.dtypes.float32, cbd.make_layout((16, 48)))
```

<figure class="guide-diagram guide-diagram--compact guide-diagram--asc" tabindex="0" aria-label="L1保留K维64列的输入，每次取32列搬入L0A和L0B，结果在L0C中累加">

![L1中A为16行64列、B为48行64列；L0每次使用32列，L0C保存16行48列的累加结果。](../../figures/tiling-storage-levels.svg)

<figcaption>同一L1数据块分两次参与乘加</figcaption>
</figure>

| 存储位置 | 本例保留的数据 | 缓冲区占用 |
| --- | --- | --- |
| L1 | A的`(16, 64)`块与B的`(48, 64)`块 | 合计8192字节 |
| L0A | A的`(16, 32)`块 | 1024字节 |
| L0B | B的`(48, 32)`块 | 3072字节 |
| L0C | `float32`类型的`(16, 48)`累加结果 | 3072字节 |

L1中的64列分成两段，每段32列依次搬入L0A、L0B。两次乘加使用同一块L0C累加结果。采用多块缓冲区时，还需乘以各层实际使用的缓冲深度。

块大小还需满足计算和搬运接口的布局、对齐要求。确定配置后，下一节[Tiling参数计算与传递](./tiling-parameters.md)介绍如何在Host侧计算参数，并用于缓冲区声明与核函数启动。
