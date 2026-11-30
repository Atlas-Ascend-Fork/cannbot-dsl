# 动态形状与片上缓冲区

输入大小或本次处理范围在运行时变化时，Kernel仍需在编译时确定片上分配的容量。前面的分块搬运使用固定容量和有效切片；本节进一步说明逻辑形状本身包含运行时长度的情况。

输入动态长度可以来自参数规格，也可以来自核函数中的运行时计算。这里关注缓冲区如何容纳这些数据；Host参数声明的方法在[参数规格与形状](./jit-arguments.md)中说明。

## 固定块大小与实际数据范围

输入大小变化时，仍可以使用固定大小的数据块。Kernel通过切片取得当前块的实际形状，使用缓冲区中的对应区域。这种写法已经用于[二维分块搬运](../model/data-organization/multidimensional-layout.md)：缓冲区可容纳64行128列，最后一块使用其中的58行44列。

如果一次处理的行数也要在运行时确定，可以让Tensor的逻辑形状使用运行时值，同时按预先确定的上限准备存储。

<span id="data-and-layout-s8"></span>
<span id="动态行数与缓冲区容量"></span>

## 为动态形状预留容量

以下核函数片段每行处理128个`float32`元素，最多处理64行。`rows`为本次传入的行数，满足`1 ≤ rows ≤ 64`：

```python
import cannbotdsl as cbd

tile = cbd.Buffer(
    cbd.MemLoc.UB,
    cbd.dtypes.float32,
    cbd.make_layout((rows, 128)),
    physical_layout=cbd.make_layout((64, 128)),
)
```

| 配置 | 作用 |
| --- | --- |
| 逻辑布局 | 描述本次使用的行数与列数 |
| 物理布局 | 按64行128列预留存储，容量为32KiB |

物理布局在编译时确定预留容量，`rows`在执行时确定实际使用范围。当`rows=58`时，`tile.shape`为`(58, 128)`，实际分配仍为32KiB。

<figure class="guide-diagram guide-diagram--asc" tabindex="0" aria-label="本次使用58行，缓冲区仍按64行128列预留存储">

![蓝色为本次使用的58行，整个缓冲区按64行128列预留32KiB存储。](../../figures/dynamic-buffer-capacity.svg)

<figcaption>运行时使用范围与预留容量</figcaption>
</figure>

::: info 容量与有效范围
运行时使用的范围必须位于已分配存储内。框架按声明的物理布局准备存储，实际行数不会使已分配容量自动增大，也不会自动生成通用的越界检查。
:::

RingBuffer也可以采用相同方法声明逻辑布局和物理布局，容量需同时计入缓冲区深度。具体参数见[Buffer](../../../api/data-structures/storage/buffer/overview.md)和[RingBuffer](../../../api/data-structures/storage/ring-buffer/RingBuffer.md)。

<span id="data-and-layout-s12"></span>

## 使用动态大小的数据块

行块大小由运行时参数`rows`指定时，使用[make_tiler](../../../api/data-structures/tiler/make_tiler.md)描述分块大小及其对齐要求。下面的`gm_x`为形状`(250, 300)`的GM Tensor，元素类型为`float32`；`rows`沿用前面的取值范围：

```python
tiler = cbd.make_tiler((rows, 128), alignment=(1, 16))
src = cbd.tile_slice(gm_x, tiler, (0, 0))
cbd.mem_copy(tile, src)
```

本例取得第一个数据块，形状为`(rows, 128)`，与`tile`相同。`alignment=(1, 16)`分别声明行、列块长为1和16的整数倍；列块长128满足这一要求。

固定块大小也可以用`make_tiler`声明，例如`make_tiler((64, 128), alignment=(16, 16))`。对齐参数约束块大小，矩阵边缘的数据块仍按剩余行列数确定有效范围。搬运路径对地址和 Tensor `stride` 的要求见[mem_copy](../../../api/data-movement/mem-copy.md)。

动态参数改变的是程序本次处理的数据范围；涉及静态块大小或其他代码生成配置的选择，见[Tiling参数计算与传递](../model/tiling-parameters.md)。
