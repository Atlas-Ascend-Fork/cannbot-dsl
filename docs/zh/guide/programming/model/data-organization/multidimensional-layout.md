<span id="多维tensor的布局"></span>
<span id="多维分块与存储容量"></span>

# 多维数据分块与搬运

上一节将一维Tensor分成多段搬运。本节将同样的方法用于矩阵：先确定一个数据块的位置，将它搬入UB，再遍历所有数据块，复制完整矩阵。

::: info 示例说明

- 输入`gm_x`是形状为`(250, 300)`、元素类型为`float32`的GM Tensor，按行连续存储，即`stride=(300, 1)`。步长的单位为元素。
- 本例选择的**分块大小**（Tile Shape）为`(64, 128)`，表示一个完整数据块包含64行128列。UB缓冲区按这个大小分配。分块大小由开发者结合算子特点和片上存储容量选择。

:::

<span id="多维数据分块"></span>

## 确定二维数据块

分块大小确定每个完整块的行数、列数，块序号确定当前处理哪个块。在核函数中，使用[tile_slice](../../../../api/compute/tensor/tile-slice.md)取得块序号为`(2, 1)`的数据：

```python
import cannbotdsl as cbd

tile_shape = (64, 128)
gm_tile = cbd.tile_slice(gm_x, tile_shape, (2, 1))
```

| 参数 | 行维度 | 列维度 |
| --- | --- | --- |
| 分块大小`tile_shape` | 64行 | 128列 |
| 块序号`(2, 1)` | 行块编号2 | 列块编号1 |
| 元素起始下标 | `64 × 2 = 128` | `128 × 1 = 128` |

编号从0开始。`gm_tile`从原矩阵的第128行、第128列开始，包含64行128列，形状为`(64, 128)`。图中框选了这个数据块，右侧将其放大显示：

<figure class="guide-diagram guide-diagram--asc" tabindex="0" aria-label="在250行300列的矩阵中选择行块编号2列块编号1，并放大显示当前GM数据块">

![矩阵按64行128列分块，蓝色区域为块序号2和1对应的数据块；放大后的GM切片仍使用原矩阵的步长300和1。](../../../figures/matrix-copy-select.svg)

<figcaption>选择当前数据块；上方为列块编号，左侧为行块编号</figcaption>
</figure>

## 将矩阵块搬入UB

为当前块分配UB缓冲区，并用[make_layout](../../../../api/data-structures/tensor/make_layout.md)指定布局：

```python
ub_tile = cbd.Buffer(
    cbd.MemLoc.UB, gm_x.dtype, cbd.make_layout(tile_shape)
)
```

这里的分块大小与缓冲区形状均为`(64, 128)`。`make_layout`省略`stride`时，CANNBot-DSL框架按行主序生成连续步长，因此`ub_tile.stride`为`(128, 1)`。

三者的步长分别来自：

| Tensor | 步长 | 确定方式 |
| --- | --- | --- |
| 原矩阵`gm_x` | `(300, 1)` | 本例输入每行300个元素，各行依次连续存储 |
| 源切片`gm_tile` | `(300, 1)` | `tile_slice`沿用原矩阵的步长，相邻两行起点仍相隔300个元素 |
| UB Tensor `ub_tile` | `(128, 1)` | 本例将缓冲区设为每行128个元素，`make_layout`据此生成连续布局 |

使用[mem_copy](../../../../api/data-movement/mem-copy.md)将这个64行128列的数据块搬入UB：

```python
cbd.mem_copy(ub_tile, gm_tile)
```

::: info 说明
本例通过源、目的Tensor的形状和步长描述搬运范围与数据排列。CANNBot-DSL据此生成搬运行数、每行数据量及行间隔等参数，开发者无需逐项配置底层搬运参数。
:::

<figure class="guide-diagram guide-diagram--asc" tabindex="0" aria-label="将选中的GM数据块搬入UB，源行步长为300，目的行步长为128">

![源矩阵中的当前块为64行128列，行步长300；mem_copy将其写入形状为64行128列、行步长128的UB缓冲区。](../../../figures/matrix-copy-transfer.svg)

<figcaption>搬运同一个数据块；蓝色区域表示本次访问的数据</figcaption>
</figure>

<span id="二维切片与尾块"></span>

## 处理二维尾块

矩阵边缘的数据块可能不足64行或128列。最后一个块的序号为`(3, 2)`，从第192行、第256列开始：

```python
src_tail = cbd.tile_slice(gm_x, tile_shape, (3, 2))
```

CANNBot-DSL框架根据输入大小和块的起点，分别确定两维的实际长度：

| 维度 | 起始下标 | 剩余长度 |
| --- | --- | --- |
| 行 | `64 × 3 = 192` | `250 - 192 = 58` |
| 列 | `128 × 2 = 256` | `300 - 256 = 44` |

因此，`src_tail.shape`为`(58, 44)`。UB缓冲区仍按64行128列分配，本次只使用其前58行、每行前44个元素：

```python
rows, cols = src_tail.shape
ub_tail = ub_tile[:rows, :cols]
cbd.mem_copy(ub_tail, src_tail)
```

`src_tail`和`ub_tail`分别描述GM中的有效数据与UB中的写入区域。CANNBot-DSL框架根据两者的形状和步长，推导搬运行数、每行的数据长度和两端的行间距。

<figure class="guide-diagram guide-diagram--asc" tabindex="0" aria-label="同一矩阵的最后一个块为58行44列，搬入64行128列UB缓冲区中的有效范围">

![绿色区域表示原矩阵中58行44列的尾块，以及UB中用于接收它的有效范围；UB行步长保持128。](../../../figures/matrix-copy-tail.svg)

<figcaption>处理最后一个数据块；绿色区域表示本次有效范围</figcaption>
</figure>

`ub_tail.shape`变为`(58, 44)`，但步长仍为`(128, 1)`，因为每行的起点仍由原UB布局决定。

<span id="分块循环与写回"></span>

## 复制完整矩阵

下面将输入矩阵`gm_x`中的全部元素复制到输出矩阵`gm_out`。两者形状均为`(250, 300)`，元素类型均为`float32`，并按行连续存储。

250行按每块64行划分，共4个行块；300列按每块128列划分，共3个列块。先固定一个行块，处理这一行的3个列块，再进入下一个行块：

| 外层行块编号`row_id` | 内层依次处理的块序号 |
| --- | --- |
| 0 | `(0, 0)`、`(0, 1)`、`(0, 2)` |
| 1 | `(1, 0)`、`(1, 1)`、`(1, 2)` |
| 2 | `(2, 0)`、`(2, 1)`、`(2, 2)` |
| 3 | `(3, 0)`、`(3, 1)`、`(3, 2)` |

例如，`row_id=2`、`col_id=1`时，本轮处理第128～191行、第128～255列：

- `input_block`表示输入矩阵`gm_x`中这一区域的数据。
- `output_block`表示输出矩阵`gm_out`中相同行列范围的写入位置。
- `ub_block`表示UB缓冲区中用于暂存这些数据的有效范围。

::: info 两次搬运的读写位置

**搬入UB**

`mem_copy(ub_block, input_block)`读取输入矩阵`gm_x`中的`input_block`，写入UB中的`ub_block`。

**写回输出矩阵**

`mem_copy(output_block, ub_block)`读取UB中的`ub_block`，写入输出矩阵`gm_out`中的`output_block`。

:::

下面的核函数和Host入口完成这个过程：

```python
@cbd.kernel
def copy_matrix(gm_x, gm_out):
    tile_shape = (64, 128)
    ub_tile = cbd.Buffer(
        cbd.MemLoc.UB, gm_x.dtype, cbd.make_layout(tile_shape)
    )
    row_blocks = cbd.ceil_div(gm_x.shape[0], tile_shape[0])
    col_blocks = cbd.ceil_div(gm_x.shape[1], tile_shape[1])
    for row_id in range(row_blocks):
        for col_id in range(col_blocks):
            input_block = cbd.tile_slice(gm_x, tile_shape, (row_id, col_id))
            output_block = cbd.tile_slice(gm_out, tile_shape, (row_id, col_id))
            rows, cols = input_block.shape
            ub_block = ub_tile[:rows, :cols]
            cbd.mem_copy(ub_block, input_block)
            cbd.mem_copy(output_block, ub_block)


@cbd.host
def run(gm_x, gm_out):
    copy_matrix[1](gm_x, gm_out)
```

[ceil_div](../../../../api/compute/tensor/ceil_div.md)分别计算行块数4和列块数3。`copy_matrix[1]`启动一个逻辑Block，按表中的顺序处理全部12块。每一轮均先搬入UB，再写入输出矩阵；最后一轮处理58行44列的尾块。

上面的循环反复使用同一块UB缓冲区。连续处理多个数据块时，还可以用RingBuffer管理多块缓冲区，下一节[使用RingBuffer复用缓冲区](./ring-buffer.md)介绍其读写方式。
