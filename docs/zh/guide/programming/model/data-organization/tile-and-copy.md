<span id="data-and-layout-s4"></span>
<span id="选取数据块"></span>
<span id="选取与搬运数据"></span>

# Tensor切片与数据搬运

以使用UB缓冲区的SIMD矢量计算为例，输入和输出通常保存在GM中，计算所需的数据先搬入UB。UB容量有限，较大的输入需要分块处理。

::: info 说明

- **数据分块（Tiling）**：确定块大小和各核承担的数据范围，具体方法见[多核并行与数据分块](../tiling.md)。
- **Tensor切片**：访问原Tensor中的一部分数据，得到与原数据共享存储的视图。
- **数据搬运**：将源Tensor中的数据复制到目的Tensor。

可以结合本节示例，完成一维数据的分块搬运，并按实际长度处理尾块。

:::

本例将输入Tensor`x`中的1000个`float32`元素分次搬入UB。选择的分块大小为`(128,)`，即每个完整数据块包含128个元素，最后一块使用剩余的实际长度。

前7个数据块各包含128个元素，最后一块包含104个元素，共8块。`t`表示当前处理的数据块编号，取值为0至7。输出Tensor`out`与`x`具有相同的形状和元素类型。

<span id="搬运数据"></span>

输入与输出的数据分块如下，元素下标从0开始：

| 块序号`t` | 元素范围 | 元素数量 |
| --- | --- | --- |
| 0 | 0～127 | 128 |
| 1 | 128～255 | 128 |
| 2 | 256～383 | 128 |
| 3 | 384～511 | 128 |
| 4 | 512～639 | 128 |
| 5 | 640～767 | 128 |
| 6 | 768～895 | 128 |
| 7 | 896～999 | 104 |

本例将各块数据依次搬入UB，再写回GM中的输出Tensor。

## 分配UB缓冲区

使用[Buffer](../../../../api/data-structures/storage/buffer/overview.md)为本次处理的数据块分配UB缓冲区：

```python
import cannbotdsl as cbd

x_ub = cbd.Buffer(
    cbd.MemLoc.UB, cbd.dtypes.float32, cbd.make_layout((128,))
)
```

`x_ub`是Buffer返回的Tensor，数据位于UB中。[make_layout](../../../../api/data-structures/tensor/make_layout.md)指定其形状；本例传入`(128,)`并省略`stride`，生成连续步长。因此，这个Tensor具有以下属性：

| 属性 | 本例取值 | 含义 |
| --- | --- | --- |
| [shape](../../../../api/data-structures/tensor/properties/shape-and-rank.md) | `(128,)` | 一维Tensor，包含128个元素 |
| [stride](../../../../api/data-structures/tensor/properties/stride.md) | `(1,)` | 元素下标每增加1，存储偏移增加1个元素，即连续排列 |

本例中，每个`float32`元素占4字节，因此缓冲区占用`128 × 4 = 512`字节。

<span id="tile-slice-切块的主力接口"></span>
<span id="按块序号选取数据"></span>

## 按块创建Tensor切片

使用[tile_slice](../../../../api/compute/tensor/tile-slice.md)访问第`t`块数据：

```python
src_tile = cbd.tile_slice(x, (128,), (t,))
```

`tile_slice`的第二个参数指定块大小，第三个参数指定块序号。第`t`块从元素下标`128 × t`开始，每块最多128个元素。

CANNBot-DSL框架根据原Tensor的长度、块大小和块序号，自动推导切片的实际形状。第0至6块的`src_tile.shape`为`(128,)`；第7块从下标896开始，只剩104个元素，因此自动推导为`(104,)`。

切片与`x`共享存储；创建切片不会复制数据。

<span id="将有效元素搬入ub"></span>

## 将输入搬入UB

按`src_tile.shape[0]`取得当前块的实际长度，并创建UB中对应范围的Tensor切片：

```python
count = src_tile.shape[0]
ub_tile = x_ub[:count,]
cbd.mem_copy(ub_tile, src_tile)
```

[mem_copy](../../../../api/data-movement/mem-copy.md)的第一个参数是目的Tensor，第二个参数是源Tensor。

- 处理第0至6块时，`count=128`，将当前块的128个元素搬入UB。
- 处理第7块时，`count=104`，将输入的最后104个元素搬入UB的前104个位置。

`x_ub`的容量始终为128个元素，`ub_tile`的形状则为`(count,)`。Tensor下标的用法见[Tensor索引与切片](../../../../api/data-structures/tensor/indexing.md)。

<span id="将结果写回输出"></span>

## 将结果写回GM

同样使用`tile_slice`取得输出中对应的数据块，再将UB中的数据写回：

```python
dst_tile = cbd.tile_slice(out, (128,), (t,))
cbd.mem_copy(dst_tile, ub_tile)
```

- 处理第0至6块时，每次将128个元素写入输出的对应范围。
- 处理第7块时，`dst_tile.shape`为`(104,)`，将UB中的104个元素写入`out[896]`至`out[999]`。

::: info 尾块处理

`tile_slice`根据原Tensor的形状和块的起始位置确定实际长度。本例只复制数据，以`count`保存这个长度，两次搬运使用的源、目的Tensor形状均为`(count,)`。

| 搬运方向 | 源Tensor | 目的Tensor |
| --- | --- | --- |
| GM搬入UB | `src_tile` | `ub_tile` |
| UB写回GM | `ub_tile` | `dst_tile` |

:::

## 完整示例

核函数使用一个Vector Core依次复制所有数据块。[ceil_div](../../../../api/compute/tensor/ceil_div.md)将输入长度除以块大小并向上取整：1000个元素按每块128个元素处理，循环共执行8次。

```python
import cannbotdsl as cbd


@cbd.kernel
def _copy_kernel(x, out):
    x_ub = cbd.Buffer(cbd.MemLoc.UB, x.dtype, cbd.make_layout((128,)))
    for t in range(cbd.ceil_div(x.shape[0], 128)):
        src_tile = cbd.tile_slice(x, (128,), (t,))
        dst_tile = cbd.tile_slice(out, (128,), (t,))
        count = src_tile.shape[0]
        ub_tile = x_ub[:count,]
        cbd.mem_copy(ub_tile, src_tile)
        cbd.mem_copy(dst_tile, ub_tile)


@cbd.host
def run(x, out):
    _copy_kernel[1](x, out)


if __name__ == "__main__":
    import torch
    import torch_npu

    x = torch.arange(1000, device="npu", dtype=torch.float32)
    out = torch.empty_like(x)
    run(x, out)
    torch.testing.assert_close(out.cpu(), x.cpu(), rtol=0, atol=0)
```

<span id="data-and-layout-s6"></span>

一维分块中，切片的实际长度决定每次搬运多少个元素。输入为矩阵时，需要分别确定行、列的范围；下一节[多维数据分块与搬运](./multidimensional-layout.md)将同样的方法推广到二维数据。
