# 核间任务分配

多核并行计算时，多个逻辑Block执行同一份核函数。开发者根据Block编号划分各Block处理的数据范围，使它们共同完成算子的计算。

## 分配数据块

数据块可以是一段连续元素，也可以是矩阵中的一块区域。以一维数据为例，将1000个元素按每块最多128个元素划分，共有8块。使用4个Block按跨步方式分配时：

| Block编号 | 处理的数据块编号 |
| --- | --- |
| 0 | 0、4 |
| 1 | 1、5 |
| 2 | 2、6 |
| 3 | 3、7 |

跨步分配使每个Block按相同规则取得后续任务。实际算子也可以将连续的数据块分给同一Block，任务划分应结合工作量与数据复用选择。

<span id="根据block编号处理任务"></span>

## 按Block编号分配数据块

[get_block_idx](../../../api/execution/device/get-block-idx.md)和[get_block_num](../../../api/execution/device/get-block-num.md)分别取得当前Block编号和本次启动的Block总数。

下面以分块复制说明表中的任务分配。`x`和`out`均为包含1000个`float32`元素的连续GM Tensor。Host函数启动4个Block，每个Block在UB中分配一个可容纳128个元素的缓冲区。

```python
import cannbotdsl as cbd


@cbd.kernel
def copy_blocks(x, out):
    x_ub = cbd.Buffer(cbd.MemLoc.UB, x.dtype, cbd.make_layout((128,)))
    block_id = cbd.get_block_idx()
    block_count = cbd.get_block_num()
    tile_count = cbd.ceil_div(x.shape[0], 128)

    for tile_id in cbd.range(block_id, tile_count, block_count):
        src = cbd.tile_slice(x, (128,), (tile_id,))
        dst = cbd.tile_slice(out, (128,), (tile_id,))
        count = src.shape[0]
        active = x_ub[:count,]
        cbd.mem_copy(active, src)
        cbd.mem_copy(dst, active)


@cbd.host
def run(x, out):
    copy_blocks[4](x, out)
```

`tile_count`为8。各Block从自己的编号开始，每次将数据块编号增加4。例如，Block 3依次处理第3块和第7块，每次将输入中对应的数据搬入UB，再写入输出中的相同位置。

矩阵计算也可以先划分输出矩阵块，再按块编号分配任务。需要连续处理相邻数据块时，也可以为每个Block分配一段连续的块编号。

## 确定每块的有效范围

输入长度不能被块大小整除时，最后一个不足完整块大小的数据块称为尾块。本例前7块各有128个元素；第7块从下标896开始，包含104个有效元素。

<figure class="guide-diagram guide-diagram--asc" tabindex="0" aria-label="四个Block按跨步方式处理八个数据块，最后一块包含104个元素">

![四个Block按跨步方式处理八个数据块，最后一块包含104个元素。](../../figures/multicore-tail-tiling.svg)

<figcaption>多核任务分配与尾块</figcaption>
</figure>

CANNBot-DSL框架根据原Tensor的长度、块大小和块编号，自动推导`tile_slice`返回的Tensor形状。处理第7块时，`src.shape`和`dst.shape`均为`(104,)`，因此`count=104`。上面的代码取UB缓冲区的前104个元素参与两次搬运，将结果写入`out[896]`至`out[999]`。

::: info 说明
尾块的计算方式取决于算子。逐元素计算可以使用掩码控制参与运算的元素；需要按完整数据块计算时，应根据运算要求处理补齐区域，并按输出的有效范围写回结果。`tile_slice`提供的实际形状可用于确定这些范围。
:::

<span id="按目标设备选择配置"></span>

## 选择启动核数

启动核数需要结合任务数量、各任务的工作量和可用计算资源确定。可用核数通过[get_platform_info](../../../api/compilation/host/platform/get-platform-info.md)查询，并受相应执行流的核配额影响。

::: info 核数与任务数
一个Block可以循环处理多个数据块。以上例为例，8块数据分给4个Block，每个Block处理两块。块数、块大小和启动核数是相互关联的配置，应一起考虑。
:::

<span id="多核执行"></span>
<span id="hardware-model-s2"></span>
<span id="hardware-model-s8"></span>
<span id="hardware-model-s9"></span>
<span id="hardware-model-s12"></span>
<span id="data-and-layout-s5"></span>
<span id="code-generation-s10"></span>
<span id="hardware-model-s6"></span>
<span id="hardware-model-s7"></span>

<span id="继续确定核内分块"></span>

## 核间任务分配与核内分块

各Block取得任务后，还需确定每次搬入片上存储并参与计算的数据量。这两个层次分别解决以下问题：

| 层次 | 需要确定的内容 | 本例 |
| --- | --- | --- |
| 核间任务分配 | 每个Block负责哪些数据 | Block 0处理第0块和第4块 |
| 核内分块 | 当前Block每次处理多少数据 | 每次搬运最多128个元素，复用同一个UB缓冲区 |

一个Block负责的数据可以分多次处理。例如，负责一段矩阵行的Block，可以根据UB容量把这些行分成多批处理；矩阵乘法则可以将输入分多次搬入L1、L0，在L0C中累加结果。

每次处理的数据量受到片上存储容量的限制。下一节[核内分块与存储容量](./tiling-capacity.md)通过缓冲区声明和容量计算示例，说明如何选择块大小。
