# 矩阵计算进阶：分块与累加

矩阵算子的分块需要回答两个问题：每个Block计算输出矩阵的哪一部分，以及这部分结果怎样沿K维分段累加。本节分别介绍这两种分块，先讲核内的K维计算，再讲M、N方向的输出任务划分。

矩阵计算可以按以下方式组织：GM→L1一次准备较大的K块，L1→L0分次加载较小的K块，部分结果保留在同一块L0C中。下面用`float16`输入说明这一过程。

<span id="矩阵分块与累加"></span>
<span id="compute-s10"></span>
<span id="cube-and-mix-s2"></span>
<span id="k方向累加"></span>
<span id="沿k维分段累加"></span>
<span id="data-and-layout-s11"></span>
<span id="沿k维分块累加"></span>
<span id="将k维分成两段"></span>
<span id="在l1和l0使用不同的k块"></span>

## 沿K维分段计算

本例的输入、输出均位于GM：

| Tensor | GM中的形状 | 数据类型 |
| --- | --- | --- |
| 左矩阵A | `(16, 128)`，即M=16、K=128 | `float16` |
| 右矩阵B | `(128, 48)`，即K=128、N=48 | `float16` |
| 输出C | `(16, 48)` | `float32` |

在核内，L1每次保存K维64个元素对应的数据，L0每次加载K维32个元素对应的数据：

| 存储位置 | A的逻辑形状 | B的逻辑形状 | 使用方式 |
| --- | --- | --- | --- |
| GM完整输入 | `(16, 128)` | `(128, 48)` | 保存本次矩阵乘法的全部输入 |
| L1缓冲区 | `(16, 64)` | `(64, 48)` | 从GM分两次搬入，每次覆盖K维64个元素 |
| L0A、L0B | `(16, 32)` | `(48, 32)` | 每块L1数据分两次加载，每次计算K维32个元素 |
| L0C | — | — | 保存形状`(16, 48)`的累加结果 |

<figure class="guide-diagram guide-diagram--asc" tabindex="0" aria-label="GM保存K维128个元素的完整矩阵，L1每次保存64，L0每次使用32，四次乘加共用同一L0C结果">

![GM、L1、L0的逻辑形状逐级减小，L0C保留同一输出块的结果。](../../../figures/matrix-k-logical-flow.svg)

<figcaption>GM、L1、L0的数据范围与K维分段</figcaption>
</figure>

### 一块L1数据对应两次乘加

第一次GM→L1搬入A的第0～63列和B的第0～63行。随后：

1. 取L1中前32个K元素对应的数据，加载到L0并计算。
2. 取L1中后32个K元素对应的数据，加载到L0，继续累加。

第二次GM→L1搬入A的第64～127列和B的第64～127行，再按相同方式计算两次。总共4次乘加覆盖全部128个K元素：

| 乘加次序 | GM中的K范围 | `init` | A、B元素全为1时，调用后的`acc` |
| --- | --- | --- | --- |
| 第1次 | 0～31 | `True` | 每个元素为32 |
| 第2次 | 32～63 | `False` | 每个元素为64 |
| 第3次 | 64～95 | `False` | 每个元素为96 |
| 第4次 | 96～127 | `False` | 每个元素为128 |

<span id="初始化与继续累加"></span>
<span id="保留同一块累加缓冲区"></span>
<span id="数据复用与存储容量"></span>

### 实现K维分段

L1和L0输入使用RingBuffer管理缓冲区；同一个输出块的`acc`在K循环外取得，4次计算持续累加到该Tensor：

```python
import cannbotdsl as cbd

@cbd.kernel
def matmul_parts(a, b, out):
    a_l1 = cbd.RingBuffer(cbd.MemLoc.L1, a.dtype, cbd.make_layout((16, 64)), depth=2)
    b_l1 = cbd.RingBuffer(cbd.MemLoc.L1, b.dtype, cbd.make_layout((64, 48)), depth=2)
    a_l0 = cbd.RingBuffer(cbd.MemLoc.L0A, a.dtype, cbd.make_layout((16, 32)), depth=2)
    b_l0 = cbd.RingBuffer(cbd.MemLoc.L0B, b.dtype, cbd.make_layout((48, 32)), depth=2)
    acc = cbd.Buffer(cbd.MemLoc.L0C, cbd.dtypes.float32, cbd.make_layout((16, 48)))

    for k_l1 in range(2):
        cbd.mem_copy(a_l1.next_write(), cbd.tile_slice(a, (16, 64), (0, k_l1)))
        cbd.mem_copy(b_l1.next_write(), cbd.tile_slice(b, (64, 48), (k_l1, 0)))
        a_current = a_l1.next_read()
        b_current = b_l1.next_read()
        for part in range(2):
            a_part = cbd.tile_slice(a_current, (16, 32), (0, part))
            b_part = cbd.tile_slice(b_current, (32, 48), (part, 0)).permute(1, 0)
            cbd.mem_copy(a_l0.next_write(), a_part)
            cbd.mem_copy(b_l0.next_write(), b_part)
            acc = cbd.matmul(
                acc, a_l0.next_read(), b_l0.next_read(), init=(k_l1 == 0 and part == 0)
            )
    cbd.mem_copy(out, acc)

@cbd.host
def run_parts(a, b, out):
    matmul_parts[1](a, b, out)
```

`k_l1`选择GM中的前64个或后64个K元素，`part`选择当前L1数据块中的前32个或后32个K元素。L0B按`(N, K)`组织，因此先对B的L1切片交换访问轴，再加载。

::: info 说明
框架根据每次访问的Tensor生成搬运与乘加参数，并处理RingBuffer读写和轮转时的依赖。算子代码确定K块大小，在第一次乘加时初始化`acc`，在后续乘加时保留已有结果。
:::

::: warning 注意
同一个输出块在整个K循环内使用同一块L0C。若L0C也使用RingBuffer，应在K循环前调用一次`next_write()`取得累加Tensor。
:::

本例每块A的L1缓冲区占2048字节，B占6144字节，两路均为`depth=2`，共占16384字节L1。增加K块或缓冲深度会增加存储占用；`depth=2`提供两块存储，实际重叠还取决于预取与使用顺序。

采用K维补齐计算时，应确保参与乘加的补齐元素为0。分形存储的容量补齐不等同于数据已经置0；操作数的具体要求见[matmul](../../../../api/compute/matrix/matmul.md)。

<span id="多核计算与两级分块"></span>
<span id="先划分输出矩阵"></span>
<span id="多核与多级分块"></span>

## 按M、N划分输出任务

K维分段用于计算同一个输出块。M、N方向的分块则将输出矩阵划为多个独立区域，交给不同Block处理。

例如，GM中的A为`(64, 128)`、B为`(128, 96)`，输出C为`(64, 96)`。按16行48列划分输出，共有4行2列、8个输出块：

<figure class="guide-diagram guide-diagram--asc" tabindex="0" aria-label="64行96列的输出分成八个16行48列的数据块，由四个Block跨步处理">

![M方向分四块、N方向分两块，四个Block分别处理不同的输出区域。](../../../figures/matrix-output-task-grid.svg)

<figcaption>输出矩阵的M、N分块</figcaption>
</figure>

| Block编号 | 处理的输出块编号 |
| --- | --- |
| 0 | 0、4 |
| 1 | 1、5 |
| 2 | 2、6 |
| 3 | 3、7 |

输出块按行编号，`m_id = tile_id // 2`、`n_id = tile_id % 2`。例如，输出块3位于第1个行块、第1个列块，覆盖输出的第16～31行、第48～95列。每个输出块仍需完成长度为128的整个K维计算。

融合算子可以根据规模选择沿M或N分配输出任务，再在核内采用两级K块。上面的网格同时展示M、N两个方向；核间编号与跨步分配的方法见[核间任务分配](../tiling.md)。

<span id="尾块与计算范围"></span>

<span id="处理m、n方向的尾块"></span>

## 尾块处理

输入A为`(18, 32)`、B为`(32, 48)`的`float16` GM Tensor，输出为`(18, 48)`的`float32` GM Tensor。沿M方向每次处理16行：第一块包含16行，第二块只包含最后2行。本节说明第二块的处理。

<figure class="guide-diagram guide-diagram--asc" tabindex="0" aria-label="18行输入按16行分块，最后2行参与乘法并产生2行48列输出">

![A的最后2行与完整B相乘，得到输出的最后2行。](../../../figures/matrix-tail-logical-range.svg)

<figcaption>M方向尾块：按实际2行完成搬运、计算和写回</figcaption>
</figure>

先取得GM输入和输出的尾块：

```python
src = cbd.tile_slice(a, (16, 32), (1, 0))  # shape=(2, 32)
dst = cbd.tile_slice(out, (16, 48), (1, 0))  # shape=(2, 48)
valid_rows = src.shape[0]  # 2
```

核内缓冲区仍按16行准备。L1、L0A和L0C分别使用与本次2行数据对应的视图；B的32行48列全部参与计算：

| 数据 | 缓冲区声明形状 | 本次参与访问的形状 |
| --- | --- | --- |
| L1中的A | `(16, 32)` | `(2, 32)` |
| L0A | `(16, 32)` | `(2, 32)` |
| L1中的B | `(32, 48)` | `(32, 48)` |
| L0B，按`(N, K)` | `(48, 32)` | `(48, 32)` |
| L0C | `(16, 48)` | `(2, 48)` |

下面的`a_l1`、`a_l0`和`acc`分别是表中的L1、L0A、L0C缓冲区，`b_l0`已加载完整B：

```python
a_l1_tail = a_l1[:valid_rows, None]
a_l0_tail = cbd.from_tensor(a_l0, layout=cbd.make_layout((valid_rows, 32)))
acc_tail = cbd.from_tensor(acc, layout=cbd.make_layout((valid_rows, 48)))

cbd.mem_copy(a_l1_tail, src)
cbd.mem_copy(a_l0_tail, a_l1_tail)
acc_tail = cbd.matmul(acc_tail, a_l0_tail, b_l0, init=True)
cbd.mem_copy(dst, acc_tail)
```

::: info 说明
`tile_slice`根据原Tensor的边界确定尾块的实际形状。算子代码据此限定核内视图；CANNBot-DSL再根据这些Tensor生成搬运与矩阵乘加参数。本例只计算并写回最后2行。
:::
