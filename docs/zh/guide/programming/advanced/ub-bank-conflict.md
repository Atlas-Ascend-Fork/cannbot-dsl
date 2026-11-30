# 避免 UB 的 bank 冲突

矢量计算需要从 UB 读取输入并向 UB 写入结果。UB 由多个可并行访问的存储单元（bank）组成。同一周期内，如果多次访问争用同一个 bank 或超出一组 bank 的读写能力，部分访问就需要等待。本节以 **NPU 架构版本 3510** 为例，说明如何根据访问地址判断冲突，以及如何安排 UB 中的数据和读取顺序。

## UB 地址如何分布到 bank

3510 的 UB 容量为 256 KiB，分为 8 个 bank group，每组含 2 个 bank，每个 bank 的容量为 16 KiB。连续地址以 32 字节为单位在 8 组间交织排列。以 UB 起点为地址 0，第一个 32 字节位于组 0 的 bank 0，接下来的 32 字节位于组 1 的 bank 0。经过 8 组后，地址从 `0x0100` 开始落入各组的 bank 1。

<figure class="guide-diagram guide-diagram--asc">

![每格表示 32 字节的起始地址。地址沿组 0 至组 7 排列，再切换组内 bank。组 0 的 bank 0 包含 0x0000、0x0200，组 0 的 bank 1 包含 0x0100、0x0300。](../../figures/ub-bank-3510.svg)

<figcaption>3510 UB 的低位地址交织排布</figcaption>
</figure>

相隔 512 字节的两个地址会落在同一组的同一个 bank。已知相对 UB 起点的字节地址 `addr`，可以用 `(addr // 32) % 8` 求组号，用 `(addr // 256) % 2` 求组内的 bank 编号。

下图对照同一周期内的一读一写。固定读地址，只改变写地址，就能看出两个请求落在同一个 bank 还是不同的 bank。

| UB 读地址 | UB 写地址 | 读写起点落在何处 | 同周期访问结果 |
| --- | --- | --- | --- |
| `0x0000` | `0x4000` | 均在组 0、bank 0 | 争用同一个 bank |
| `0x0000` | `0x4100` | 均在组 0，读在 bank 0，写在 bank 1 | 这一读一写可并行 |

<figure class="guide-diagram guide-diagram--asc">

![读写箭头分别指向组 0 的 bank 0 和 bank 1，对比相同与不同目标。](../../figures/ub-bank-rw-ports.svg)

<figcaption>同一周期内，读写请求所访问的 bank</figcaption>
</figure>

## 哪些访问会发生冲突

一个 bank 每周期可执行一次读或一次写。同一组的两个 bank 可以并行执行两次读，或一次读和一次写。下表讨论同一周期发起的连续访存请求。

| 访问组合 | 冲突条件 |
| --- | --- |
| 读和读 | 两次独立读取落在同一个 bank，或同一组需要处理超过两次读 |
| 读和写 | 读与写落在同一个 bank，或同一组需要同时处理两次读和一次写 |
| 写和写 | 两次写落在同一组，即使写入组内不同的 bank 也会冲突 |

## 如何减少 UB bank 冲突

先找出可能在同一周期发生的读写，按起点和步长算出它们访问的 bank 和 bank group，再对照上表判断哪些请求会争用端口。如果计算允许改变取数顺序，可以先尝试把同一次读取的数据分散到不同组。如果计算必须按既定顺序取数，可以调整这些数据在 UB 中的存放位置。下面分别举例说明。

### 调整数据访问顺序

对于按行连续存放的二维 Tensor，还可以调整每次矢量计算读取哪些数据。例如，8 行 64 列的 `float32` 数据每行占 256 字节。若一次从每行的相同列位置各读一个 32 字节数据块，8 个起点依次相隔 256 字节，全部落在同一个 bank group。若计算允许逐行进行，则可一次读取同一行中相邻的 8 个数据块，起点依次相隔 32 字节，分布在 8 个不同的组。

<figure class="guide-diagram guide-diagram--asc">

![在 8 行 64 列的数据上对照一次跨行读取和一次逐行读取的 8 个数据块。](../../figures/ub-bank-row-access.svg)

<figcaption>UB 起点按 256 字节对齐时，跨行与逐行读取的数据分布</figcaption>
</figure>

<span id="分散连续广播加载的地址"></span>

### 通过副本间距分散广播读取

假设计算需要依次取出四个相邻的数，每个数要填满一个矢量寄存器。这种“一次读一个数，寄存器的各个元素都使用它”的操作称为广播加载。计算决定了要读哪四个值；它们在 UB 中从哪些地址读出，则可以通过布局调整。

以一张按 32 字节对齐、包含 256 个 `float32` 系数的表为例。前四项的字节偏移为 0、4、8、12，全部落在同一个 bank。如果这几次读取在执行时重叠，就会争用这个 bank。可以在 UB 中保存多份相同的表，每次从不同副本取出所需的那一项。**副本间距决定读取能否分散。**

| 前四项从哪里读 | 相对表首的四个读取起点（字节） | 起点所在的 bank group（假设表首为 0） |
| --- | --- | --- |
| 都从原表读 | 0、4、8、12 | 0、0、0、0 |
| 分别从四份副本读，副本紧密排列 | 0、1028、2056、3084 | 0、0、0、0 |
| 分别从四份副本读，每份末尾多留 32 字节 | 0、1060、2120、3180 | 0、1、2、3 |

一份表占 1024 字节，恰好是 256 字节（8 组 × 32 字节）的整数倍，紧密排列时每份副本都从同一组开始。多留 32 字节后，下一份的起点移到下一组；再从第 0、1、2、3 份副本分别取第 0、1、2、3 项，就能读到原来的四个值，同时把请求分散到四个组。

<figure class="guide-diagram guide-diagram--asc">

![前四个系数分别从四份副本读取。相对表首的元素偏移为 0、265、530 和 795，读取起点分布在四个组。](../../figures/ub-bank-scale-broadcast.svg)

<figcaption>用带间距的系数表副本分散四次广播加载</figcaption>
</figure>

::: info 何时值得准备副本
同一张表被反复读取时，多次计算可以复用这些副本。本例用 4224 字节 UB 保存四份带间距的表，单份表只需 1024 字节。比较方案时，应保持输入和计算相同，核对输出，并把准备副本的搬运计入设备耗时。
:::

::: details CANNBot-DSL 示例：准备副本并广播加载

核函数的输入 `coeff` 是 GM 中的一维系数表。将它搬到 UB 的四行中，每行的前 256 个位置存放相同的系数，末尾 8 个位置用于拉开间距。

```python
import cannbotdsl as cbd
from cannbotdsl.ops import reg

row_stride = 256 + 8
copies = cbd.Buffer(cbd.MemLoc.UB, coeff.dtype, cbd.make_layout((4, row_stride)))
for row in cbd.range(4):
    dst = cbd.tile_slice(copies, (1, 256), (row, 0))
    cbd.mem_copy(dst.flatten(), coeff)
```

`vload_broadcast` 的偏移以元素为单位。第 `r` 个副本从 `r × row_stride` 开始，读取该副本的第 `r` 项时再加 `r`。下面取出的四个寄存器分别用于后续矢量计算。

```python
with cbd.vf(mode="simd"):
    scale0 = reg.vload_broadcast(copies, 0)
    scale1 = reg.vload_broadcast(copies, row_stride + 1)
    scale2 = reg.vload_broadcast(copies, 2 * row_stride + 2)
    scale3 = reg.vload_broadcast(copies, 3 * row_stride + 3)
```

:::

### 离散访存

对于 gather/scatter 这类按索引访问 UB 的操作，还需关注 bank 内部的 **subbank**。3510 的每个 bank 分为 4 个宽 8 字节的 subbank。同批索引访问同一 subbank 的不同起始地址时，可能发生冲突。可以根据实际索引分布调整数据排列，使这些访问分散到不同 subbank。
