<span id="循环复用缓冲区"></span>

# 使用RingBuffer复用缓冲区

前面的分块循环使用Buffer分配一块UB缓冲区，依次搬入、搬出各个数据块。[RingBuffer](../../../../api/data-structures/storage/ring-buffer/RingBuffer.md)管理可循环复用的缓冲区，用于连续处理多个数据块。

下面创建包含两块UB缓冲区的RingBuffer：

```python
import cannbotdsl as cbd

inputs = cbd.RingBuffer(
    cbd.MemLoc.UB, cbd.dtypes.float32, cbd.make_layout((128,)), depth=2
)
```

`depth=2`表示分配两块缓冲区，每块容纳128个`float32`元素，共占用1024字节。`depth=1`时只分配一块缓冲区，仍通过相同的读写接口取得Tensor。

<span id="选取读写缓冲区"></span>

## 读写缓冲区

- **写入缓冲区**：调用`next_write()`选取本次写入使用的缓冲区，并返回对应的Tensor。
- **读取缓冲区**：调用`next_read()`选取本次读取使用的缓冲区，并返回对应的Tensor。

写入位置和读取位置各自从第一块开始，每次调用对应接口后向后移动一块，到达末尾后回到第一块。

下面将输入`x`分块搬入UB，再写入输出`out`，展示读写位置的轮转。两者均为长度1000、元素类型为`float32`的GM Tensor：

```python
for t in range(cbd.ceil_div(x.shape[0], 128)):
    src_tile = cbd.tile_slice(x, (128,), (t,))
    count = src_tile.shape[0]

    write = inputs.next_write()[:count,]
    cbd.mem_copy(write, src_tile)

    read = inputs.next_read()[:count,]
    cbd.mem_copy(cbd.tile_slice(out, (128,), (t,)), read)
```

第0次迭代写入、读取第一块缓冲区，第1次使用第二块，第2次重新使用第一块。`next_write()`和`next_read()`确定本轮使用哪块缓冲区，实际搬运由`mem_copy`执行。加入计算后，也通过取得的Tensor访问同一块数据。

<figure class="guide-diagram guide-diagram--asc" tabindex="0" aria-label="本例前三次迭代分别写入和读取第一块、第二块、第一块缓冲区">

![depth为2时，本例读写操作依次选取第一块、第二块，再回到第一块缓冲区。](../../../figures/ring-buffer-iteration.svg)

<figcaption>本例前三次迭代的缓冲区选择，蓝色表示本轮使用的缓冲区</figcaption>
</figure>

Buffer和RingBuffer可以在同一个核函数中配合使用。例如，索引表或临时结果可以保存在Buffer分配的缓冲区中，循环处理的输入数据可以由RingBuffer管理。结合预取和计算安排使用多块缓冲区的方法，见[片上存储复用与流水](../../advanced/onchip-memory.md)。

<span id="torch-interop-s7"></span>

<span id="非整除长度-显式绑定实际view"></span>

## 处理RingBuffer尾块

本例将1000个元素按每块128个划分为8块。前7块各有128个元素，最后一块剩104个，此时`count=104`。

::: info 尾块的读写范围

`next_write()`和`next_read()`返回的Tensor形状均为`(128,)`，与创建RingBuffer时声明的形状一致。处理最后一块时，代码分别取前104个元素：

| 代码 | 作用 |
| --- | --- |
| `write = inputs.next_write()[:count,]` | 取缓冲区的前104个位置，接收输入尾块的数据 |
| `read = inputs.next_read()[:count,]` | 读取缓冲区中的这104个元素，写回输出Tensor |

:::


缓冲区的读写顺序确定后，搬运、计算和重复使用之间的依赖由框架按自动同步规则处理，具体说明见[缓冲区自动同步](../memory-model.md)。
