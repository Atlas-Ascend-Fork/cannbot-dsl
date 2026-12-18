# 缓冲区自动同步

分块复制数据时，每块数据先从GM搬入UB，再从UB写回GM。搬入和搬出由不同的搬运单元执行。搬出当前数据块时，搬入单元可能已经开始处理下一块数据。

## 自动同步原理

如果两个数据块共用同一块UB缓冲区，下一次搬入必须等当前数据块读完，避免覆盖仍在使用的数据。若下一次搬入使用另一块空闲的缓冲区，两次搬运就可以并行。

对于`Buffer`或`RingBuffer`管理的片上缓冲区，CANNBot-DSL默认根据搬运与计算的读写关系自动插入同步，保证以下两种访问顺序。

- **写完后再读**。写入方完成本次写入后，读取方才能使用这批数据。
- **读完后再覆盖**。所有读取方都读完这批数据后，写入方才能复用这块缓冲区。

## 复制示例中的读写顺序

用一个Block将输入`x`复制到输出`out`。两者都是包含1000个`float32`元素的GM Tensor。每次最多搬运128个元素，所有数据块共用一块UB缓冲区。

```python
import cannbotdsl as cbd


@cbd.kernel
def copy_blocks(x, out):
    buf = cbd.Buffer(cbd.MemLoc.UB, x.dtype, cbd.make_layout((128,)))
    for t in range(cbd.ceil_div(x.shape[0], 128)):
        src = cbd.tile_slice(x, (128,), (t,))
        dst = cbd.tile_slice(out, (128,), (t,))
        active = buf[:src.shape[0],]

        # 先将本块数据搬入 UB，再从同一区域搬出。
        cbd.mem_copy(active, src)
        cbd.mem_copy(dst, active)
```

`active`是本轮使用的UB区域。最后一轮只有104个元素，`active`也只取前104个位置。框架为这块缓冲区处理两处依赖。

| 需要等待的操作 | 等待条件 |
| --- | --- |
| 本轮搬出 | 本轮搬入已将数据写入`active` |
| 下一轮搬入 | 本轮搬出已读完`active` |

> [!NOTE]说明
> `x`和`out`位于GM。两次`mem_copy`通过UB中的`active`传递数据，框架自动处理它们之间的同步。

## 搬运与计算的依赖

在搬入和搬出之间加入矢量计算后，输入和结果可以分别存放在不同的UB缓冲区。以矢量加法为例，矢量函数（VF）从输入缓冲区读取两个加数，将计算结果写入输出缓冲区。

![矢量加法中输入搬入、计算和结果搬出对UB缓冲区的读写依赖](./figures/buffer-dependencies.svg)

| 缓冲区 | 何时可以读取 | 何时可以复用 |
| --- | --- | --- |
| 输入缓冲区 | 输入搬入完成后，VF可以读取 | VF读完输入后，可以搬入下一块输入 |
| 输出缓冲区 | VF写完结果后，可以搬出 | 结果搬出完成后，VF可以写入下一块结果 |

框架分别处理这两块缓冲区的依赖。搬入下一块输入只需等VF读完当前输入，无需等结果搬出。

## RingBuffer轮转时的同步

将复制示例中的单块UB缓冲区换成包含两块缓冲区的[RingBuffer](./data-organization/ring-buffer.md)。每轮仍然先搬入、再搬出。下表对比前三轮搬入时需要等待的搬出操作。

| 循环序号`t` | 使用一块缓冲区 | 使用两块缓冲区 |
| --- | --- | --- |
| 0 | 首次写入缓冲区0 | 首次写入缓冲区0 |
| 1 | 等第0轮搬出读完缓冲区0 | 写入缓冲区1，无需等第0轮搬出 |
| 2 | 等第1轮搬出读完缓冲区0 | 等第0轮搬出读完缓冲区0 |

第1轮搬入和第0轮搬出访问不同的缓冲区，可以并行执行。每一轮内，搬出仍须等本轮搬入完成。

### 同一缓冲区的多次读取与复用

将同一块输入复制到两个输出时，每轮只调用一次`next_read()`，两次搬出共用本轮的`current`。如果第二次搬出前再次调用`next_read()`，就会选中另一块缓冲区。

下面的核函数仍由一个Block执行，`out_a`和`out_b`是两个独立的GM Tensor，形状和类型均与`x`相同。

```python
import cannbotdsl as cbd


@cbd.kernel
def copy_to_two_outputs(x, out_a, out_b):
    inputs = cbd.RingBuffer(
        cbd.MemLoc.UB, x.dtype, cbd.make_layout((128,)), depth=2
    )
    for t in range(cbd.ceil_div(x.shape[0], 128)):
        src = cbd.tile_slice(x, (128,), (t,))
        count = src.shape[0]
        write = inputs.next_write()[:count,]
        cbd.mem_copy(write, src)

        # 只调用一次 next_read，两次搬出读取同一个 Tensor。
        current = inputs.next_read()[:count,]
        cbd.mem_copy(cbd.tile_slice(out_a, (128,), (t,)), current)
        cbd.mem_copy(cbd.tile_slice(out_b, (128,), (t,)), current)
```

![两次搬出都读完current后，下一次搬入才能覆盖这块缓冲区](./figures/buffer-multiple-readers.svg)

以缓冲区0为例，第0轮的两次搬出都读完`current`后，第2轮的搬入才能覆盖这块缓冲区。框架会自动保证这个顺序。

## 自动同步的适用范围

使用`Buffer`或`RingBuffer`管理片上缓冲区时，CANNBot-DSL默认根据读写依赖自动插入同步指令。下表以核内和核间的数据传递为例，说明何时需要手动同步。

| 同步范围 | 自动同步示例 | 手动同步示例 |
| --- | --- | --- |
| 核内同步 | 搬运与计算通过框架管理的同一块片上缓冲区传递数据，见[搬运与计算的依赖](#搬运与计算的依赖) | 同一核内的不同流水通过GM工作区传递数据，需进行[多流水同步](../advanced/onchip-memory.md#多流水同步) |
| 核间同步 | 同一Block内配对的AIC与AIV通过框架管理的UB或L1传递数据，见[在计算阶段之间传递数据](./cube-and-mix.md#在计算阶段之间传递数据) | 不同核通过GM工作区传递数据，详见[通过GM工作空间传递数据](../advanced/synchronization.md#通过gm工作空间传递数据) |

> [!CAUTION]注意
>
> 除通过GM工作区传递数据外，以下常见场景也需要手动同步。
>
> - **手动指定的缓冲区地址重叠**。[手动划分片上内存](../advanced/onchip-memory.md#手动划分片上内存)时，若不同缓冲区的地址范围重叠，需自行保证重叠区域的读写顺序。例如，在同一AIV上，MTE3从这段UB搬出数据，MTE2随后向这段UB搬入新数据，需通过[多流水同步](../advanced/onchip-memory.md#多流水同步)让MTE2等待MTE3读完。
> - **读取特殊寄存器**。读取其他执行单元更新的特殊寄存器前，需等待更新完成，见[get_squeeze_status调用示例](../../../api/simd/execution/special-registers/get-squeeze-status.md#调用示例)。
> - **同一流水的写后写依赖**。同一流水连续写入重叠区域，两次都不读取原值。若要保留后一次写入的结果，需在两次写入之间进行[单流水同步](../advanced/onchip-memory.md#单流水同步)。
> - **VF内部的访存依赖**。同一VF内的矢量指令访问重叠的UB区域时，若寄存器依赖无法保证所需的读写或写写顺序，需按[矢量访存的同步要求](./vector/compute.md#数据依赖与同步)使用`vmem_bar`。

各场景支持的接口见[如何选择核内同步方式](../../../api/simd/execution/synchronization/intra-core/overview.md#如何选择核内同步方式)和[如何选择核间同步方式](../../../api/simd/execution/synchronization/inter-core-sync-overview.md#如何选择核间同步方式)。
