# 缓冲区自动同步

前面的分块搬运示例反复使用同一块UB缓冲区：先写入一块输入，再将其中的数据写回GM。读取前需要等写入完成，下一次覆盖前也需要等上一次读取完成。本节从这些读写关系出发，说明CANNBot-DSL如何生成同步，以及加入计算、使用RingBuffer后如何复用缓冲区。

<span id="谁跟谁同步"></span>
<span id="五类场景按复杂度递增"></span>
<span id="场景-1核内搬运与计算框架自动"></span>
<span id="数据依赖"></span>
<span id="自动同步与存储复用"></span>
<span id="使用mem-copy搬运数据"></span>

## 复制示例中的读写顺序

以下为单Block复制核函数的片段。`x`和`out`是GM中的输入、输出Tensor，均包含1000个`float32`元素。核函数为每个数据块重复使用同一块UB缓冲区：

```python
import cannbotdsl as cbd

buffer = cbd.Buffer(cbd.MemLoc.UB, x.dtype, cbd.make_layout((128,)))
for t in range(cbd.ceil_div(x.shape[0], 128)):
    src = cbd.tile_slice(x, (128,), (t,))
    dst = cbd.tile_slice(out, (128,), (t,))
    active = buffer[:src.shape[0],]
    cbd.mem_copy(active, src)
    cbd.mem_copy(dst, active)
```

两次`mem_copy`访问同一块UB存储，但方向不同：第一次写入`active`，第二次读取`active`。循环进入下一轮时，又会向这块存储写入新数据。因此需要保证：

| 依赖 | 需要保证的顺序 |
| --- | --- |
| 本轮搬入 → 本轮搬出 | 输入已写入UB，才能从UB读取并写回输出 |
| 本轮搬出 → 下一轮搬入 | 旧数据已从UB读完，才能向同一区域写入下一块数据 |

CANNBot-DSL根据`active`对应的缓冲区及实际读写生成这些同步。因此开发者只需要通过Tensor指定每次访问的区域，并在程序中安排数据块的处理顺序即可。

## 搬运与计算的依赖

<span id="hardware-model-s4"></span>
<span id="synchronization-s1"></span>

加入计算后，同样需要根据输入和结果所在的缓冲区建立依赖。以SIMD矢量加法为例，两个输入先搬入UB，矢量函数读取输入并将结果写入输出缓冲区，最后再将结果搬回GM。

<figure class="guide-diagram guide-diagram--asc" tabindex="0" aria-label="输入搬入完成后计算，计算结果写入UB后搬出，输入和输出缓冲区分别在使用结束后复用">

![输入搬入、矢量计算、结果搬出之间依次建立数据依赖；输入缓冲区在计算读完后可复用，输出缓冲区在搬出读完后可复用。](./figures/buffer-dependencies.svg)

<figcaption>矢量加法中的缓冲区依赖</figcaption>
</figure>

| 缓冲区 | 读取前等待什么 | 再次写入前等待什么 |
| --- | --- | --- |
| 输入缓冲区 | 本块输入已搬入 | 本块计算已读完输入 |
| 输出缓冲区 | 本块计算已写入结果 | 本块结果已搬出 |

程序按搬入、计算、搬出的顺序访问Tensor，DSL框架据此生成缓冲区依赖所需的同步。

::: info 自动同步的范围
本节说明搬运、计算阶段和缓冲区复用之间的依赖。同一个矢量函数（VF）内部，对重叠UB区域的读写还需要遵循寄存器访存的顺序要求，具体见[数据依赖与同步](./vector/compute.md#数据依赖与同步)。
:::

<span id="缓冲区轮转与复用"></span>

## RingBuffer轮转时的同步

<span id="synchronization-s2"></span>

下面的单Block核函数片段将384个`float32`元素从GM输入`x`复制到同样形状和类型的输出`out`，每次处理128个元素。RingBuffer包含两块UB缓冲区：

```python
inputs = cbd.RingBuffer(
    cbd.MemLoc.UB, x.dtype, cbd.make_layout((128,)), depth=2
)
for t in range(3):
    src = cbd.tile_slice(x, (128,), (t,))
    dst = cbd.tile_slice(out, (128,), (t,))
    write = inputs.next_write()
    cbd.mem_copy(write, src)
    read = inputs.next_read()
    cbd.mem_copy(dst, read)
```

每轮各调用一次`next_write()`和`next_read()`，两者按相同顺序取得当前缓冲区。实际数据读写由两次`mem_copy`完成，框架为这些访问生成同步：

| 循环序号`t` | 本轮使用的缓冲区 | 自动同步保证的顺序 |
| --- | --- | --- |
| 0 | 第一块 | 第0块输入搬入完成后，才能从UB读取并搬出 |
| 1 | 第二块 | 第1块输入搬入完成后，才能从UB读取并搬出 |
| 2 | 第一块 | 第0块数据已从UB读完，才能写入第2块输入；搬入完成后，才能读取并搬出 |

::: info 本例的自动同步

- **读取前**：等待本轮写入完成。
- **覆盖前**：等待上一轮读取完成。

RingBuffer提供多块可轮转的缓冲区，DSL框架根据各块缓冲区的实际读写建立这些依赖。

:::

### 同一缓冲区的多次读取与复用

如果同一个输入块需要复制到两个输出，可以保存本轮取得的Tensor，并将它用于两次搬运。保留上例的搬入代码，将读取和写回部分改为下面的片段。`out_a`和`out_b`是两个独立的GM输出，形状和类型均与`x`相同：

```python
current = inputs.next_read()
cbd.mem_copy(cbd.tile_slice(out_a, (128,), (t,)), current)
cbd.mem_copy(cbd.tile_slice(out_b, (128,), (t,)), current)
```

两次`mem_copy`读取同一个`current`，将这块UB数据分别写入两个输出。框架据此建立同步关系：搬入完成后才允许读取，两个搬出操作都读完UB后，才允许下一块输入覆盖这块缓冲区。

<figure class="guide-diagram guide-diagram--asc" tabindex="0" aria-label="同一块UB数据被两次搬运读取，框架保证两次读取完成后才能再次覆盖">

![本块数据搬入current后，两次搬运分别读取current并写入out_a和out_b；两个读取都完成后，这块缓冲区才能写入新数据。](./figures/buffer-multiple-readers.svg)

<figcaption>同一块缓冲区的多次读取与再次写入；连线表示读写依赖</figcaption>
</figure>

保存`current`使两个操作访问同一次选取的缓冲区，框架根据这两次实际读取确定复用前需要等待哪些访问完成。

::: warning 自动同步的范围
本章介绍同一Kernel内、由框架管理的缓冲区读写依赖。不同Block通过GM交换数据时，需建立相应的核间同步，具体用法见[核间同步与数据共享](../advanced/synchronization.md)。
:::
