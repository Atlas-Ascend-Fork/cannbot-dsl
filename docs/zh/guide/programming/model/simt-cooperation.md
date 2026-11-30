# 线程协作与同步

SIMT线程可以独立处理数据，也可以合作完成一个结果。线程协作需要区分数据范围：Warp内可以交换寄存器值，线程块内可以通过UB共享数据，不同线程块之间则需要使用GM及相应协议。

<span id="线程协作"></span>
<span id="与外层自动同步的关系"></span>

## 选择协作方式

| 场景 | 使用方式 | 解决的问题 |
| --- | --- | --- |
| Warp内交换局部值或归约 | `simt.shfl*`、`simt.reduce_*` | 将多个Lane的值合并或传给其他Lane |
| 同一Block共享一批UB数据 | `simt.syncthreads()` | 等待全块到达同步点后继续访问 |
| 写数据后发布完成信息 | `simt.threadfence_block()`、`simt.threadfence()` | 约束调用线程的内存访问顺序和可见范围 |
| 多线程更新同一个位置 | `simt.atomic_*` | 保证一次读改写更新不可分割 |

::: info 说明
Buffer、RingBuffer的自动同步处理搬运与计算区域之间的依赖。同一个SIMT区域内部，线程需要读取其他线程写入的数据时，仍需通过本节的Warp操作或线程同步表达依赖。
:::

## Warp内数据交换与归约

Warp包含32个线程，Lane编号为0～31。交换操作把某个Lane的局部值提供给其他Lane；归约操作将参与Lane的数值求和、求最大值或最小值。

例如，`simt.shfl(value, 0)`将同组Lane 0的`value`传给组内线程。组宽`width`用于划分Warp内部的交换分组，默认32；它不是线程块的总线程数。

下面用一个完整Warp对32个`int32`元素求和，输出`dst`包含1个`int32`元素：

```python
import cannbotdsl as cbd

@cbd.kernel
def sum_warp(src: cbd.Tensor, dst: cbd.Tensor):
    with cbd.vf(mode="simt"):
        i = cbd.simt.thread_idx()[0]
        total = cbd.simt.reduce_add(src[i])
        if cbd.simt.lane_idx() == 0:
            dst[0] = total

@cbd.host
def run_sum(src: cbd.Tensor, dst: cbd.Tensor):
    sum_warp[cbd.dim3(1), cbd.dim3(32)](src, dst)
```

输入全为1时，32个Lane各提供一个1，归约结果为32，由Lane 0写入`dst[0]`。所有参与线程均执行归约，写出条件放在归约之后。

::: warning 注意
Warp操作只作用于对应Warp及分组，不能直接当作整个Block的归约。参与线程、组宽和数值类型需满足对应接口要求；更多交换、投票及归约方式见[Warp操作](../../../api/simt/warp/index.md)。
:::

## 线程块内同步

线程通过UB交换数据时，先写入各自负责的位置，再通过`simt.syncthreads()`等待全块完成这一阶段，之后读取其他线程产生的数据。

以下`source`、`output`是各含32个`float32`元素的GM Tensor，`shared`为外层Kernel准备的32元素UB Tensor：

```python
with cbd.vf(mode="simt", thread=32):
    i = cbd.simt.thread_idx()[0]
    shared[i] = source[i]
    cbd.simt.syncthreads()
    output[i] = shared[(i + 1) % 32]
```

线程0读取线程1写入的值，线程31读取线程0写入的值。屏障保证这些读取发生在全块写入阶段结束之后。

<figure class="guide-diagram guide-diagram--asc" tabindex="0" aria-label="线程块内的写入、屏障与后续读取">

![线程块内的写入、屏障与后续读取](./figures/simt-block-barrier.svg)

<figcaption>线程块内的写入、屏障与后续读取</figcaption>
</figure>

::: warning 注意
同一线程块的所有线程必须到达同一个屏障。不能将屏障只放在部分线程进入的分支中，也不能用该屏障等待其他线程块。
:::

### 合并多个Warp的部分结果

当一个Block有128个线程时，包含4个Warp。可以先让各Warp计算部分和，再通过UB把4个部分和交给第一个Warp合并。这是将Warp操作扩展到Block范围的一种常见组织方式。

<figure class="guide-diagram guide-diagram--asc" tabindex="0" aria-label="4个Warp分别求和，经共享UB和线程块屏障合并结果">

![4个Warp分别求和，经共享UB和线程块屏障合并结果](./figures/simt-block-reduction.svg)

<figcaption>4个Warp分别求和，经共享UB和线程块屏障合并结果</figcaption>
</figure>

下面的`src`包含128个`int32`元素，`dst`包含1个`int32`元素：

```python
@cbd.kernel
def sum_block(src: cbd.Tensor, dst: cbd.Tensor):
    partials = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.int32, cbd.make_layout((4,)))
    with cbd.vf(mode="simt", thread=128):
        tid = cbd.simt.thread_idx()[0]
        lane = cbd.simt.lane_idx()
        partial = cbd.simt.reduce_add(src[tid])
        if lane == 0:
            partials[tid // 32] = partial
        cbd.simt.syncthreads()
        if tid < 32:
            value = cbd.dtypes.int32(0)
            if tid < 4:
                value = partials[tid]
            total = cbd.simt.reduce_add(value)
            if lane == 0:
                dst[0] = total

@cbd.host
def run_block_sum(src: cbd.Tensor, dst: cbd.Tensor):
    sum_block[1](src, dst)
```

输入全为1时，每个Warp的部分和为32，4个部分和写入`partials[0:4]`。128个线程都到达屏障后，第一个Warp读取这4个值，其余Lane提供0，再归约得到128。

::: info 说明
这次数据交接发生在同一SIMT区域内部，因此代码显式调用线程块屏障。框架不会因为`partials`由Buffer分配，就自动在两次Warp归约之间插入该屏障。
:::

## 内存访问顺序

屏障用于等待线程到达；内存栅栏用于约束调用线程的访问顺序。以“先写结果、再发布完成标志”为例，接收方观察到完成标志后才读取结果，需要写入方、通知方式和读取方共同保证数据可见性。

| 接口 | 作用范围与用途 |
| --- | --- |
| `simt.threadfence_block()` | 在当前线程块范围内约束调用线程的内存访问顺序 |
| `simt.threadfence()` | 用于更大范围的数据发布，例如不同Block通过GM交接 |

栅栏不等待其他线程到达，也不替代完成通知。通过GM交接时还需处理缓存读取方式，完整的写入、通知与读取示例见[threadfence](../../../api/simt/synchronization/threadfence.md#调用示例)。

::: warning 注意
跨Block协作不能只依赖Block编号或线程块屏障。需要明确任务调度、完成通知及缓存可见性；核间数据交接的进一步说明见[核间同步与数据共享](../advanced/synchronization.md)。
:::

## 并发更新与原子操作

多个线程对同一位置分别执行“读值、加一、写回”，可能读取同一个旧值，再互相覆盖结果。原子操作将一次读改写作为不可分割的更新。

例如，`counter`是预先置0、包含一个`int32`元素的GM Tensor，32个线程各增加1：

```python
with cbd.vf(mode="simt", thread=32):
    cbd.simt.atomic_add(counter.ptr(0), 1)
```

任务完成后，`counter[0]`为32。原子操作保证每次更新不丢失，但不规定线程更新的先后顺序，也不表示其他线程到达同步点。

Scatter类算子中，不同输入索引可能指向同一个输出位置。需要累加这些更新时，可以采用原子加法；若算法为每个输出位置指定唯一处理线程，则可由该线程依次处理相关输入，避免多个线程并发写入。

::: info 说明
原子操作与按输出分工是两种算法组织方式，应结合更新规则、数据类型及性能选择。框架不会把普通Tensor赋值自动改成原子更新；接口要求见[atomic_add](../../../api/simt/atomic/atomic-add.md)。
:::
