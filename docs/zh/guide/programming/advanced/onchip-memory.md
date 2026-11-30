# 片上存储复用与流水

<span id="存储复用与流水优化"></span>

<span id="onchip-memory-s0"></span>

在一个核内分块计算时，下一块输入可以在当前块计算期间提前搬入。要让搬运与计算重叠，需要为同时使用的数据保留足够的片上空间，并安排各块的读写顺序。

以分块计算矢量加法为例，每个Block可以复用同一组UB（Unified Buffer）缓冲区处理多个数据块。若要在计算当前块的同时搬入下一块，两个输入数据块需要分别存放。可以使用深度为2的RingBuffer为它们分配缓冲区。

<span id="常用写法"></span>

## 核算存储占用 {#存储容量计算}

<span id="onchip-memory-s1"></span>

缓冲区深度与分块大小一起决定存储占用。两个输入和一个输出各保留两块128元素的`float32`缓冲区时，数据共占`3 × 2 × 128 × 4 = 3072`字节。还需计入计算期间同时使用的中间数据、缩放因子、对齐和补齐。

::: info UB容量
在3510架构上，每个Vector核的UB物理容量为256KiB，`get_mem_size("ub")`返回253952字节（248KiB），可作为分块预算的参考。规划实际使用量时，需要计入用户缓冲区、启用诊断功能所需的预留空间，以及SIMD与SIMT混合使用时的数据缓存等占用。
:::

容量查询及矩阵在 L1、L0 中的分块方法见[核内分块与存储容量](../model/tiling-capacity.md)。

<span id="buffer与ringbuffer的选择"></span>
<span id="onchip-memory-s2"></span>
<span id="onchip-memory-s3"></span>
<span id="onchip-memory-s4"></span>
<span id="心智模型"></span>

<span id="流水计算示例"></span>
<span id="onchip-memory-s9"></span>
<span id="onchip-memory-s10"></span>

## 安排缓冲区与预取

Buffer保存一块数据，RingBuffer管理可循环复用的多块缓冲区。基本声明和读写方式见[Tensor与缓冲区](../model/data-organization/tensor-and-buffers.md)及[使用RingBuffer复用缓冲区](../model/data-organization/ring-buffer.md)。本节在此基础上安排预取和计算。

<span id="hardware-model-s10"></span>

### 双缓冲：depth=2与预取

假设同一个Block按顺序处理A、B、C三块输入。深度为2的输入RingBuffer可以同时容纳相邻两块。先搬入A，随后按下表安排搬运与计算。

| 阶段 | 搬入输入块 | 计算 |
| --- | --- | --- |
| 预取 | 调用 `next_write()` 取得第一块缓冲区，搬入A | — |
| 处理A | 调用 `next_write()` 取得第二块缓冲区，搬入B | 调用 `next_read()` 取得A，计算A |
| 处理B | 第一次使用的缓冲区轮转回来，搬入C | 调用 `next_read()` 取得B，计算B |
| 处理C | — | 调用 `next_read()` 取得C，计算C |

框架根据缓冲区的读写依赖安排同步。搬入C之前，需要等计算读完A。搬入B与计算A使用不同缓冲区，可以重叠执行。

<figure class="guide-diagram guide-diagram--asc" tabindex="0" aria-label="串行处理与双缓冲处理三个数据块的时间线">

![串行处理时逐块搬运再计算；双缓冲处理时搬运下一块与计算当前块重叠。](../../figures/double-buffer-timeline.svg)

<figcaption>三个数据块的执行顺序示意。为便于比较，图中搬运和计算阶段按等长绘制。</figcaption>
</figure>

在忽略资源冲突的理想模型中，串行耗时约为`N × (T搬运 + T计算)`，双缓冲进入稳态后每块耗时约为`max(T搬运, T计算)`，完整执行还包括启动与收尾开销。实际效果需通过性能分析确认。

### 多级流水：depth=4

多级流水中，GM到L1、L1到L0的搬运与计算可能同时处理不同数据块。增加`depth`可以保留更多尚在使用的数据块，缓冲区数量应覆盖从预取到计算结束之间仍需保留的数据。

当搬运已达到带宽上限时，增加缓冲区深度不会提高搬运吞吐量。`matmul`样例根据L1容量在2和4之间选择深度：

```python
self.l1_buffer_num = (
    self.DB_SIZE                      # 2
    if (a_l1_4buf + b_l1_4buf + bias_4buf) > self.L1_SIZE
    else self.BASIC_L1_BUFFER_NUM     # 4
)
...
l1_a = RingBuffer(
    MemLoc.L1,
    t.a_dtype,
    make_layout((t.base_m, t.k_l1)),
    depth=t.l1_buffer_num,
)
```

::: info 缓冲区深度与执行顺序
缓冲区深度需覆盖仍在使用的数据块。预取、主循环和收尾处理决定复用顺序，`depth`本身不调整指令顺序。Cube与Vector之间的数据传递见[Cube与Vector混合计算](../model/cube-and-mix.md)。
:::

### 尾块的计算与写回

搬运范围、计算范围和写回范围需要结合算法与计算接口确定。例如：

- 逐元素加法按尾块的实际长度搬入数据，通过掩码控制有效元素的计算，再按实际长度写回。
- 在按行量化时，按有效行数搬入数据，按预设的缓冲区行数计算，最后只将有效行写回。

按完整块计算时，需要保证额外处理的元素不影响有效结果。若这些元素会参与有效结果的归约或乘加，应按算法要求设置填充值。例如，解包FP4权重前可先将尾块中无效的分形区域清零，再执行解包和矩阵计算。

## 从片上存储划分缓冲区

基础示例通过Buffer或RingBuffer声明所需存储，由框架安排地址。融合算子需要精确安排缓冲区位置或跨阶段复用同一区域时，也可以先划分片上存储，再建立Buffer和RingBuffer。

下面的核函数片段以3510架构的UB为例，安排两块输入缓冲区和一块临时缓冲区。每块保存128个`float32`元素，占512字节：

```python
import cannbotdsl as cbd

ub_space = cbd.UB.view(256 * 1024)
layout = cbd.make_layout((128,))

input0 = cbd.from_tensor(ub_space, cbd.dtypes.float32, layout, offset=0)
input1 = cbd.from_tensor(ub_space, cbd.dtypes.float32, layout, offset=512)
temporary = cbd.from_tensor(ub_space, cbd.dtypes.float32, layout, offset=1024)

inputs = cbd.make_ring_buffer((input0, input1))
temp = cbd.make_buffer(temporary)
```

`UB.view`取得整个UB空间的字节视图，参数为该架构的UB物理容量。[from_tensor](../../../api/data-structures/tensor/from_tensor.md)按指定的字节偏移、元素类型和布局创建Tensor视图。本例中的三个区域依次占用前1536字节，起始地址均满足UB的32字节对齐要求。

<figure class="guide-diagram guide-diagram--asc" tabindex="0" aria-label="UB中的三个512字节区域分别组成深度为2的输入RingBuffer和一块临时缓冲区">

![UB前两个512字节区域组成inputs RingBuffer，第三个512字节区域绑定为临时Tensor temp；它们使用各自已有的存储。](../../figures/onchip-buffer-regions.svg)

<figcaption>划分UB区域并建立缓冲区；连线表示存储对应关系</figcaption>
</figure>

- [make_ring_buffer](../../../api/data-structures/storage/ring-buffer/make_ring_buffer.md)将`input0`和`input1`组织为深度为2的RingBuffer，后续通过`next_write()`和`next_read()`取得Tensor。
- [make_buffer](../../../api/data-structures/storage/buffer/make_buffer.md)将`temporary`绑定为一块缓冲区，返回的`temp`用于后续计算。

这两个接口复用已经划定的存储。采用这类手动划分方式时，各区域的地址、容量和复用顺序由开发者安排。

::: info 存储范围与复用
传入的Tensor需满足对应接口的静态布局要求，且访问范围位于所属存储空间内。本例三个区域互不重叠；需要跨阶段覆盖同一区域时，必须先完成前一阶段对它的读写。
:::

### 跨阶段复用存储

两个计算阶段不同时使用数据时，可以让它们占用同一片存储。例如，阶段A将UB中的中间结果搬到GM，阶段B随后用这片UB接收另一组输入。

| 阶段 | 对同一片UB的访问 | 开始访问的条件 |
| --- | --- | --- |
| 阶段A | 搬出操作读取中间结果 | 结果计算已完成 |
| 阶段B | 搬入操作写入新的输入 | 阶段A的搬出操作已读完UB |

同一Buffer或RingBuffer的持续读写由框架依据缓冲区依赖处理。若两个阶段分别为同一地址建立不同的缓冲区，应明确建立阶段间的依赖，再启用后一个缓冲区。使用流水事件通知与等待建立顺序的方法，见[流水事件的通知与等待](#流水事件的通知与等待)。

::: warning 存储复用
完成计算不代表该区域已结束使用。例如，结果仍在搬出时，搬出单元还会读取UB；后续阶段须等这次读取完成，才能覆盖相同地址。
:::

<span id="onchip-memory-s6"></span>
<span id="在搬出时完成类型转换与relu"></span>

### `onchip_rewind`：声明资源分配边界

自动分配场景下，一个大算子可以分成多个阶段。`onchip_rewind()`为后续Buffer、RingBuffer声明重新安排地址和编号。需要复用此前的存储区域时，先完成前一阶段对该区域的全部访问：

```python
from cannbotdsl import onchip_rewind

# 阶段 1 的自动 Buffer / RingBuffer ...
onchip_rewind()                      # 默认 reset_sync_id=True
# 阶段 2 从新的分配边界开始
```

签名是 `onchip_rewind(reset_sync_id=True)`。`reset_sync_id=True`同时从头分配后续使用的同步计数器编号；传入`False`时，保留此前的同步计数器编号分配位置：

```python
onchip_rewind(reset_sync_id=False)
```

::: warning 注意
调用`onchip_rewind()`不会等待此前的设备操作完成，也不会改变RingBuffer当前的读写位置。重新使用某段存储前，必须保证此前对它的读取和写入已完成。含手动存储空间视图的Kernel不能调用此接口。
:::

<span id="流水中的搬运配置"></span>

## 保存流水中的任务参数

<span id="onchip-memory-s5"></span>

数据块的搬运与使用位于不同循环迭代时，还需保留这个块对应的任务编号等标量参数。可使用[Array](../../../api/data-structures/array/Array.md)保存这些值，数组下标与RingBuffer的读写位置分别由程序维护。

- 数组长度应覆盖仍在使用的任务参数，第一次读取前先写入对应位置。
- 预取、主循环和收尾使用一致的任务编号规则，避免把新任务的参数用于旧数据块。
- Array保存标量参数，不代替数据同步；使用范围与读写要求见相应API。

<span id="默认搬运方式"></span>
<span id="数据搬运与随路处理"></span>

## 配合流水选择搬运方式

流水安排需要与数据路径一致。普通GM→UB搬运、GM→L1格式转换和L1→L0操作数准备使用的执行单元不同，调整预取顺序时应按实际读写检查依赖。

格式转换、类型转换和ReLU可在支持的路径上随搬运完成。矩阵搬运的源、目的布局对照与代码在[矩阵数据搬运](../model/matrix/matrix-data-movement.md)中介绍。多维非连续搬运需要NDDMA时，用`copy_options(engine="nddma")`显式选择；逻辑填充使用源Tensor的`pad`表达，参数范围见[mem_copy](../../../api/data-movement/mem-copy.md)。

## UB bank冲突

<span id="onchip-memory-s7"></span>

多条指令在同一周期访问 UB 时，缓冲区所在的 bank 会影响读写能否并行。3510 的地址分布、冲突条件和缓冲区调整示例见[避免 UB 的 bank 冲突](./ub-bank-conflict.md)。

## 调整物理布局

分形数据可以通过`physical_layout`调整相邻分形的存储间距。下面以L1中的NZ缓冲区为例，说明如何在N1方向增加间距；是否改善访问性能需针对对应存储和搬运路径验证：

```python
padded = RingBuffer(
    MemLoc.L1,
    dtypes.float16,
    make_layout((64, 128)),
    depth=2,
    physical_layout=make_layout(
        (8, 4, 16, 16), stride=(1056, 256, 16, 1)
    ),
)
```

::: warning 注意
**物理布局与数据内容**

本例增大了 L1 中相邻分形的间距。分配缓冲区时需计入这部分空间；需要填充零值时，应显式写入。
:::

## 核内流水的显式同步

使用同一 Buffer 或 RingBuffer 搬运和计算时，框架根据实际读写处理缓冲区依赖。手动安排两条流水先后访问同一地址时，可以用事件指定等待位置。例如，将 L0C 中的结果搬出到 GM 后，再从同一地址搬入 L1。

### 流水事件的通知与等待

```python
from cannbotdsl import PIPE
from cannbotdsl.ops.sync import cube_sync_notify, cube_sync_wait

# 在 FIXPIPE 写完 GM 后通知 MTE2
cube_sync_notify(PIPE.FIXPIPE, PIPE.MTE2, event_id=0)
# MTE2 等待同一事件，再从 GM 搬入 L1
cube_sync_wait(PIPE.FIXPIPE, PIPE.MTE2, event_id=0)
```

通知与等待都按生产流水、消费流水、事件编号的顺序传参。事件编号应与同时使用的其他同步资源错开。仅需等待指定流水上的前序操作完成时，可使用相应核型的 `cube_sync_pipe` 或 `vec_sync_pipe`。

::: warning 同一缓冲区的连续写入
同一缓冲区上的两次 MTE2 写入需要按特定顺序覆盖时，应按核型使用 `cube_sync_pipe(PIPE.MTE2)` 或 `vec_sync_pipe(PIPE.MTE2)` 确认前一次写入已完成。
:::

<span id="gm协作-workspace"></span>
<span id="onchip-memory-s8"></span>
<span id="workspace就是一个普通torch张量"></span>
<span id="五条规矩"></span>
<span id="什么时候用workspace-什么时候用原子累加"></span>
<span id="gm工作空间与多核协作"></span>
<span id="工作空间分配"></span>
<span id="工作空间使用要求"></span>
<span id="建立工作空间的核间依赖"></span>
<span id="工作空间与原子累加的选择"></span>

多个核通过 GM 工作空间交换部分和时，按[核间同步与数据共享](./synchronization.md#通过gm工作空间交接数据)组织写入、等待与归约。
