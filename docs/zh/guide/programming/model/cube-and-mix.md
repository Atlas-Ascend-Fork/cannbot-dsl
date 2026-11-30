<span id="重叠搬运与计算"></span>

# Cube与Vector混合计算

矩阵乘的结果需要继续做激活、归约或量化时，可以在同一Kernel中组合Cube计算和Vector计算。本节介绍两类计算核的任务编号、数据传递和执行依赖。阅读前应掌握[矩阵计算](./matrix/matrix-compute.md)与[矢量计算](./vector/compute.md)。

<span id="hardware-model-s8"></span>

## Block与子核

混合核按逻辑Block组织Cube与Vector的协作。组内计算核使用相同的Block编号，Vector核通过子核编号区分各自的工作。下面以一个Cube核配合两个Vector核的1∶2配置为例。

| 执行资源 | 主要计算 | 任务编号 |
| --- | --- | --- |
| Cube核（AIC） | 矩阵乘加 | Block编号 |
| Vector核（AIV0、AIV1） | 逐元素、归约、量化等矢量计算 | Block编号与子核编号 |

例如，以下表达式为各Vector核连续编号：

```python
aiv_index = cbd.get_block_idx() * cbd.get_subblock_dim() + cbd.get_subblock_id()
```

在1∶2配置下，Block 1的两个Vector核分别取得编号2和3。它们可以据此分别处理同一矩阵块的上半部分和下半部分。

纯Cube核函数和纯Vector核函数分别使用各自的计算核；混合核的资源比例及启动配置见[Kernel启动配置](../../../api/language/launch.md)。

<span id="cube-and-mix-s4"></span>
<span id="synchronization-s5"></span>

## 在计算阶段之间传递数据

<span id="配合结果搬出的unitflag"></span>

Cube 将矩阵计算结果写入 L0C。使用 UnitFlag 时，Fixpipe 可以在 Cube 计算后续结果块的同时，将已完成的结果块从 L0C 搬出。

后续 Vector 计算从 UB 读取这些结果。Vector 生成的数据也可以通过支持的路径搬入 L1，供后续 Cube 计算使用。

| 方式 | 用途 | 需要确定的内容 |
| --- | --- | --- |
| 片上传递 | 将矩阵块交给后续矢量计算，或将矢量结果交给矩阵计算 | 数据块形状、分区方式、存储格式与缓冲区复用顺序 |
| GM工作空间 | 保存多核产生的中间结果，或使前后阶段采用不同的任务分配 | 各核写入区域、后续读取范围与阶段间同步 |

使用Buffer、RingBuffer管理片上数据时，框架根据受支持的实际Tensor访问关系推导依赖。多个Block通过普通GM工作空间协作时，需按算法建立核间同步。

::: info 数据块与分区
多个Vector核共同处理Cube结果时，需要明确各自的数据区域，并使搬运与后续计算使用一致的划分。例如，可以让不同Vector核处理结果矩阵的不同行块。
:::

## 使用RingBuffer组织片上数据

RingBuffer保存连续处理的数据块，计算阶段使用`next_write()`与`next_read()`取得本次读写的Tensor。声明的形状、数据类型与物理布局需满足前后阶段的访问要求。

Tensor的分区由[partition](../../../api/data-structures/tensor/partition.md)描述，实际数据搬运由[mem_copy](../../../api/data-movement/mem-copy.md)完成。Cube生成矩阵结果后，Vector可以取得自己负责的区域，继续进行矢量计算。

程序通过Tensor表达实际读写，框架据此处理支持的缓冲区依赖，详见[缓冲区自动同步](./memory-model.md)。

## 使用GM工作空间连接阶段

融合Kernel也可以将中间数据保存在GM中。例如，多个Vector核写入量化结果后，Cube核再按矩阵计算所需的分块读取这些数据。前后阶段不必采用完全相同的任务划分。

各 Vector 核写入不同的数据区域。Cube 核等相关写入完成后再读取结果。复用这块工作空间前，还需等待此前的读取完成。对应的核间通知与等待在[核间同步与数据共享](../advanced/synchronization.md)中介绍。

## 组织阶段与数据交接

<figure class="guide-diagram guide-diagram--asc">

![Cube在L0C产生结果，两个Vector核分别接收各自的行块到UB并继续计算。](../../figures/cube-vector-stage-handoff.svg)

<figcaption>一个逻辑Block内的Cube与Vector数据交接示意</figcaption>
</figure>

例如，一个结果块有32行，每个Vector核处理16行。声明与该分区匹配的UB缓冲区，并让后续计算继续使用实际接收数据的Tensor。例如，Vector可分别量化各自负责的16行。

::: info 说明
开发者确定两侧处理的区域及各阶段顺序；框架依据受管理缓冲区的实际访问，生成支持的数据依赖。分区本身不完成计算，也不代替多个Block通过普通GM交换数据时的同步。
:::

使用多块缓冲区安排预取时，进一步检查容量和读写轮转，具体方法见[片上存储复用与流水](../advanced/onchip-memory.md)。

<span id="cube-and-mix-s5"></span>

## 验证混合计算

- 检查各阶段的逻辑形状、物理布局和分区范围是否匹配。
- 验证参与计算的各核之间的数据划分，包含尾块和部分核没有有效数据的情况。
- 使用GM工作空间时，检查写入、读取及存储复用之间的核间依赖。
- 结合性能分析确认预取和计算是否实际重叠。

<span id="cube-and-mix-s6"></span>

多个计算阶段的通用设计方法见[融合算子设计](../advanced/fusion-design.md)。
