# 核间同步与数据共享

<span id="核间同步与缓存控制"></span>

多个核共同计算一个结果时，每个核可以先将自己的部分结果写入 GM，再由后续阶段读取并合并。设计这种协作时，应明确谁写入、谁读取，以及读取方如何确认写入已经完成。

<span id="synchronization-s0"></span>

<span id="场景-2核内跨流水与-vf-内的-ub-重叠"></span>

<span id="比-_sync_pipe-更细的一档跨-pipe-notify-wait"></span>

<span id="缓冲区复用"></span>
<span id="速查"></span>

## 通过GM工作空间交接数据

<figure class="guide-diagram guide-diagram--asc" tabindex="0" aria-label="先写入GM工作空间，经核间同步后再读取归约。">

![先写入GM工作空间，经核间同步后再读取归约。](../../figures/workspace-handoff.svg)

<figcaption>通过工作空间归约部分结果</figcaption>
</figure>

每个核写入工作空间中的不同区域。负责归约的核在相关写入全部完成后，读取各区域的部分结果。Host 侧按照中间结果的形状和类型[分配工作空间](../compilation/torch-interop.md#准备输出与工作空间)。

### 通知与等待 {#核间协作}

公开的核间通知、等待和全局同步接口见[核间同步](../../../api/execution/synchronization/resource-management/index.md)。通知与等待的对象、编号、参与核及调用次序应符合对应API要求。不能让部分参与核因分支或提前结束而跳过必要操作。

以多个AIC分别向GM工作空间写入部分结果为例。如果每个AIC随后都要读取全部结果，需要让所有参与的AIC完成写入后再进入读取阶段。[cube_sync_block_arrive](../../../api/execution/synchronization/resource-management/cube-sync-block-arrive.md)和[cube_sync_block_wait](../../../api/execution/synchronization/resource-management/cube-sync-block-wait.md)的`mode=0`用于这一组间同步，参与核须满足同时驻留要求。默认的`mode=2`用于同一组内的AIC与AIV。配对操作应使用相同的模式和`flag_id`，标记编号取0至15。

如果部分结果通过标量指令写入缓存，还需按数据访问路径处理缓存写回与失效，见下文“标量GM访问与缓存控制”。

<span id="多个block共享gm工作空间"></span>

### 合并多个Block的结果

多个Block计算同一归约结果时，可以采用两种组织方式：

| 方式 | 数据如何组织 | 需要处理的依赖 |
| --- | --- | --- |
| 分别保存部分和，再合并 | 每个Block写入工作空间中不同的位置，后续阶段读取并归约 | 读取前等待所有相关写入完成 |
| 原子更新同一结果 | 在支持的类型与路径上，将各Block的部分和累加到共同位置 | 初始化结果，等待所有 Block 完成更新后再读取 |

Stream-K使用前一种方式保留FP32部分和，再执行归约。原子操作适合的范围、类型和竞争开销需结合算法选择；原子更新某个地址不等于建立所有核之间的完成屏障。

<span id="synchronization-s4"></span>

### 同步范围与标记

| 模式 | 范围 | 接口 |
| --- | --- | --- |
| 0 | 全部AIC之间，或全部AIV之间 | `cube_sync_block_*`、`vec_sync_block_*` |
| 1 | 同一组内两个AIV之间 | `vec_sync_block_*` |
| 2 | 同一组内AIC与全部AIV之间 | `cube_sync_block_*`与`vec_sync_block_*`配对 |
| 4 | 同一组内AIC与单个AIV之间 | `cube_sync_intra_*`、`vec_sync_intra_*` |

`*_sync_block_arrive`与`*_sync_block_wait`默认使用模式2；需要同类核之间的全体同步时，显式指定`mode=0`。通知与等待使用相同模式和标记编号，`flag_id`范围为0至15。

`global_sync_all()`默认使用标记0、1、2。与其他显式同步同时使用时，应避免执行期间的标记冲突。模式的含义与参与核要求见[系统同步能力概述](../../../api/execution/synchronization/resource-management/system-sync-overview.md)。

::: warning 注意
**`sync_intra` 的计数器有上限**

每个`sync_intra`计数器最多累计15次尚未匹配等待的通知。显式通知与等待使用的同步ID不能与框架管理Buffer、RingBuffer时分配的ID冲突。

AIC需要分别通知或等待两个AIV时，对`b`和`b + 16`分别调用对应接口；需要与组内全部AIV同步时，使用模式2。
:::

`*_arrive`发出通知，`*_wait`等待对应通知；配对操作需由相应计算核执行。

<span id="synchronization-s11"></span>

<span id="synchronization-s7"></span>

## 按轮次复用共享缓冲区 {#groupsync}

当一组核反复写入中间结果、另一组核逐轮读取时，可以使用 [GroupSync](../../../api/execution/synchronization/resource-management/group-sync.md) 协调缓冲区的复用。初始化时在GM中为同步状态准备已清零的工作区，并指定每轮的生产者和消费者贡献次数。

例如，生产者先用 `acquire` 取得本轮可写的位置，写完本块数据后用 `commit` 提交。消费者通过 `wait` 等到本轮数据就绪，读完后调用 `release`。只有相应消费者都完成了这一轮，生产者才能安全地复用同一位置。同步工作区记录轮次和状态，算子的中间结果存放在双方约定的数据缓冲区。

## 通过SSBUF传递标量

在混合核中，同一组内的AIC和AIV可以通过[SSBUF](../../../api/data-structures/tensor/properties/memloc.md)交接少量标量。例如，AIV计算出有效元素数并写入共享位置，AIC读取该位置后据此安排后续计算。读写语句应明确在哪一侧执行。若组内有两个AIV且仅需一个写入者，还要按子核编号指定写入的AIV。完整数据块的交接见[Cube与Vector混合计算](../model/cube-and-mix.md)。

## 标量GM访问与缓存控制

Scalar对GM的读写可能经过本核数据缓存。多个核共享数据时，通知或等待操作与缓存写回、失效承担不同职责；建立执行顺序并不自动说明另一个核已经能够观察到最新缓存内容。

| 接口 | 作用 |
| --- | --- |
| [dcci_single](../../../api/execution/synchronization/cache/dcci-single.md) | 维护指定GM地址所在的缓存行 |
| [dcci_entire_out](../../../api/execution/synchronization/cache/dcci-entire-out.md) | 按接口规定写回并失效本核相关缓存内容 |
| [dcci_entire_atomic](../../../api/execution/synchronization/cache/dcci-entire-atomic.md) | 维护标量原子访问涉及的缓存内容 |
| [dci](../../../api/execution/synchronization/cache/dci.md) | 使本核数据缓存失效 |

缓存接口的写回、失效及数据丢弃行为不同，必须根据API要求选择，不能互相替代。DMA搬运和标量访问的数据路径也不同，详见[缓存控制概述](../../../api/execution/synchronization/cache/overview.md)。

<span id="synchronization-s6"></span>

### 选择缓存维护或直读直写

框架不为Scalar直接读写GM自动插入缓存维护。各核使用自己的DCache，跨核共享数据时，应按访问路径建立缓存可见性和执行顺序。

两类处理方式：

| 方式 | 接口 | 适用 |
| --- | --- | --- |
| 按需清理 / 失效Cache行 | [`dcci_single`](../../../api/execution/synchronization/cache/dcci-single.md)、[`dcci_entire_out`](../../../api/execution/synchronization/cache/dcci-entire-out.md)、[`dcci_entire_atomic`](../../../api/execution/synchronization/cache/dcci-entire-atomic.md)、[`dci`](../../../api/execution/synchronization/cache/dci.md) | 地址可控、需要保留Cache收益 |
| 绕过DCache直读直写 | [`load_bypass`](../../../api/compute/scalar/scalar_load/load-bypass.md)、[`vec_store_bypass`](../../../api/compute/scalar/scalar_store/vec-store-bypass.md)、[`cube_store_bypass`](../../../api/compute/scalar/scalar_store/cube-store-bypass.md) | 多核操作的GM地址无法对齐到Cache Line |

::: warning 共享缓存行的写入
多个核经DCache写入同一缓存行的不同部分时，整行回写会互相覆盖。应避免这种写入划分，或按接口要求使用绕过DCache的写入方式。缓存维护不能代替核间完成同步。
:::

## 检查核间依赖

1. 核对各核写入的区域，确认工作空间足以保存全部部分结果。
2. 核对参与通知和等待的核，确保每条执行路径都完成所需的同步。
3. 通过 Scalar 读写共享 GM 时，检查写回与失效的范围，确保读取方能取得最新值。

<span id="synchronization-s8"></span>

<span id="synchronization-s9"></span>

<span id="按协作范围选择方法"></span>

<span id="synchronization-s10"></span>

<span id="synchronization-s3"></span>

<span id="需要显式顺序控制的访问"></span>
<span id="流水事件的通知与等待"></span>
<span id="矩阵乘相关的顺序要求"></span>
<span id="执行流中的任务顺序"></span>

核内两条流水访问同一地址时，见[流水事件的通知与等待](./onchip-memory.md#流水事件的通知与等待)。同一 VF 内访问重叠的 UB 地址时，按访存顺序使用 [vmem_bar](../../../api/compute/vector/reg_sync/vmem-bar.md)。Host 提交多个设备任务时，见[执行流与结果读取](../compilation/torch-interop.md#执行流与结果读取)。
