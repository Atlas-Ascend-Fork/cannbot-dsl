# 核间同步与数据共享

多个核各自处理独立的数据块时，无需为这些数据块进行核间同步。一个核需要读取其他核写入的数据时，读取前要等待写入完成。如果还要覆盖同一块缓冲区，写入前要等待所有读取方读完。

同一 Block 内配对的 AIC 与 AIV 通过[框架管理的 UB 或 L1](../model/cube-and-mix.md#在计算阶段之间传递数据)传递数据时，框架会自动处理这两类依赖。通过 GM 传递中间结果时，开发者需要显式同步。

| 同步需求 | 选择方式 |
| --- | --- |
| 指定哪些核完成写入后，哪些核才能开始读取 | 使用 [BlockSync](#使用-blocksync-进行核间同步)，由写入方发送通知，读取方等待通知 |
| 多轮复用共享缓冲区，需要分别记录每块缓冲区何时可读、何时可再次写入 | 使用 [GroupSync](#按轮次复用共享缓冲区)，按轮次统计每块缓冲区的写入和读取完成次数 |

## 通过GM工作空间传递数据

Host 侧按中间结果的形状和类型[分配工作空间](../compilation/torch-interop.md#准备输出与工作空间)。多个 Block 分别写入不同区域，读取方等相关写入全部完成后，再读取这些结果。下图以归约为例。

![各 Block 分别写入 GM 工作空间，负责归约的 Block 等待所有相关写入完成后再读取](../../figures/workspace-handoff.svg)

### 使用 BlockSync 进行核间同步

下面用两个 AIV 交换数据，说明如何在写入和读取之间插入同步。输入 `x`、工作空间 `workspace` 和输出 `out` 均为形状 `(2, 128)` 的 `float32` GM Tensor。启动两个 Block，每个核先将自己负责的一行写入 `workspace`，再读取另一个核写入的行。

两个核都要等待对方写完，因此选择 `all_vec_to_vec`。在写入 GM 的 MTE3 上调用 `arrive` 发送通知，在读回数据的 MTE2 上调用 `wait` 等待通知。

```python
import cannbotdsl as cbd


@cbd.kernel
def exchange_rows(x, workspace, out):
    i = cbd.get_block_idx()
    row = (1, 128)
    buf = cbd.Buffer(cbd.MemLoc.UB, x.dtype, cbd.make_layout(row))
    ready = cbd.BlockSync("all_vec_to_vec", flag_id=0)

    # 每个核将自己负责的一行写入 GM，MTE3 写完后发出通知。
    cbd.mem_copy(buf, cbd.tile_slice(x, row, (i, 0)))
    cbd.mem_copy(cbd.tile_slice(workspace, row, (i, 0)), buf)
    ready.arrive(cbd.PIPE.MTE3)

    # 两个核都写完后，MTE2 才能读取另一个核写入的行。
    ready.wait(cbd.PIPE.MTE2)
    cbd.mem_copy(buf, cbd.tile_slice(workspace, row, (1 - i, 0)))
    cbd.mem_copy(cbd.tile_slice(out, row, (i, 0)), buf)
```

两个核都发出通知后，各自的 MTE2 才能从 `workspace` 读回数据。最终 `out` 的两行与 `x` 的两行顺序相反。完整示例见 [BlockSync](../../../api/simd/execution/synchronization/block-sync.md#调用示例)。

> [!NOTE]说明
> 本例中，`buf` 是每个核独立使用的 UB 缓冲区，框架自动处理它的读写依赖。两个核通过 GM 中的 `workspace` 交换数据，这部分依赖由 `BlockSync` 保证。

### 同步范围与标记

`scenario` 指定同步范围和通知方向。`block_` 表示在同一 Block 内同步，`all_` 表示跨 Block 同步。选择时需要确定读取方使用了哪些核写入的数据。

| 读取方需要的数据 | `scenario` 示例 |
| --- | --- |
| 每个 AIV 需要所有 AIV 的结果 | `all_vec_to_vec` |
| 每个 AIC 需要所有 AIC 的结果 | `all_cube_to_cube` |
| AIC 需要同一 Block 内两个 AIV 的结果 | `block_vec_to_cube` |
| AIC 只需要同一 Block 内指定 AIV 的结果 | `block_vec0_to_cube` 或 `block_vec1_to_cube` |
| 每个 AIC 需要本次启动的全部 AIV 的结果 | `all_vec_to_cube` |
| 各 AIV 需要同一 Block 内 AIC 的结果 | `block_cube_to_vec` |

框架根据 `scenario` 在相应的核上执行通知和等待。全部场景及其对应的硬件同步模式见 [BlockSync](../../../api/simd/execution/synchronization/block-sync.md#选择同步场景)。

> [!CAUTION]参与核与通知编号
> 跨 Block 同步要求参与核能同时驻留。即使某个参与核没有分到数据，也要执行相应的通知或等待。收发双方使用相同的 `flag_id`，取值范围为 0～15。如果两组同步同时使用同一组接收端计数器，须分配不同的编号。

### 合并多个Block的结果

多个Block计算同一归约结果时，可以采用两种组织方式：

| 方式 | 数据如何组织 | 需要处理的依赖 |
| --- | --- | --- |
| 分别保存部分和，再合并 | 每个Block写入工作空间中不同的位置，后续阶段读取并归约 | 读取前等待所有相关写入完成 |
| 原子更新同一结果 | 在支持的类型与路径上，将各Block的部分和累加到共同位置 | 初始化结果，等待所有Block完成更新后再读取 |

Stream-K使用前一种方式保留FP32部分和，再执行归约。选择原子操作时需考虑支持的数据类型、访问范围和竞争开销。如果同一核函数中的某个核需要读取最终结果，还需通过核间同步等待所有参与核完成累加。

## 按轮次复用共享缓冲区

如果下一轮还要写入同一块 GM 缓冲区，写入方需要知道上一轮的读取是否完成。使用 `BlockSync` 时，可以在读完后用另一个 `flag_id` 反向通知写入方。

当多个核交替读写几块共享缓冲区时，也可以使用 [GroupSync](../../../api/simd/execution/synchronization/group-sync.md)。写入方和读取方分别在每轮访问前后调用同步接口，框架按缓冲区统计已完成的写入和读取次数。

例如，一个核写入、另一个核读取，两块缓冲区交替使用。第 0 轮使用缓冲区 0，第 1 轮使用缓冲区 1。第 2 轮再次写入缓冲区 0 时，写入方需要等第 0 轮读取完成，无需等第 1 轮读完。

| 参与方 | 访问前 | 访问后 |
| --- | --- | --- |
| 写入方 | `acquire` 等待本轮使用的缓冲区可写 | 确认数据已写完且读取方可见后，调用 `commit` |
| 读取方 | `wait` 等待本轮的写入全部完成 | 确认读取完成后，调用 `release` |

创建 `GroupSync` 时，用 `depth` 指定缓冲区数量，用 `producers` 和 `consumers` 分别指定每轮需要调用 `commit` 和 `release` 的总次数。上例每轮写入和读取各一次，对应 `depth=2`、`producers=1`、`consumers=1`。

> [!NOTE]说明
> 在前面交换两行数据的示例中，`workspace` 存放两个核传递的数据。传给 `GroupSync` 的 `workspace` 专门保存同步计数器，需要单独分配并清零。完整代码见 [GroupSync 调用示例](../../../api/simd/execution/synchronization/group-sync.md#调用示例)。

## 通过SSBUF传递标量

在 Mix 算子中，同一 Block 内的 AIC 和 AIV 可以通过[SSBUF](../../../api/simd/data-structures/tensor-types/tensor/overview.md#存储位置)传递少量标量。例如，AIV计算出有效元素数并写入共享位置，AIC读取该位置后据此安排后续计算。如果每个 Block 只需写入一次，可通过子核编号指定一个 AIV 写入。在两类核之间传递数据块的方法见[Cube与Vector混合计算](../model/cube-and-mix.md)。

## 标量GM访问与缓存控制

Scalar对GM的读写可能经过本核数据缓存。多个核共享数据时，通知或等待操作与缓存写回、失效承担不同职责；建立执行顺序并不自动说明另一个核已经能够观察到最新缓存内容。

| 接口 | 作用 |
| --- | --- |
| [dcci_single](../../../api/simd/execution/cache/dcci-single.md) | 维护指定GM地址所在的缓存行 |
| [dcci_entire_out](../../../api/simd/execution/cache/dcci-entire-out.md) | 按接口规定写回并失效本核相关缓存内容 |
| [dcci_entire_atomic](../../../api/simd/execution/cache/dcci-entire-atomic.md) | 维护标量原子访问涉及的缓存内容 |
| [dci](../../../api/simd/execution/cache/dci.md) | 使本核数据缓存失效 |

缓存接口的写回、失效及数据丢弃行为不同，必须根据API要求选择，不能互相替代。DMA搬运和标量访问的数据路径也不同，详见[缓存控制概述](../../../api/simd/execution/cache/overview.md)。

### 选择缓存维护或直读直写

框架不为Scalar直接读写GM自动插入缓存维护。各核使用自己的DCache，跨核共享数据时，应按访问路径建立缓存可见性和执行顺序。

两类处理方式：

| 方式 | 接口 | 适用 |
| --- | --- | --- |
| 按需清理 / 失效缓存行 | [dcci_single](../../../api/simd/execution/cache/dcci-single.md)、[dcci_entire_out](../../../api/simd/execution/cache/dcci-entire-out.md)、[dcci_entire_atomic](../../../api/simd/execution/cache/dcci-entire-atomic.md)、[dci](../../../api/simd/execution/cache/dci.md) | 地址可控、需要保留Cache收益 |
| 绕过DCache直读直写 | [`load_bypass`](../../../api/simd/compute/scalar/load-bypass.md)、[`vec_store_bypass`](../../../api/simd/compute/scalar/vec-store-bypass.md)、[`cube_store_bypass`](../../../api/simd/compute/scalar/cube-store-bypass.md) | 多核操作的GM地址无法对齐到Cache Line |

> [!CAUTION]共享缓存行的写入
> 多个核经DCache写入同一缓存行的不同部分时，整行回写会互相覆盖。应避免这种写入划分，或按接口要求使用绕过DCache的写入方式。缓存维护不能代替核间完成同步。

## 检查核间依赖

1. 核对各核写入的区域，确认工作空间足以保存全部部分结果。
2. 核对参与通知和等待的核，确保每条执行路径都完成所需的同步。
3. 通过Scalar读写共享GM时，检查写回与失效的范围，确保读取方能取得最新值。

同一核内不同流水之间的同步见[多流水同步](./onchip-memory.md#多流水同步)。同一 VF 内矢量访存的同步要求见[数据依赖与同步](../model/vector/compute.md#数据依赖与同步)。Host提交多个设备任务时，见[执行流与结果读取](../compilation/torch-interop.md#执行流与结果读取)。
