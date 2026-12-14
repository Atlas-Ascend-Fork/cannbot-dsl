# 关键特性说明

[BlockSync](./block-sync.md) 的 `scenario` 参数指定哪些核发送通知、哪些核等待通知。下图以 Ascend 950PR&950DT系列产品上的 Mix 算子为例，展示四种硬件同步模式。本例启动两个 Block，每个 Block 包含一个 AIC 和两个 AIV。图中，Block 0 内的三个核分别标为 AIC0、AIV0-0 和 AIV0-1。

![同步控制模式示意图](../../../figures/3510_sync_control_mode_diagram.svg)

## 核间同步原理

一次核间同步的参与核由 `scenario` 指定，收发双方使用相同的逻辑编号 `flag_id`。以下时序图中，接收核对应的计数器初值均为 0。

1. 发送核调用 `arrive(pipe)`。指定流水的前序操作完成后，该核发出通知。
2. 当前场景指定的发送核都发出本轮通知后，各接收核对应的计数器加 1。
3. 接收核调用 `wait(pipe)`。计数器为 0 时，指定流水的后续指令被阻塞。计数器大于 0 时，计数器减 1，后续指令继续执行。

完整示例见 [BlockSync](./block-sync.md#调用示例)、[BlockSync.arrive](./block-sync-arrive.md#调用示例) 和 [BlockSync.wait](./block-sync-wait.md#调用示例)。

## AIC 或 AIV 全核同步（模式 0）

当各 Block 需要读取其他 Block 的计算结果时，所有参与的同类核先完成各自的写入，再开始读取。

| 场景 | 本例中的发送核 | 本例中的接收核 |
| --- | --- | --- |
| `all_cube_to_cube` | 两个 AIC 各通知一次 | 两个 AIC 各等待一次 |
| `all_vec_to_vec` | 四个 AIV 各通知一次 | 四个 AIV 各等待一次 |

图中使用 `all_cube_to_cube`。各 AIC 在 FIXPIPE 完成写回后发送通知，Scalar 等待所有 AIC 写完。AIC0 先到达等待位置。此时 AIC1 尚未完成写回，AIC0 的计数仍为 0。AIC1 也发出通知后，两个 AIC 的计数分别变为 1。各自执行一次等待后，计数回到 0。

![模式0：多AI Core中AIC全核同步](../../../figures/inter_core_aic_all_sync.svg)

## 同一 Block 内两个 AIV 同步（模式 1）

使用 `block_vec_to_vec` 时，同一 Block 内的两个 AIV 各发送一次通知、各等待一次。两个 AIV 都发出通知后，各自指定的流水才能继续执行。

每个 AIV 在 MTE2 搬入完成后发送通知，Scalar 等待同组的两个 AIV 都完成搬入。AIV0-0 先完成搬入。AIV0-1 也发出通知后，两者的计数分别加 1，两个 AIV 就可以继续执行。Block 1 的进度不影响 Block 0。

![模式1：单个AI Core中AIV全核同步](../../../figures/single_core_aiv_all_sync.svg)

## 同一 Block 内 AIC 与全部 AIV 同步（模式 2）

模式 2 支持两个通知方向。AIC 可以通知同一 Block 内的两个 AIV，也可以等待这两个 AIV 都发出通知。

| 场景 | 发送核 | 接收核 |
| --- | --- | --- |
| `block_cube_to_vec` | AIC 通知一次 | 两个 AIV 各等待一次 |
| `block_vec_to_cube` | 两个 AIV 各通知一次 | AIC 等待一次 |

图中使用 `block_vec_to_cube`。每个 AIV 在 MTE2 搬入完成后发送通知，同组 AIC 的 Scalar 等待两个 AIV。AIV0-1 已通知，AIV0-0 还在搬入数据，AIC0 的计数仍为 0。直到 AIV0-0 也发出通知，AIC0 的计数才变为 1，Scalar 可以继续执行。

![模式2：单个AI Core中AIC与AIV全核同步（AIV进行arrive）](../../../figures/single_core_aic_aiv_sync_aiv_arrive.svg)

## 同一 Block 内 AIC 与单个 AIV 同步（模式 4）

模式 4 的每次同步只涉及一个 AIC 和同一 Block 内的一个 AIV。使用 `vec0` 或 `vec1` 指定参与同步的 AIV。

| 场景 | 发送核 | 接收核 |
| --- | --- | --- |
| `block_cube_to_vec0` | AIC 通知一次 | AIV0 等待一次 |
| `block_cube_to_vec1` | AIC 通知一次 | AIV1 等待一次 |
| `block_vec0_to_cube` | AIV0 通知一次 | AIC 等待一次 |
| `block_vec1_to_cube` | AIV1 通知一次 | AIC 等待一次 |

如果 AIC 需要分别等待 AIV0 和 AIV1，可创建两个 `BlockSync` 对象，分别指定 `block_vec0_to_cube` 和 `block_vec1_to_cube`。AIC 对每个对象调用一次 `wait`，共两次。

图中使用 `block_vec1_to_cube`。只有 AIV1 在 MTE2 完成搬入后发送通知，同组 AIC 的 Scalar 只等待 AIV1。AIV0-1 发出通知后，AIC0 即可继续执行，无需等待 AIV0-0。双方使用同一个 `flag_id=0`。框架根据 `vec1` 自动将 AIC 侧的硬件编号映射为 16，AIV0-1 侧仍使用编号 0。

![模式4：单个AI Core中AIC与单个AIV同步（AIV进行arrive）](../../../figures/single_ai_core_aic_single_aiv_sync.svg)
