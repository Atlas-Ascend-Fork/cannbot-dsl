# 关键特性说明

[BlockSync](./block-sync.md)的`scenario`参数指定哪些核发送通知、哪些核等待通知。下图以Ascend 950PR&950DT系列产品上的Mix算子为例，展示四种硬件同步模式。本例启动两个Block，每个Block包含一个AIC和两个AIV。图中，Block 0内的三个核分别标为AIC0、AIV0-0和AIV0-1。

![同步控制模式示意图](../../../figures/3510_sync_control_mode_diagram.svg)

## 核间同步原理

一次核间同步的参与核由`scenario`指定，收发双方使用相同的逻辑编号`flag_id`。以下时序图中，接收核对应的计数器初值均为0。

1. 发送核调用`arrive(pipe)`。指定流水的前序操作完成后，该核发出通知。
2. 当前场景指定的发送核都发出本轮通知后，各接收核对应的计数器加1。
3. 接收核调用`wait(pipe)`。计数器为0时，指定流水的后续指令被阻塞。计数器大于0时，计数器减1，后续指令继续执行。

完整示例见[BlockSync](./block-sync.md#调用示例)、[BlockSync.arrive](./block-sync-arrive.md#调用示例)和[BlockSync.wait](./block-sync-wait.md#调用示例)。

## AIC或AIV全核同步（模式0）

当各Block需要读取其他Block的计算结果时，所有参与的同类核先完成各自的写入，再开始读取。

| 场景 | 本例中的发送核 | 本例中的接收核 |
| --- | --- | --- |
| `all_cube_to_cube` | 两个AIC各通知一次 | 两个AIC各等待一次 |
| `all_vec_to_vec` | 四个AIV各通知一次 | 四个AIV各等待一次 |

图中使用`all_cube_to_cube`。各AIC在FIXPIPE完成写回后发送通知，Scalar等待所有AIC写完。AIC0先到达等待位置。此时AIC1尚未完成写回，AIC0的计数仍为0。AIC1也发出通知后，两个AIC的计数分别变为1。各自执行一次等待后，计数回到0。

![模式0：多AI Core中AIC全核同步](../../../figures/inter_core_aic_all_sync.svg)

## 同一Block内两个AIV同步（模式1）

使用`block_vec_to_vec`时，同一Block内的两个AIV各发送一次通知、各等待一次。两个AIV都发出通知后，各自指定的流水才能继续执行。

每个AIV在MTE2搬入完成后发送通知，Scalar等待同组的两个AIV都完成搬入。AIV0-0先完成搬入。AIV0-1也发出通知后，两者的计数分别加1，两个AIV就可以继续执行。Block 1的进度不影响Block 0。

![模式1：单个AI Core中AIV全核同步](../../../figures/single_core_aiv_all_sync.svg)

## 同一Block内AIC与全部AIV同步（模式2）

模式2支持两个通知方向。AIC可以通知同一Block内的两个AIV，也可以等待这两个AIV都发出通知。

| 场景 | 发送核 | 接收核 |
| --- | --- | --- |
| `block_cube_to_vec` | AIC通知一次 | 两个AIV各等待一次 |
| `block_vec_to_cube` | 两个AIV各通知一次 | AIC等待一次 |

图中使用`block_vec_to_cube`。每个AIV在MTE2搬入完成后发送通知，同组AIC的Scalar等待两个AIV。AIV0-1已通知，AIV0-0还在搬入数据，AIC0的计数仍为0。直到AIV0-0也发出通知，AIC0的计数才变为1，Scalar可以继续执行。

![模式2：单个AI Core中AIC与AIV全核同步（AIV进行arrive）](../../../figures/single_core_aic_aiv_sync_aiv_arrive.svg)

## 同一Block内AIC与单个AIV同步（模式4）

模式4的每次同步只涉及一个AIC和同一Block内的一个AIV。使用`vec0`或`vec1`指定参与同步的AIV。

| 场景 | 发送核 | 接收核 |
| --- | --- | --- |
| `block_cube_to_vec0` | AIC通知一次 | AIV0等待一次 |
| `block_cube_to_vec1` | AIC通知一次 | AIV1等待一次 |
| `block_vec0_to_cube` | AIV0通知一次 | AIC等待一次 |
| `block_vec1_to_cube` | AIV1通知一次 | AIC等待一次 |

如果AIC需要分别等待AIV0和AIV1，可创建两个`BlockSync`对象，分别指定`block_vec0_to_cube`和`block_vec1_to_cube`。AIC对每个对象调用一次`wait`，共两次。

图中使用`block_vec1_to_cube`。只有AIV1在MTE2完成搬入后发送通知，同组AIC的Scalar只等待AIV1。AIV0-1发出通知后，AIC0即可继续执行，无需等待AIV0-0。双方使用同一个`flag_id=0`。框架根据`vec1`自动将AIC侧的硬件编号映射为16，AIV0-1侧仍使用编号0。

![模式4：单个AI Core中AIC与单个AIV同步（AIV进行arrive）](../../../figures/single_ai_core_aic_single_aiv_sync.svg)
