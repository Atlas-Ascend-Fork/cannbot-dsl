# 关键特性说明

本章节配合时序图介绍四种核间同步控制模式各自实现的原理。

下述同步特性均以如下场景配置为例：group配置为1：2（即每个block由1个AIC与2个AIV构成），
kernel启动2个block，即共启动2个AIC和4个AIV。
为便于描述，将2个AIC分别编号为AIC0、AIC1；block 0中的2个AIV分别编号为AIV0-0、AIV0-1，
block 1中的2个AIV分别编号为AIV1-0、AIV1-1。
**各核中与`flag_id`或`sync_id`对应的计数器初始值均为0。**

![同步控制模式示意图](../../../figures/3510_sync_control_mode_diagram.svg)

## 多AI Core中AIC或者AIV全核同步（模式0） {#多-ai-core-中-aic-或者-aiv-全核同步-模式-0}

多AI Core中AIC或者AIV全核同步需要配套使用模式0的`cube_sync_block_arrive`/`cube_sync_block_wait`
（AIC侧）或`vec_sync_block_arrive`/`vec_sync_block_wait`（AIV侧）接口，两侧的`mode`均取`0`。
该场景可细分为两类：

- 2个AI Core中的2个AIC进行全核同步。

    当2个AIC都执行完`cube_sync_block_arrive`时，每个AIC对应`flag_id`的计数器增加1。
    若AIC该`flag_id`的计数器为非0，被`cube_sync_block_wait`所阻塞的指定流水中的指令才会执行下去，
    该`flag_id`的计数器减去1。

    对于每个AIC，`cube_sync_block_arrive`和`cube_sync_block_wait`都必须配对使用。

- 2个AI Core中的4个AIV进行全核同步。

    当4个AIV都执行完`vec_sync_block_arrive`时，每个AIV对应`flag_id`的计数器增加1。
    若AIV该`flag_id`的计数器为非0，被`vec_sync_block_wait`所阻塞的指定流水中的指令才会执行下去，
    该`flag_id`的计数器减去1。

    对于每个AIV，`vec_sync_block_arrive`和`vec_sync_block_wait`都必须配对使用。

以下示例演示2个AI Core中的2个AIC（AIC0、AIC1）进行全核同步，代码片段如下：

```python
from cannbotdsl.ops.sync import PIPE, cube_sync_block_arrive, cube_sync_block_wait


@kernel
def all_aic_sync_kernel(source: Tensor, destination: Tensor):
    # 前序计算与写入……

    # 待前置 PIPE.FIXPIPE 流水任务完成后，通知调度模块。
    cube_sync_block_arrive(PIPE.FIXPIPE, 0, mode=0)
    # 直到所有 AIC 都完成前置 PIPE.FIXPIPE 流水，调度模块更新 flag_id=0 的计数器后，
    # 解除 PIPE.S 流水后续指令的阻塞。
    cube_sync_block_wait(PIPE.S, 0, mode=0)

    # 后续计算与写入……
```

AIC0中在执行`cube_sync_block_wait`后，此时AIC0 `flag_id=0`的计数器为0，
后续`PIPE.S`流水中的指令被阻塞，需要等到2个AIC核均执行完`cube_sync_block_arrive`。

AIC1的`cube_sync_block_arrive`执行完后，此时调度模块感知到2个AIC均已执行完
`cube_sync_block_arrive`，因此所有AIC各自的`flag_id=0`的计数器值增加为1。
AIC0和AIC1检测到各自对应的`flag_id=0`的计数器变为1，都解除`PIPE.S`流水后续指令的阻塞，
继续执行后续指令，并且将计数器值减去1。

![模式0：多AI Core中AIC全核同步](../../../figures/inter_core_aic_all_sync.svg)

## 单个AI Core中AIV全核同步（模式1） {#单个-ai-core-中-aiv-全核同步-模式-1}

该场景需要配套使用模式1的`vec_sync_block_arrive`和`vec_sync_block_wait`接口，
两侧的`mode`均取`1`。

1个AI Core中的2个AIV进行全核同步。当2个AIV全部都执行完`vec_sync_block_arrive`时，
每个AIV对应`flag_id`的计数器增加1。若AIV该`flag_id`的计数器为非0，
被`vec_sync_block_wait`所阻塞的指定流水中的指令才会执行下去，该`flag_id`的计数器减去1。
对于每个AIV，`vec_sync_block_arrive`和`vec_sync_block_wait`都必须配对使用。

> [!CAUTION]注意
> 该模式中，不同AI Core的AIV核之间不会互相影响同步。

以下示例演示block 0中的2个AIV（AIV0-0、AIV0-1）进行全核同步，代码片段如下：

```python
from cannbotdsl.ops.sync import PIPE, vec_sync_block_arrive, vec_sync_block_wait


@kernel
def aiv_subblock_sync_kernel(source: Tensor, destination: Tensor):
    # 前序计算与写入……

    # 待前置 PIPE.MTE2 流水任务完成后，通知调度模块。两个 AIV 都必须执行。
    vec_sync_block_arrive(PIPE.MTE2, 0, mode=1)
    # 直到该 AI Core 中的所有 AIV 都完成前置 PIPE.MTE2 流水，
    # 调度模块更新 flag_id=0 的计数器后，解除 PIPE.S 流水后续指令的阻塞。
    vec_sync_block_wait(PIPE.S, 0, mode=1)

    # 后续计算与写入……
```

AIV0-0中在执行`vec_sync_block_wait`后，此时AIV0-0 `flag_id=0`的计数器为0，
后续`PIPE.S`流水中的指令被阻塞，需要等到2个AIV均执行完`vec_sync_block_arrive`。

AIV0-1的`vec_sync_block_arrive`执行完后，此时调度模块感知到2个AIV均已执行完
`vec_sync_block_arrive`，因此将AIV0-0和AIV0-1各自的`flag_id=0`的计数器值增加为1。
AIV0-0和AIV0-1检测到各自对应的`flag_id=0`的计数器变为1，都解除`PIPE.S`流水后续指令的阻塞，
继续执行后续指令，并且将计数器值减去1。

![模式1：单个AI Core中AIV全核同步](../../../figures/single_core_aiv_all_sync.svg)

## 单个AI Core中AIC与AIV全核同步（模式2） {#单个-ai-core-中-aic-与-aiv-全核同步-模式-2}

单个AI Core中AIC与AIV全核同步需要配套使用模式2的`cube_sync_block_arrive`/`cube_sync_block_wait`
和`vec_sync_block_arrive`/`vec_sync_block_wait`接口，两侧的`mode`均取`2`。
该场景可细分为两类：

- 1个AI Core中的AIC执行`cube_sync_block_arrive`，对应的2个AIV都执行`vec_sync_block_wait`。

    当AIC执行完`cube_sync_block_arrive`时，2个AIV对应`flag_id`的计数器增加1。
    若AIV该`flag_id`的计数器为非0，则解除AIV由`pipe`参数指定的流水后续指令的阻塞，
    后续指令继续发射，该`flag_id`的计数器减去1。

    总计AIC 1次调用`cube_sync_block_arrive`，对应2个AIV各1次`vec_sync_block_wait`才算配对使用。

- 1个AI Core中的2个AIV都执行`vec_sync_block_arrive`，对应的AIC执行`cube_sync_block_wait`。

    当2个AIV全都执行完`vec_sync_block_arrive`时，AIC对应`flag_id`的计数器增加1。
    若AIC该`flag_id`的计数器为非0，则解除AIC由`pipe`参数指定的流水后续指令的阻塞，
    后续指令继续发射，该`flag_id`的计数器减去1。

    总计2个AIV各1次`vec_sync_block_arrive`，对应AIC 1次调用`cube_sync_block_wait`才算配对使用。

以下示例在一个Mix核函数中演示两个方向的同步（AIV发起`vec_sync_block_arrive`），代码片段如下：

```python
from cannbotdsl.ops.sync import (
    PIPE,
    cube_sync_block_arrive,
    cube_sync_block_wait,
    vec_sync_block_arrive,
    vec_sync_block_wait,
)


@kernel
def block_sync_kernel(source: Tensor, destination: Tensor):
    # AIV 侧：前序计算与写入……

    # 每个 AIV 都执行 arrive，AIC 等待。
    vec_sync_block_arrive(PIPE.MTE2, 0, mode=2)
    cube_sync_block_wait(PIPE.S, 0, mode=2)

    # AIC 侧：前序计算与写入……

    # AIC 执行 arrive，每个 AIV 都等待。
    cube_sync_block_arrive(PIPE.MTE2, 1, mode=2)
    vec_sync_block_wait(PIPE.S, 1, mode=2)

    # 后续计算与写入……
```

以block 0中的AIC0与AIV0-0、AIV0-1为例（AIV发起`vec_sync_block_arrive`）：

AIC0中在执行`cube_sync_block_wait`后，此时AIC0 `flag_id=0`的计数器为0，
后续`PIPE.S`流水中的指令被阻塞，需要等到2个AIV均执行完`vec_sync_block_arrive`。

当AIV0-1的`vec_sync_block_arrive`在Vector指令执行完后，前置`PIPE.MTE2`的指令全部完成，
`vec_sync_block_arrive`执行完成，但是此时AIV0-0未执行`vec_sync_block_arrive`。
因此AIC0 `flag_id=0`的计数器还是为0，AIC的`PIPE.S`流水中的指令依然被阻塞。

当AIV0-0的前置指令全部执行完毕后，`vec_sync_block_arrive`生效。此时调度模块感知到2个AIV
均已执行完`vec_sync_block_arrive`，因此将AIC0 `flag_id=0`的计数器值增加为1。
AIC0检测到对应的`flag_id=0`的计数器变为1，则AIC0核解除`PIPE.S`流水后续指令的阻塞，
继续执行后续指令，并且将计数器值减去1。

![模式2：单个AI Core中AIC与AIV全核同步（AIV进行vec_sync_block_arrive）](../../../figures/single_core_aic_aiv_sync_aiv_arrive.svg)


## 单个AI Core中AIC与单个AIV同步（模式4） {#单个-ai-core-中-aic-与单个-aiv-同步-模式-4}

单个AI Core中AIC与单个AIV同步需要配套使用模式4的`cube_sync_intra_arrive`/`cube_sync_intra_wait`
和`vec_sync_intra_arrive`/`vec_sync_intra_wait`接口。该场景可细分为两类：

- 1个AI Core中的AIC执行`cube_sync_intra_arrive`，对应的AIV执行`vec_sync_intra_wait`。

    当AIC执行完`cube_sync_intra_arrive`时，AIV对应`sync_id`的计数器增加1。
    若AIV该`sync_id`的计数器为非0，则解除AIV由`pipe`参数指定的流水的阻塞，
    后续指令继续发射，该`sync_id`的计数器减去1。

    总计AIC 1次调用`cube_sync_intra_arrive`，单个AIV完成一次`vec_sync_intra_wait`才算配对使用。

- 1个AI Core中的1个AIV执行`vec_sync_intra_arrive`，对应的AIC执行`cube_sync_intra_wait`。

    当AIV执行完`vec_sync_intra_arrive`时，AIC对应`sync_id`的计数器增加1。
    若AIC该`sync_id`的计数器为非0，则解除AIC由`pipe`参数指定的流水的阻塞，
    后续指令继续发射，该`sync_id`的计数器减去1。

    总计单个AIV 1次`vec_sync_intra_arrive`，对应AIC 1次调用`cube_sync_intra_wait`才算配对使用。

以下示例演示block 0中的AIV0-1与AIC0进行同步（AIV0-1发起`vec_sync_intra_arrive`），
两个方向合在一起演示，代码片段如下：

```python
from cannbotdsl.ops.sync import (
    PIPE,
    cube_sync_intra_arrive,
    cube_sync_intra_wait,
    vec_sync_intra_arrive,
    vec_sync_intra_wait,
)


@kernel
def intra_sync_kernel(source: Tensor, destination: Tensor):
    # AIV 侧：前序计算与写入……

    # AIV0-1 上的 sync_id 0~15 对应 AIC0 上的 sync_id 16~31。
    vec_sync_intra_arrive(PIPE.MTE2, 0)
    cube_sync_intra_wait(PIPE.S, 0)
    cube_sync_intra_wait(PIPE.S, 16)

    # AIC 侧：前序计算与写入……

    # AIC 分两次发起，分别通知 AIV0 与 AIV1；两个 AIV 都在本地 sync_id 上等待。
    cube_sync_intra_arrive(PIPE.MTE2, 0)
    cube_sync_intra_arrive(PIPE.MTE2, 16)
    vec_sync_intra_wait(PIPE.S, 0)

    # 后续计算与写入……
```

以AIV0-1向AIC0发起`vec_sync_intra_arrive`为例：

AIC0中在执行`cube_sync_intra_wait`后，此时AIC0 `sync_id=16`的计数器为0，
后续由`pipe`参数指定的流水（此处为`PIPE.S`）的指令全部被阻塞，
需要等到1个AIV执行完`vec_sync_intra_arrive`。

- AIV0-0不需要执行`vec_sync_intra_arrive`，也不需要参与本次同步。
- AIV0-1的前置`PIPE.MTE2`指令全部执行完毕后，`vec_sync_intra_arrive`生效。
  此时调度模块感知1个AIV已执行完`vec_sync_intra_arrive`，因此将AIC0 `sync_id=16`
  的计数器值增加为1。AIC0检测到对应的`sync_id=16`的计数器变为1，
  则AIC0核解除由`pipe`参数指定的流水后续指令的阻塞，继续执行后续指令，并且将计数器值减去1。

![模式4：单个AI Core中AIC与单个AIV同步（AIV进行vec_sync_intra_arrive）](../../../figures/single_ai_core_aic_single_aiv_sync.svg)
