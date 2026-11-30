# AI CPU编程基础

AI CPU位于Device侧，可以直接读写全局内存（GM），执行标量运算和条件判断。当后续计算取决于设备上的数据时，可以由AI CPU先处理这些数据，再由AI Core执行矢量或矩阵计算。

<span id="选择ai-cpu任务"></span>
<span id="aicpu-s0"></span>
<span id="与ai-core协同执行"></span>
<span id="组织协作流程"></span>
<span id="aicpu-s8"></span>
<span id="一个完整的分工示例"></span>

<span id="示例-按设备中的边界分配任务"></span>
<span id="示例-根据设备中的长度生成任务范围"></span>
<span id="示例-根据序列长度划分flashattention任务"></span>
<span id="在实际算子中使用任务范围"></span>
<span id="典型场景根据实际长度生成任务区间"></span>

## AI CPU与AI Core的分工

<figure class="guide-diagram guide-diagram--asc" tabindex="0" aria-label="Host提交任务，AI CPU根据设备数据生成任务信息，AI Core读取这些信息执行计算">

![AI CPU和AI Core位于Device侧，访问设备存储，分别承担任务规划与密集计算。](./figures/aicpu-execution-model.svg)

<figcaption>Host、AI CPU与AI Core的分工</figcaption>
</figure>

例如，一批输入序列的实际长度保存在GM中。Host提交任务，AI CPU读取各序列的长度，计算每条序列需要多少个数据块，并将结果写回GM。AI Core读取这些结果，处理分配给自己的数据块。

<span id="核函数定义与参数"></span>
<span id="aicpu-s2"></span>
<span id="aicpu-s3"></span>
<span id="使用装饰器定义核函数"></span>
<span id="aicpu-s4"></span>
<span id="声明标量与gm参数"></span>
<span id="编写计算逻辑"></span>
<span id="ai-cpu写入任务记录"></span>
<span id="aicpu-s6"></span>
<span id="ai-cpu计算并写入任务范围"></span>
<span id="定义核函数与参数"></span>
<span id="传递输出tensor"></span>
<span id="参数如何传到设备"></span>
<span id="ai-core怎么消费调度计划"></span>
<span id="ai-core读取记录并处理数据"></span>
<span id="在host入口中依次提交"></span>
<span id="ai-core读取本核的任务范围"></span>
<span id="aicpu-s11"></span>
<span id="下一步"></span>
<span id="ai-core使用任务信息"></span>

## AI CPU核函数

使用 `@aicpu_kernel` 定义 AI CPU 核函数，在参数类中声明 GM 输入、GM 输出和启动时传入的标量。

| 参数声明 | 用途 |
| --- | --- |
| `gm_in(dtype)` | 从GM读取指定元素类型的输入，例如各条序列的实际长度 |
| `gm_out(dtype)` | 将结果写入调用方分配的GM存储，例如每条序列的数据块数 |
| 标量类型，如 `cbd.dtypes.int64` | 启动时按值传入，例如序列数、每块处理的行数 |

::: info 说明
核函数通过输出参数交付计算结果。返回值表示执行状态，`return 0` 表示正常结束。
:::
