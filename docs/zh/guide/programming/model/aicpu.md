# AI CPU编程基础

AI CPU位于Device侧，可以直接读写全局内存（GM），执行标量运算和条件判断。当后续计算取决于设备上的数据时，可以由AI CPU先处理这些数据，再由AI Core执行矢量或矩阵计算。

## AI CPU与AI Core的分工

下图展示 Host 如何启动任务，以及 AI CPU 与 AI Core 如何通过设备内存传递数据。

![AI CPU和AI Core位于Device侧，访问设备存储，分别承担任务规划与密集计算。](./figures/aicpu-execution-model.svg)

例如，一批输入序列的实际长度保存在GM中。Host提交任务，AI CPU读取各序列的长度，计算每条序列需要多少个数据块，并将结果写回GM。AI Core读取这些结果，处理分配给自己的数据块。

## AI CPU核函数

使用 `@cbd.aicpu.aicpu_kernel` 定义 AI CPU 核函数，在参数类中声明 GM 输入、GM 输出和启动时传入的标量。

| 参数声明 | 用途 |
| --- | --- |
| `cbd.aicpu.gm_in(dtype)` | 从GM读取指定元素类型的输入，例如各条序列的实际长度 |
| `cbd.aicpu.gm_out(dtype)` | 将结果写入调用方分配的GM存储，例如每条序列的数据块数 |
| 标量类型，如 `cbd.dtypes.int64` | 启动时按值传入，例如序列数、每块处理的行数 |

> [!NOTE]说明
> 核函数通过输出参数交付计算结果。返回值表示执行状态，`return 0` 表示正常结束。
