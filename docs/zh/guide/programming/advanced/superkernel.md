# SuperKernel与EarlyStart

SuperKernel是一种算子二进制融合技术，将多个已编译的AI Core子核函数组织在同一个任务中执行，减少任务下发和调度间隙。单个算子的计算逻辑仍由其核函数描述。

## 原理与适用场景

多个小算子连续执行时，任务提交与任务之间的等待可能占据较大比例。SuperKernel在图编译阶段对可融合的算子进行组合；是否获得收益，还取决于计算规模、依赖关系和实际调度。

![普通执行分别下发任务A和B，SuperKernel以一次融合任务组织两个子核。](../../figures/superkernel-task-fusion.svg)

> [!NOTE]说明
> 框架生成支持SuperKernel的入口，图后端决定哪些算子实际融合。仅设置算子编译选项，或仅验证计算结果正确，都不能说明此次执行已经形成SuperKernel。

## 算子适配与图融合

沿用[算子入图](./graph-integration.md)中注册的加法算子。先在设备实现`add`中为Host入口`run`开启SuperKernel，再按上一节的方式注册这个实现。

```python
def add(x, y):
    out = torch.empty_like(x)
    run.setOpConfig(
        superkernel={"enabled": True},
        compile={"force_jit": True},
    )
    run(x, y, out)
    return out
```

> [!NOTE]SuperKernel 入口适配
> 开启 SuperKernel 后，CANNBot-DSL 在编译时自动生成 SuperKernel 入口并将其与原核函数绑定，开发者无需手动编写入口函数。
>
> 框架会自动适配核号和核数的获取方式。核函数中仍可使用 `cbd.get_block_idx()` 获取核号，使用 `cbd.get_block_num()` 获取核数。

本例设置 `compile={"force_jit": True}`，跳过预编译二进制产物的查找，优先复用与当前配置匹配的编译缓存，未命中时再在线编译。部署时若要使用已安装的 SuperKernel 预编译产物，将 `force_jit` 设为默认值 `False`。

在模型中连续调用两次已注册的加法。第一个节点计算`x + y`，第二个节点用这个中间结果再加一次`y`。用融合范围标出两个节点，并在图编译时开启融合。

```python
import torch
import torch_npu
import torchair


def model(x, y):
    torch.npu.super_kernel_scope_begin("add_chain")
    intermediate = torch.ops.guide_ops.add(x, y)
    out = torch.ops.guide_ops.add(intermediate, y)
    torch.npu.super_kernel_scope_end("add_chain")
    return out


compiled_model = torch.compile(
    model,
    backend="npugraph_ex",
    fullgraph=True,
    options={"static_kernel_compile": True, "super_kernel_optimize": True},
)
x = torch.arange(64, dtype=torch.float32, device="npu")
y = torch.ones_like(x)
result = compiled_model(x, y)
torch.testing.assert_close(result.cpu(), (x + 2 * y).cpu())
```

结果校验用于检查计算精度。要确认这两个节点是否融合，还需查看图后端生成的任务或性能分析记录。

> [!CAUTION]配置与既有产物
> `setOpConfig`作用于相应Host定义和当前Python执行上下文，每次设置替换整份配置，省略项使用默认值。已经创建的程序对象和已经捕获的设备图保持原有产物；变更策略后应重新取得相应程序或构建图。

## EarlyStart

在上例中，任务 A 计算 `x + y`，任务 B 读取 A 的结果 `intermediate`，再加上 `y`。开启 EarlyStart 后，B 可以在 A 执行期间先完成不依赖 `intermediate` 的准备工作。B 仍须等 A 写完 `intermediate` 后才能读取它。

下图对比了开启 EarlyStart 前后任务 B 的启动时间和等待位置。

![未开启 EarlyStart 时，B 等待 A 完成后再开始准备。开启后，B 可以提前准备，读取 A 的结果前仍需等待。](../../figures/superkernel-early-start.svg)

> [!NOTE]说明
> CANNBot-DSL 自动确定任务 B 的等待位置并生成同步指令，开发者无需为 EarlyStart 手动插入通知和等待指令。
>
> 当核间同步与 EarlyStart 可能发生资源冲突时，框架会跳过该核函数的 EarlyStart 优化。该核函数仍可参与 SuperKernel 融合。

使用 EarlyStart 需要先开启 SuperKernel，并使用支持 EarlyStart 的图后端和运行时。以下配置适用于 Ascend 950PR&950DT系列产品。

**配置加法算子**

在 `add` 函数中调用 `run.setOpConfig`，将 `superkernel` 中的 `early_start` 设为 `True`。

```python
def add(x, y):
    out = torch.empty_like(x)
    run.setOpConfig(
        superkernel={"enabled": True, "early_start": True},
        compile={"force_jit": True},
    )
    run(x, y, out)
    return out
```

**配置图编译选项**

使用 `torch.compile` 编译模型时，将 `super_kernel_optimize_options` 中的 `early_start` 设为 `1`。

```python
compiled_model = torch.compile(
    model,
    backend="npugraph_ex",
    fullgraph=True,
    options={
        "static_kernel_compile": True,
        "super_kernel_optimize": True,
        "super_kernel_optimize_options": {"early_start": 1},
    },
)
result = compiled_model(x, y)
torch.testing.assert_close(result.cpu(), (x + 2 * y).cpu())
```

## 验证方法与使用要求

| 检查项 | 验证方法 |
| --- | --- |
| 计算结果 | 将不同配置下的计算结果与 `x + 2 * y` 进行比较 |
| SuperKernel 融合 | 在图后端生成的任务或性能分析记录中，确认两次加法是否融合为一个 SuperKernel 任务 |
| EarlyStart 编译结果 | 编译前设置 [`CANNBOTDSL_DUMP_ASCENDC=1`](../../appendix/env_vars/CANNBOTDSL_DUMP_ASCENDC.md)，重新编译算子并查看导出的 Ascend C 源码 |
| 性能收益 | 使用相同的输入和运行环境，比较开启 EarlyStart 前后模型的执行耗时 |

> [!NOTE]查看 EarlyStart 编译结果
> 本例生成的源码默认保存在 `.dump/run.asc`。如果文件中出现 `CANNBOTDSL_EARLY_START_SKIPPED`，表示编译器跳过了该标记后所列核函数的 EarlyStart 优化。

SuperKernel 对同步与缓存一致性的要求，详见《Ascend C算子开发》中的[算子适配说明](https://gitcode.com/cann/asc-devkit/blob/master/docs/zh/guide/programming_guide/advanced_programming/super_kernel/operator_adaptation.md)。

发布预编译算子包时，在导出函数中调用 `setOpConfig` 设置 SuperKernel 和 EarlyStart 选项，再调用 `cbd.compile`。调用算子时使用与构建时一致的 SuperKernel 和 EarlyStart 配置。

> [!CAUTION]注意
> AI CPU 任务不参与 SuperKernel 的 AI Core 二进制融合。
