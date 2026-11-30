# SuperKernel与EarlyStart

<span id="superkernel"></span>

SuperKernel是一种算子二进制融合技术，将多个已编译的AI Core子核函数组织在同一个任务中执行，减少任务下发和调度间隙。单个算子的计算逻辑仍由其核函数描述。

## 原理与适用场景

多个小算子连续执行时，任务提交与任务之间的等待可能占据较大比例。SuperKernel在图编译阶段对可融合的算子进行组合；是否获得收益，还取决于计算规模、依赖关系和实际调度。

<figure class="guide-diagram guide-diagram--asc">

![普通执行分别下发任务A和B，SuperKernel以一次融合任务组织两个子核。](../../figures/superkernel-task-fusion.svg)

<figcaption>普通任务下发与SuperKernel执行示意</figcaption>
</figure>

::: info 说明
框架生成支持SuperKernel的入口，图后端决定哪些算子实际融合。仅设置算子编译选项，或仅验证计算结果正确，都不能说明此次执行已经形成SuperKernel。
:::

## 算子适配与图融合

沿用[算子入图](./graph-integration.md)中注册的加法算子。先在设备实现 `add` 中为 Host 入口 `run` 开启 SuperKernel，再按上一节的方式注册这个实现。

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

::: info 在线编译与预编译产物
`superkernel.enabled=True` 让编译产物包含 SuperKernel 入口。本例同时设置 `compile={"force_jit": True}`，跳过 Native 预编译产物查找，优先复用与当前配置匹配的编译缓存，未命中时再在线编译。部署时若要使用已安装的 SuperKernel 预编译产物，将 `force_jit` 设为默认值 `False`。
:::

在模型中连续调用两次已注册的加法。第一个节点计算 `x + y`，第二个节点用这个中间结果再加一次 `y`。用融合范围标出两个节点，并在图编译时开启融合。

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

::: warning 配置与既有产物
`setOpConfig`作用于相应Host定义和当前Python执行上下文，每次设置替换整份配置，省略项使用默认值。已经创建的程序对象和已经捕获的设备图保持原有产物；变更策略后应重新取得相应程序或构建图。
:::

<span id="早启-early-start"></span>

## EarlyStart

后续任务B通常需要等待前序任务A。若B的部分入口准备工作不依赖A的结果，可以提前执行，再在需要等待的位置建立依赖，从而利用任务之间的重叠空间。

<figure class="guide-diagram guide-diagram--asc">

![不开启EarlyStart时B等待A结束再准备；EarlyStart允许B的独立准备与A重叠，在受保护操作前等待。](../../figures/superkernel-early-start.svg)

<figcaption>后续任务准备工作提前执行；图中长度仅作示意</figcaption>
</figure>

如果 B 使用独立的 Host 入口 `launch`，可以只在 B 上请求 EarlyStart。上例两次加法共用一个入口，对该入口的配置会用于两次调用。

```python
launch.setOpConfig(
    superkernel={"enabled": True, "early_start": True},
    compile={"force_jit": True},
)
```

图侧使用支持EarlyStart的配套运行时，并在编译选项中开启：

```python
options = {
    "static_kernel_compile": True,
    "super_kernel_optimize": True,
    "super_kernel_optimize_options": {"early_start": 1},
}
```

将该`options`用于重新构建上面的图。EarlyStart依赖SuperKernel，当前框架的这条实现面向`dav-3510`。

::: info 框架处理
CANNBot-DSL分析核函数中的设备操作和同步资源，为能够证明安全的入口选择等待位置并生成对应代码。开发者配置EarlyStart，不需要手工调用设备侧的EarlyStart通知、等待接口。无法确认安全时，框架保留SuperKernel入口，回退该入口的EarlyStart能力，并报告诊断信息。
:::

这项能力允许提前进行独立准备，不表示后续任务可以提前读取前序尚未完成的结果。图后端根据实际任务依赖决定是否使用EarlyStart能力。

## 验证方法与使用要求

| 检查 | 方法 |
| --- | --- |
| 结果正确 | 比较普通执行、融合执行及开启EarlyStart后的结果 |
| 实际融合 | 在图或Profiling任务中确认SuperKernel，核对参与的算子 |
| EarlyStart生效 | 检查框架诊断、生成的EarlyStart等待及图后端实际配置 |
| 性能收益 | 在相同输入和环境下比较稳定执行及端到端时间 |

使用全核同步、显式核间事件或标量共享GM时，仍需满足SuperKernel场景下的参与核与缓存一致性要求。框架声明的支持范围以当前配置校验为准。

普通调用、SuperKernel产物及带EarlyStart的产物按相应编译策略匹配。提前发布时，在导出回调中先设置策略，再提交编译请求；不能仅凭输入形状相同将不同策略的产物互换。

::: warning 注意
配套图后端需要同时支持SuperKernel及所用EarlyStart选项。代码生成成功只确认产物已具备相应入口，实际融合、EarlyStart与性能收益仍需在目标环境验证。AI CPU任务不参与这里的AI Core二进制融合。
:::
