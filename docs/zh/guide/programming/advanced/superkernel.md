# SuperKernel与EarlyStart

SuperKernel是一种算子二进制融合技术，将多个已编译的AI Core子核函数组织在同一个任务中执行，减少任务下发和调度间隙。单个算子的计算逻辑仍由其核函数描述。

## 原理与适用场景

多个小算子连续执行时，任务提交与任务之间的等待可能占据较大比例。SuperKernel在图编译阶段对可融合的算子进行组合；是否获得收益，还取决于计算规模、依赖关系和实际调度。

![普通执行分别下发任务A和B，SuperKernel以一次融合任务组织两个子核。](../../figures/superkernel-task-fusion.svg)

> [!NOTE]说明
> 框架生成支持SuperKernel的入口，图后端决定哪些算子实际融合。仅设置算子编译选项，或仅验证计算结果正确，都不能说明此次执行已经形成SuperKernel。

## 算子适配与图融合

算子开发者通过[run.setOpConfig](../../../api/utils/compilation/host/set-op-config.md)设置`superkernel={"enabled": True}`，为算子生成SuperKernel入口。可以在应用运行时编译，也可以用`cbd.aot.build`提前编译，随Python算子包一起发布。

| 交付方式 | 在线编译SuperKernel | 加载SuperKernel预编译产物 |
| --- | --- | --- |
| 仅交付算子源码 | 支持 | 无预编译产物 |
| 保留源码，按中间表示（IR）匹配产物 | 支持 | 支持 |
| 保留源码，按调用规格匹配产物（试验） | 支持 | 支持 |
| 不交付核函数源码，按调用规格匹配产物（试验） | 不支持 | 支持 |

以矢量加法为例，应用始终调用`add(x, y)`，无需设置算子编译选项。下面的在线编译和预编译示例共用以下核函数和Host入口。输入`x`、`y`和输出`out`均为长度64的连续一维`float32` Tensor。

```python
import cannbotdsl as cbd


@cbd.kernel
def add_kernel(x: cbd.Tensor, y: cbd.Tensor, out: cbd.Tensor):
    layout = cbd.make_layout((64,))
    x_ub = cbd.Buffer(cbd.MemLoc.UB, x.dtype, layout)
    y_ub = cbd.Buffer(cbd.MemLoc.UB, y.dtype, layout)
    out_ub = cbd.Buffer(cbd.MemLoc.UB, out.dtype, layout)

    cbd.mem_copy(x_ub, x)
    cbd.mem_copy(y_ub, y)
    with cbd.vf(mode="simd"):
        mask, _ = cbd.reg.update_mask(64, elem_bits=32)
        result = cbd.reg.vadd(cbd.reg.vload(x_ub), cbd.reg.vload(y_ub), mask=mask)
        cbd.reg.vstore(out_ub, 0, result, mask)
    cbd.mem_copy(out, out_ub)


@cbd.host
def run(x: cbd.Tensor, y: cbd.Tensor, out: cbd.Tensor):
    add_kernel[1](x, y, out)
```

### 在线编译SuperKernel

保留核函数源码时，若希望`run`始终跳过预编译产物查找，可在`add`中设置`force_jit=True`。即使将[CANNBOTDSL_BINARY_MODE](../../appendix/env_vars/CANNBOTDSL_BINARY_MODE.md#取值说明)设为`require`，框架也会优先复用`run`的编译缓存，未命中时在线编译。

```python
import torch


def add(x, y):
    run.setOpConfig(
        superkernel={"enabled": True},
        compile={"force_jit": True},
    )
    out = torch.empty_like(x)
    run(x, y, out)
    return out
```

### 使用SuperKernel预编译程序

同一个算子包可以同时提供普通程序和带SuperKernel入口的程序。**导出函数决定发布哪些程序，算子接口决定本次使用哪个程序。**

以`add_ops`包为例，`add_impl.py`包含上面的核函数和Host入口，`add_api.py`包含以下导出函数和算子接口。

```python
import torch
import cannbotdsl as cbd

from .add_impl import run


def compile_add():
    # 两个输入和一个输出使用相同的参数规格。
    spec = cbd.TensorSpec((64,), cbd.dtypes.float32)
    return cbd.compile(run, spec, spec, spec)


@cbd.aot.export("add")
def export_add():
    # 构建时，分别编译普通程序和带SuperKernel入口的程序。
    run.setOpConfig(superkernel={"enabled": False})
    compile_add()
    run.setOpConfig(superkernel={"enabled": True})
    compile_add()


def add(x, y):
    # 运行时，选择带SuperKernel入口的程序。
    run.setOpConfig(superkernel={"enabled": True})
    program = compile_add()
    out = torch.empty_like(x)
    program(x, y, out)
    return out
```

**构建时**，`cbd.aot.build`调用`export_add()`，为同一组参数规格生成两份程序。构建方式决定了运行时如何查找程序。

- [常规构建](../compilation/aot-packaging.md#构建wheel)省略`package`参数。运行时，框架根据源码生成IR，再匹配预编译产物。
- [按调用规格发布](../compilation/aot-packaging.md#按调用规格发布预编译产物)（试验）时，指定`package="add_ops"`。运行时，`cbd.compile`可在生成IR前匹配预编译产物。

**运行时**，`add`不会继承`export_add`中的配置。本例在`add`中将`enabled`设为`True`，选择带SuperKernel入口的程序。改为`False`即可选择普通程序。省略`compile`参数时，`force_jit`默认为`False`，允许查找预编译产物。

> [!NOTE]说明
> 两种构建方式都要求SuperKernel配置与目标程序一致。例如，构建时设置了`num_variants=4`，调用时设置`num_variants=3`，就无法匹配这份程序。`force_jit`只控制是否查找预编译产物，不参与匹配。

### 图融合

按[注册算子](./graph-integration.md#注册算子)中的方法将选定的`add`实现注册为`guide_ops::add`。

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

## EarlyStart

在上例中，任务A计算`x + y`，任务B读取A的结果`intermediate`，再加上`y`。开启EarlyStart后，B可以在A执行期间先完成不依赖`intermediate`的准备工作。B仍须等A写完`intermediate`后才能读取它。

下图对比了开启EarlyStart前后任务B的启动时间和等待位置。

![未开启EarlyStart时，B等待A完成后再开始准备。开启后，B可以提前准备，读取A的结果前仍需等待。](../../figures/superkernel-early-start.svg)

> [!NOTE]说明
> CANNBot-DSL自动确定任务B的等待位置并生成同步指令，开发者无需为EarlyStart手动插入通知和等待指令。
>
> 当核间同步与EarlyStart可能发生资源冲突时，框架会跳过该核函数的EarlyStart优化。该核函数仍可参与SuperKernel融合。

使用EarlyStart需要先开启SuperKernel，并使用支持EarlyStart的图后端和运行时。以下配置适用于Ascend 950PR&950DT系列产品。

**配置加法算子**

以下示例采用在线编译，在`add`中将`superkernel`的`early_start`设为`True`。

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

使用`torch.compile`编译模型时，将`super_kernel_optimize_options`中的`early_start`设为`1`。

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
| 计算结果 | 将不同配置下的计算结果与`x + 2 * y`进行比较 |
| SuperKernel融合 | 在图后端生成的任务或性能分析记录中，确认两次加法是否融合为一个SuperKernel任务 |
| EarlyStart编译结果 | 编译前将[CANNBOTDSL_DUMP_ASCENDC](../../appendix/env_vars/CANNBOTDSL_DUMP_ASCENDC.md)设为`1`，重新编译算子并查看导出的Ascend C源码 |
| 性能收益 | 使用相同的输入和运行环境，比较开启EarlyStart前后模型的执行耗时 |

> [!NOTE]查看EarlyStart编译结果
> 本例生成的源码默认保存在`.dump/run.asc`。如果文件中出现`CANNBOTDSL_EARLY_START_SKIPPED`，表示编译器跳过了该标记后所列核函数的EarlyStart优化。

SuperKernel对同步与缓存一致性的要求，详见《Ascend C算子开发》中的[算子适配说明](https://gitcode.com/cann/asc-devkit/blob/master/docs/zh/guide/programming_guide/advanced_programming/super_kernel/operator_adaptation.md)。

> [!CAUTION]注意
> AI CPU任务不参与SuperKernel的AI Core二进制融合。
