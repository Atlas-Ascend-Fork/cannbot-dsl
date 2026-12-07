# ProfileSpec

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

`@kernel`为每次Kernel启动提供profiling名称`name`和逻辑类型`op_type`，
用于性能分析工具中的任务识别。用户可以通过`cannbotdsl.ProfileSpec`分别覆盖这两个字段；
名称配置在Host编译阶段完成，未指定的字段由框架根据实际入口函数名自动补齐。

`op_type`是逻辑分类字符串，框架不会根据计算内容自动判断MatMul、Softmax等
算法类型。它与硬件任务类型`Task Type`不同，后者由实际生成的AIC、AIV或MIX
Kernel决定。

当前profiling暂不支持内存采集能力，如需检查内存访问、同步配对等问题，可使用工具[npu-check](https://gitcode.com/cann/asc-tools/blob/master/docs/zh/02_npu_check.md)。

## 函数原型

```python
ProfileSpec(
    name: str | None = None,
    op_type: str | None = None,
    inputs: tuple[str, ...] = (),
    outputs: tuple[str, ...] = (),
    inouts: tuple[str, ...] = (),
) -> ProfileSpec
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `name` | 输入 | 可选，profiling任务名称。允许为`None`或不含NUL（`\0`）的非空字符串。默认值`None`表示未指定，由框架使用实际入口函数名补齐。默认值为`None`。 |
| `op_type` | 输入 | 可选，profiling逻辑类型。允许为`None`或不含NUL（`\0`）的非空字符串。默认值`None`表示未指定，由框架使用实际入口函数名补齐。默认值为`None`。 |
| `inputs` | 输入 | 可选，作为输入上报的Tensor参数名元组，默认值为 `()`，例如 `("x",)`。 |
| `outputs` | 输入 | 可选，作为输出上报的Tensor参数名元组，默认值为 `()`，例如 `("out",)`。 |
| `inouts` | 输入 | 可选，同时作为输入和输出上报的Tensor参数名元组，默认值为 `()`。同一参数会分别出现在输入和输出描述中。 |

### 默认补齐与显式覆盖

下表中的“入口函数名”是框架用于本次启动的实际入口名。

| 声明方式 | 最终`name` | 最终`op_type` |
| --- | --- | --- |
| 普通函数 `@kernel def copy_kernel(...)` | `copy_kernel` | `copy_kernel` |
| `@kernel class CopyKernel`，启动 `__call__` | `CopyKernel___call__` | `CopyKernel___call__` |
| `@kernel class CopyKernel`，启动`run` | `CopyKernel_run` | `CopyKernel_run` |
| 普通类`Holder`中，仅将方法`run`标为 `@kernel` | `run` | `run` |
| `ProfileSpec(name="copy")` | `copy` | 入口函数名 |
| `ProfileSpec(op_type="Copy")` | 入口函数名 | `Copy` |
| `ProfileSpec(name="copy", op_type="Copy")` | `copy` | `Copy` |
| `ProfileSpec()`，或`name=None, op_type=None` | 入口函数名 | 入口函数名 |

普通函数使用其函数名，不自动添加模块名或类的限定名。整个类被 `@kernel`装饰时，
入口名由类名与实际启动的方法名拼接：

```text
入口函数名 = 类名 + "_" + 方法名

CopyKernel + "_" + "__call__" = CopyKernel___call__
CopyKernel + "_" + "run"      = CopyKernel_run
```

因此，`CopyKernel___call__` 中类名与`call`之间有三个下划线。

### 一个类的多个入口

同一个 `@kernel`类可以同时定义 `__call__`、`run`等入口。
每次启动由调用表达式选择执行的方法，profiling名称根据本次启动的入口及配置确定。
例如，文中的`CopyKernel`同时定义这两个方法时，可以这样启动：

```python
@host
def demo(x: Tensor, out: Tensor):
    op = CopyKernel()       # 创建启动句柄，此时不执行 Kernel
    op[1](x, out)           # 启动 __call__ 入口
    op[1].run(x, out)       # 启动 run 入口
```

这段Host代码会启动两次Kernel，分别执行 `__call__` 和`run`。
未配置`ProfileSpec`时，`name`和`op_type`都按各自入口名自动补齐。
如果类装饰器统一配置了
`ProfileSpec(name="copy", op_type="Copy", inputs=("x",), outputs=("out",))`，
则两个入口都使用`name="copy"`、`op_type="Copy"` 上报：

| 启动入口 | 未配置时的`name / op_type` | 类上统一配置后的`name / op_type` |
| --- | --- | --- |
| `op[1](x, out)`，执行 `__call__` | `CopyKernel___call__ / CopyKernel___call__` | `copy / Copy` |
| `op[1].run(x, out)`，执行`run` | `CopyKernel_run / CopyKernel_run` | `copy / Copy` |

统一名称后，本例仍是两次独立的Kernel启动和两条目标性能记录，只是记录中的名称和
类型相同。名称相同不会把两个入口合并，也不会改变实际执行的方法；执行入口仍由
`op[1](...)` 或`op[1].run(...)` 决定。

需要从性能记录的名称直接区分入口时，可以保留默认名称。如果希望使用自定义名称，
可以将两个入口拆成独立的Kernel类，分别配置不同的`ProfileSpec`，例如
`name="copy_default"` 和`name="copy_run"`，便能按这两个名称区分记录。

### 名称配置与Tensor角色 {#名称配置与-tensor-角色}

`inputs`、`outputs`和`inouts`中填写的是Kernel的形参名，
例如`def copy_kernel(x, out)` 对应 `"x"` 和 `"out"`。
shape、dtype、format等属性来自本次启动的实际Tensor描述，不从名称字符串中推导。

一个Kernel可以有多个输入或输出，把需要上报的所有形参名放入对应元组即可。
例如，两个输入`x`、`y`和一个输出`out`可以这样配置：

```python
import cannbotdsl


@cannbotdsl.kernel(
    profile=cannbotdsl.ProfileSpec(
        name="add",
        op_type="Add",
        inputs=("x", "y"),
        outputs=("out",),
    )
)
def add_kernel(x: cannbotdsl.Tensor, y: cannbotdsl.Tensor, out: cannbotdsl.Tensor):
    out[0] = x[0] + y[0]
```

框架会分别获取`x`、`y`和`out`本次实际Tensor的shape、dtype、format等属性。
多个输出同样可以写成`outputs=("out", "aux")`，其中`out`和`aux`都必须是
Kernel的形参名；读写参数也可以通过`inouts`元组列出多个名称。

显式配置时，只上报所列参数的Tensor信息。例如只写`inputs=("x",)`，
`y`仍会正常传入并参与计算，但不会出现在输入Tensor的profiling描述中。

显式配置的Tensor角色
未提供`ProfileSpec`时，框架根据Kernel的读写行为推导默认Tensor角色。
只要提供了`ProfileSpec`，角色就按配置处理，未声明的参数不参与Tensor信息上报。

例如，`ProfileSpec(name="copy")` 和`ProfileSpec()` 都可以得到正确的名称，
但它们的Tensor上报列表为空。需要同时查看输入输出属性时，应显式填写
`inputs`、`outputs`或`inouts`。

### 矩阵和张量参数的类型要求

需要将矩阵或张量的shape、dtype、format等属性作为profiling信息上报时，
`@kernel`的对应输入和输出参数应使用`Tensor`类型，并以Tensor方式传递，
例如`def matrix_kernel(x: Tensor, out: Tensor)`。框架从Tensor描述中获取
这些属性，不能仅凭参数名或数据地址推测矩阵的维数和各维大小。

如果Kernel接口只接收裸指针，即使该地址来自一个Tensor，指针参数本身也没有保留
完整的Tensor描述；指针指向的元素类型不足以确定shape和布局。仅在`ProfileSpec`
中填写参数名，不会把裸指针补成Tensor，也不会恢复缺失的矩阵形状。

- 未提供`ProfileSpec`时，裸指针参数不参与默认Tensor角色推导，也不会自动生成
  对应的完整Tensor属性上报信息。
- 显式把裸指针或标量参数列入`inputs`、`outputs`、`inouts`时，编译阶段会进行类型
  校验并报错；这些角色组要求参数能转换为可上报的Tensor描述。

这一要求针对Tensor属性上报。`name`和`op_type`的默认补齐与显式配置独立生效，
不通过指针或Tensor的shape决定名称。

### 在Kernel上应用配置

通过`import cannbotdsl as cb`导入后，将配置传入 `@kernel(profile=ProfileSpec(...))`：

```python
@kernel(
    profile=ProfileSpec(
        name="copy",
        op_type="Copy",
        inputs=("x",),
        outputs=("out",),
    )
)
def copy_kernel(x: Tensor, out: Tensor):
    out[0] = x[0]
```

该配置也可用于 `@kernel`装饰的类。

## 返回值说明

返回一个不可变的`cannbotdsl.ProfileSpec`配置对象，用于 `@cannbotdsl.kernel(profile=...)`。
构造配置对象本身不启动Kernel，也不启动性能采集。

## 约束说明

- `profile`必须是`ProfileSpec`对象或`None`；传入字典、字符串等其他类型会报错。
- `name`和`op_type`的默认值是`None`；空字符串、含NUL的字符串及非字符串值
  会抛出`ValueError`。
- Tensor角色配置必须使用参数名元组，各名称必须与Kernel函数定义中的参数名一致，并对应可上报的
  Tensor参数。同一名称不能在角色组内或跨角色组重复；读写同一Tensor时使用`inouts`。
  需要上报矩阵或张量的shape等属性时，对应输入和输出应使用`Tensor`，详见
  [矩阵和张量参数的类型要求](#矩阵和张量参数的类型要求)。
- 默认名称不保证全局唯一。不同模块的同名函数、不同编译变体都可以上报同一个名称；
  区分性能数据时，应结合输入规格、进程和任务信息，或显式指定可区分的`name`。
- 名称在编译时写入产物。修改配置后需要重新编译算子；保存、加载已有产物会沿用其中的
  名称，不会根据后续修改的Python声明自动改名。

### 性能分析中显示的名称

`name`指定性能分析工具中显示的任务名称，`op_type`指定任务的逻辑类型。

| 项目 | 取值规则 | 示例 |
| --- | --- | --- |
| 任务名称 | 自定义`name`，或入口函数名 | `copy`、`CopyKernel___call__` |
| 逻辑类型 | 自定义`op_type`，或入口函数名 | `Copy`、`CopyKernel___call__` |

例如，`ProfileSpec(name="copy")`使任务在性能分析工具中显示为`copy`。这项配置不改变核函数的计算内容或启动方式。

### 在性能工具中查看

编译算子并采集性能数据后，msprof summary中的`Op Name`和`OP Type`
分别展示解析后的`name`和`op_type`。MindStudio中应查看对应的算子名称和类型字段；
Kernel符号字段用于查看实际执行入口，可以继续保留带参数类型编码的C++ 符号。

配置`ProfileSpec`后仍需运行msprof进行性能采集。修改配置时，需要重新编译算子并采集数据；已有的性能记录不会自动更新。

## 调用示例

以下示例复制一个`float32`元素，展示普通函数、类的 `__call__`、类的`run`
以及自定义名称四种入口，并在Host侧校验结果。运行环境需安装cannbotdsl、
CANN、PyTorch和torch_npu，并配置可用的NPU。

```python
import cannbotdsl as cbd
import torch
import torch_npu


@cbd.kernel
def copy_kernel(x, out):
    out[0] = x[0]


@cbd.kernel
class CopyKernel:
    def __call__(self, x: cbd.Tensor, out: cbd.Tensor):
        out[0] = x[0]

    def run(self, x: cbd.Tensor, out: cbd.Tensor):
        out[0] = x[0]


@cbd.kernel(
    profile=cbd.ProfileSpec(
        name="copy",
        op_type="Copy",
        inputs=("x",),
        outputs=("out",),
    )
)
class NamedCopyKernel:
    def __call__(self, x: cbd.Tensor, out: cbd.Tensor):
        out[0] = x[0]


@cbd.host
def demo(x, out_fn, out_call, out_run, out_named):
    copy_kernel[1](x, out_fn)
    op = CopyKernel()
    op[1](x, out_call)
    op[1].run(x, out_run)
    NamedCopyKernel()[1](x, out_named)


def main():
    torch.npu.set_device(0)
    x = torch.tensor([7.0], dtype=torch.float32, device="npu:0")
    outputs = [torch.empty_like(x) for _ in range(4)]
    demo(x, *outputs)
    torch.npu.synchronize()
    for out in outputs:
        torch.testing.assert_close(out.cpu(), x.cpu())
    print("profiling naming example passed")


if __name__ == "__main__":
    main()
```

预期结果：

```text
profiling naming example passed
```

将示例保存为`profiling_names.py`后，可在已配置好CANN和当前框架的环境中采集：

```bash
msprof --application="python profiling_names.py" \
       --output=./profiling_names_data \
       --task-time=on --ai-core=on
```

生成的`mindstudio_profiler_output/op_summary_*.csv`中，这四个DSL任务的名称字段
应分别为下表所示；其他任务及列省略。

| Kernel入口 | Op Name | OP Type |
| --- | --- | --- |
| `copy_kernel` | `copy_kernel` | `copy_kernel` |
| `CopyKernel.__call__` | `CopyKernel___call__` | `CopyKernel___call__` |
| `CopyKernel.run` | `CopyKernel_run` | `CopyKernel_run` |
| `NamedCopyKernel.__call__` | `copy` | `Copy` |

相关接口：[@kernel](../decorators/kernel.md)、[Kernel启动配置](../../simd/execution/launch.md)。

<a id="aicpu-接口配置"></a>

## AI CPU接口配置

AI CPU侧Tensor角色上报已在Ascend 950PR上验证，运行时要求见[Tensor参数与profiling](../../aicpu/launch.md#tensor-参数与-profiling)。

同一`ProfileSpec`也可传入 `@aicpu_kernel(profile=...)`，用于独立AI CPU `interface` kernel。它复用上述名称和角色字段，不需要另一种配置类型。

| 项目 | AI CPU规则 |
| --- | --- |
| 名称与类型 | 未指定的`name` / `op_type`使用入口名；硬件任务类型为`AI_CPU`，与逻辑`op_type`区分。 |
| 默认角色 | `profile=None`时，直接传入Tensor的`gm_in`字段作为输入、`gm_out`字段作为输出。 |
| 显式角色 | `inputs`、`outputs`、`inouts`使用参数类的GM字段名，不能填写结构体形参名或标量字段名；在启动时要求对应值为NPU Tensor。 |
| 只配置名称 | `ProfileSpec(name="copy")` 和`ProfileSpec()` 的Tensor列表均为空，不自动追加默认角色。 |
| 适用模式 | `interface`模式；`legacy`参数块不自动解析Tensor。旧动态库需要重新编译以获得上报能力。 |

装饰器原型、参数与完整示例见 [@aicpu_kernel](../decorators/aicpu-kernel.md)，结果字段见[在性能工具中查看](#在性能工具中查看)，采集流程见[AI CPU性能分析](../../../guide/programming/debugging/aicpu-profiling.md)。
