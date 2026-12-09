# ProfileSpec

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

将`ProfileSpec`传给核函数装饰器的`profile`参数，可指定msprof报告中的任务名称、逻辑类型和要上报的输入输出Tensor。AI Core核函数的用法见[@kernel](../decorators/kernel.md)。

<a id="aicpu-接口配置"></a>
<a id="ai-cpu接口配置"></a>

AI CPU核函数使用`interface`模式时，`profile=None`会将直接传入NPU Tensor的`gm_in`字段作为输入、`gm_out`字段作为输出。显式配置角色时，填写参数类中的GM字段名，启动时传入对应的NPU Tensor。已有动态库需重新编译；`legacy`模式不自动解析参数块中的Tensor。配置示例见[@aicpu_kernel](../decorators/aicpu-kernel.md)，采集和查看报告的方法见[AI CPU性能分析](../../../guide/programming/debugging/aicpu-profiling.md)。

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
| `name` | 输入 | 可选，报告中的任务名称（`Op Name`），取不含空字符（`\0`）的非空字符串。默认`None`，使用实际启动的入口名。 |
| `op_type` | 输入 | 可选，报告中的逻辑类型（`OP Type`），取不含空字符的非空字符串。默认`None`，使用实际入口名。 |
| `inputs` | 输入 | 可选，作为输入上报的Tensor形参名元组，例如`("x", "y")`。默认`()`。 |
| `outputs` | 输入 | 可选，作为输出上报的Tensor形参名元组，例如`("out",)`。默认`()`。 |
| `inouts` | 输入 | 可选，读写同一个Tensor的形参名元组，例如`("state",)`。参数同时计入输入和输出，默认`()`。 |

### 名称配置与Tensor角色 {#名称配置与-tensor-角色}

普通函数的入口名是函数名。对`@kernel`装饰的类，入口名为`类名_方法名`，例如`CopyKernel___call__`或`CopyKernel_run`。类上显式设置的名称适用于该类的所有入口。

AI Core核函数使用`profile=None`时，框架按核函数的读写行为推导Tensor角色。显式配置时填写Tensor形参名，只上报列出的Tensor。只设置名称时，输入和输出列表均为空。每个名称在三个元组中只能出现一次。shape、dtype和format取自实际传入的Tensor；标量及裸指针不能列为Tensor角色。

## 返回值说明

返回一个只读的`ProfileSpec`对象，可通过同名属性读取各项配置。

## 约束说明

- 当前性能分析暂不支持内存采集能力。如需排查算子内存访问越界或同步事件配对错误，可使用[npu-check](https://gitcode.com/cann/asc-tools/blob/master/docs/zh/02_npu_check.md)。
- 修改配置后须重新编译算子并重新采集。加载已保存的产物会沿用编译时的配置。
- 不同入口可以使用相同名称。需要在报告中区分它们时，可保留默认入口名，或结合输入规格和任务信息区分。

## 调用示例

将下面的代码保存为`profiling_names.py`。示例复制一个FP32元素，分别启动普通函数、类的两个入口和显式配置为`copy`的入口，并校验四次复制的结果。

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
    # 普通函数使用函数名。
    copy_kernel[1](x, out_fn)
    # 类的默认名称由类名和本次调用的方法名组成。
    op = CopyKernel()
    op[1](x, out_call)
    op[1].run(x, out_run)
    # 此任务使用ProfileSpec中指定的名称、类型和Tensor角色。
    NamedCopyKernel()[1](x, out_named)


def main():
    torch.npu.set_device(0)
    x = torch.tensor([7.0], dtype=torch.float32, device="npu:0")
    outputs = [torch.empty_like(x) for _ in range(4)]
    demo(x, *outputs)
    torch.npu.synchronize()
    for out in outputs:
        torch.testing.assert_close(out.cpu(), x.cpu())



if __name__ == "__main__":
    main()
```

### 结果分析

运行msprof采集任务数据：

```bash
msprof --application="python profiling_names.py" --output=./profiling_names_data --task-time=on --ai-core=on
```

在采集结果的`mindstudio_profiler_output/op_summary_*.csv`中查看下列四条记录。以下仅列出`Op Name`和`OP Type`两列。

```csv
Op Name,OP Type
copy_kernel,copy_kernel
CopyKernel___call__,CopyKernel___call__
CopyKernel_run,CopyKernel_run
copy,Copy
```

最后一条来自`NamedCopyKernel`，名称和类型取自`ProfileSpec`，并按`inputs=("x",)`、`outputs=("out",)`上报本次启动的Tensor信息。硬件任务类型见`Task Type`列。
