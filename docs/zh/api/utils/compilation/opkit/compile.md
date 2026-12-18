# aot.compile

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

按输入规格为`@cbd.host`函数或绑定实例方法获取可调用的程序。编译时传入参数规格，调用程序时传入实际数据。`cbd.compile`和`cbd.aot.compile`是同一接口。

各类输入的声明方法见[参数与数据描述](../specs/index.md)。

## 函数原型

```python
cbd.aot.compile(func: Callable, /, *args: object, **kwargs: object) -> ProviderCallable
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `func` | 输入 | 使用[@host](../../decorators/host.md)装饰的函数或绑定实例方法。也可传入[aot.generate_entry_modules](./generate-entry-modules.md)生成的Host入口（试验）。 |
| `args` | 输入 | 用于描述编译时参数规格的位置参数，例如[TensorSpec](../specs/tensor_spec.md)。使用[Dim](../specs/dim.md)表示动态维度时，须将其放在相应的参数规格中。 |
| `kwargs` | 输入 | 用于描述编译时参数规格的关键字参数。 |

## 返回值说明

返回可重复调用的程序对象`program`。

- **调用程序**。调用方分配输出Tensor后，执行`program(x, out)`。
- **保存程序**。使用[program.save](../host/program-save.md)将程序保存到文件，后续可通过[cbd.load](../host/load.md)加载。
- **释放资源**。不再使用该对象时，可调用`program.close()`释放资源。关闭后无法再通过该对象执行或保存程序，已保存的文件仍可加载。

## 约束说明

在普通Python函数中调用`cbd.compile`，不能在`@cbd.host`函数体内调用。

> [!NOTE]说明
> 按调用规格发布预编译产物时，`cbd.compile`找到匹配的程序后可直接加载，无需生成中间表示（IR）。发布方法见[按调用规格发布预编译产物（试验）](../../../../guide/programming/compilation/aot-packaging.md#按调用规格发布预编译产物)。

## 调用示例

调用`cbd.compile`获取复制程序，再调用`program(x, out)`将输入`x`的数据复制到输出`out`。

```python
import torch
import torch_npu
import cannbotdsl as cbd


@cbd.kernel
def copy_kernel(x: cbd.Tensor, out: cbd.Tensor):
    buf = cbd.Buffer(cbd.MemLoc.UB, x.dtype, cbd.make_layout((64,)))
    cbd.mem_copy(buf, x)
    cbd.mem_copy(out, buf)


@cbd.host
def run(x: cbd.Tensor, out: cbd.Tensor):
    copy_kernel[1](x, out)


spec = cbd.TensorSpec((64,), cbd.dtypes.float32)
program = cbd.compile(run, spec, spec)
x = torch.arange(64, dtype=torch.float32, device="npu")

# 调用方分配输出。
out = torch.empty_like(x)
program(x, out)
torch.testing.assert_close(out.cpu(), x.cpu())
```
