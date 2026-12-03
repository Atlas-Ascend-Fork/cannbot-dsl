# @aicpu_kernel

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

`@aicpu_kernel`用于声明一个AI CPU函数。函数读取参数类中的标量和GM字段，完成轻量控制计算，并通过GM输出字段写回结果。


## 函数原型

```python
aicpu_kernel(
    fn: Callable | None = None,
    *,
    profile: ProfileSpec | None = None,
) -> Kernel | Callable[[Callable], Kernel]
```

支持`@aicpu_kernel`和`@aicpu_kernel(profile=...)`两种形式。

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `fn` | 输入 | 被装饰的Python函数。默认值为`None`。 |
| `profile` | 输入 | 可选，`cannbotdsl.ProfileSpec`或`None`，默认值为`None`。在`interface`模式下配置profiling名称、逻辑类型及GM字段角色。 |

未提供`profile`时，名称和逻辑类型使用入口名；以Tensor传入的`gm_in`字段默认作为输入，`gm_out`默认作为输出。提供`ProfileSpec`后，角色列表完整替代默认推导；仅填写名称或使用空`ProfileSpec()` 时，Tensor上报列表为空。

`inputs`、`outputs`、`inouts`使用参数类中的 **GM字段名**，例如`source`，不使用函数形参名`args`。字段不存在或不是GM字段时，装饰阶段抛出`ValueError`；`profile`类型不正确时抛出`TypeError`。显式选择的GM字段在`launch`时必须传入NPU Tensor，不能只传地址。

`ProfileSpec`的字段与重名约束见 [Profiling名称与类型](../diagnostics/profiling.md#aicpu-接口配置)，Tensor类型和stream约束见 [CompiledAicpuKernel.launch](../../aicpu/launch.md)。

## 返回值说明

- 传入`fn`时，返回AI CPU Kernel句柄，可用于[Host验证](../../aicpu/validation/run-host.md)和[算子编译](../../aicpu/build/compile.md)。直接使用`@aicpu_kernel`时，Python会传入被装饰的函数。
- 省略`fn`或传入`None`时，返回接收Python函数的装饰器。使用`@aicpu_kernel(profile=...)`时，该装饰器接收被装饰的函数并返回AI CPU Kernel句柄。

声明本身不启动设备计算或性能采集。

## 约束说明

Tensor profiling需要包含该能力的运行时以及重新编译的`interface`动态库。`legacy`参数块模式不自动解析Tensor，也不启用这一上报路径。该增量能力已在Ascend 950PR验证，其他产品需按对应版本确认。

在函数定义前添加`@aicpu_kernel`。函数接收一个使用参数类进行类型注解的参数。参数类的声明方式见[声明参数类](../../aicpu/overview.md#声明参数类)。

- 入口函数只能接收一个参数。
- 入口参数必须使用参数类作为类型注解，字段可声明为[GM输入、GM输出](../../aicpu/overview.md#gm输入与输出)或[标量类型](../../aicpu/overview.md#标量类型)。
- 函数通过GM输出字段返回计算结果；返回值用于表示函数执行状态，通常返回`0`。
- 函数体中不能调用`run_host`、`compile_aicpu_kernel`、`current_raw_stream`或`launch`。


## 调用示例

以下示例使用`@aicpu_kernel`声明整数数组复制函数，在Host侧验证后编译并启动该函数。

```python
import tempfile

import numpy as np
import torch
import torch_npu

import cannbotdsl as cbd
import cannbotdsl.aicpu
from cannbotdsl.aicpu.toolchain import compile_aicpu_kernel


class CopyArgs:
    source: cbd.aicpu.gm_in(cbd.aicpu.I64)
    output: cbd.aicpu.gm_out(cbd.aicpu.I64)
    count: cbd.aicpu.I64


@cbd.aicpu.aicpu_kernel
def copy_values(args: CopyArgs):
    for i in range(args.count):
        args.output[i] = args.source[i]
    return 0


def main():
    host_source = np.array([2, 5, 9], dtype=np.int64)
    host_output = np.zeros_like(host_source)
    assert copy_values.run_host(
        source=host_source,
        output=host_output,
        count=host_source.size,
    ) == 0
    np.testing.assert_array_equal(host_output, host_source)

    torch.npu.set_device(0)
    source = torch.tensor([2, 5, 9], dtype=torch.int64, device="npu:0")
    output = torch.empty_like(source)

    with tempfile.TemporaryDirectory() as workdir:
        compiled = compile_aicpu_kernel(
            copy_values,
            workdir=workdir,
            launch_mode="interface",
        )
        compiled.launch(
            cbd.aicpu.current_raw_stream(0),
            source=source.data_ptr(),
            output=output.data_ptr(),
            count=source.numel(),
        )
        torch.npu.synchronize()
        torch.testing.assert_close(output.cpu(), source.cpu())

    print("aicpu decorator example passed")


if __name__ == "__main__":
    main()
```

预期结果：

```text
aicpu decorator example passed
```
