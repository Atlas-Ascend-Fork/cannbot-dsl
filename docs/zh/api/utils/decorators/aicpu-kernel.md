# @aicpu_kernel

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

`@aicpu_kernel`声明在AI CPU上执行的核函数。核函数通过参数类读取标量和全局内存（GM）中的数据，将计算结果写入GM输出字段。

## 函数原型

```python
aicpu_kernel(
    fn: Callable | None = None,
    *,
    profile: ProfileSpec | None = None,
) -> Kernel | Callable[[Callable], Kernel]
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `fn` | 输入 | 被装饰的函数。默认值为`None`，可写为`@aicpu_kernel`或`@aicpu_kernel(profile=...)`。 |
| `profile` | 输入 | 性能上报配置，类型为[ProfileSpec](../diagnostics/profiling.md#aicpu-接口配置)。在`interface`模式下，未指定的`name`和`op_type`均使用入口名。默认值为`None`，以Tensor传入的`gm_in`字段作为输入，`gm_out`字段作为输出。提供`ProfileSpec`时，`inputs`、`outputs`和`inouts`填写参数类中的GM字段名。未指定任何字段时，Tensor上报列表为空。 |

## 返回值说明

装饰函数后返回AI CPU核函数句柄，可用[run_host](../../aicpu/run-host.md)验证计算结果，或用[compile_aicpu_kernel](../../aicpu/compile.md)编译后在设备上运行。省略`fn`时返回装饰器。

## 约束说明

- 入口函数接收一个参数，须直接用[参数类](../../aicpu/overview.md#声明参数类)标注类型。不能使用字符串注解，也不能使用`from __future__ import annotations`延迟求值。函数返回执行状态，通常用`0`表示成功。
- `run_host`、`compile_aicpu_kernel`、`current_raw_stream`和`launch`只能在Host侧调用。
- `profile`类型不正确时抛出`TypeError`。指定的字段不存在或不是GM字段时，装饰阶段抛出`ValueError`。
- 上报Tensor信息须使用重新编译的`interface`动态库。在`interface`模式下调用[launch](../../aicpu/launch.md)时，显式选中的GM字段须传入NPU Tensor对象。`legacy`模式不支持Tensor信息上报。

## 调用示例

下面将三个整数从`source`复制到`output`，在Host侧校验后编译并启动AI CPU核函数。`ProfileSpec`使用`CopyArgs`中的字段名标记输入和输出。

```python
import tempfile

import numpy as np
import torch
import torch_npu

import cannbotdsl as cbd
import cannbotdsl.aicpu.toolchain


class CopyArgs:
    source: cbd.aicpu.gm_in(cbd.aicpu.I64)
    output: cbd.aicpu.gm_out(cbd.aicpu.I64)
    count: cbd.aicpu.I64


@cbd.aicpu.aicpu_kernel(
    profile=cbd.ProfileSpec(name="copy_values", inputs=("source",), outputs=("output",))
)
def copy_values(args: CopyArgs):
    for i in range(args.count):
        args.output[i] = args.source[i]
    return 0


def main():
    host_source = np.array([2, 5, 9], dtype=np.int64)
    host_output = np.zeros_like(host_source)
    assert copy_values.run_host(
        source=host_source, output=host_output, count=host_source.size
    ) == 0
    np.testing.assert_array_equal(host_output, host_source)

    torch.npu.set_device(0)
    source = torch.tensor([2, 5, 9], dtype=torch.int64, device="npu:0")
    output = torch.empty_like(source)
    with tempfile.TemporaryDirectory() as workdir:
        compiled = cbd.aicpu.toolchain.compile_aicpu_kernel(
            copy_values, workdir=workdir, launch_mode="interface"
        )
        # 将选中的GM字段作为Tensor传入，以便在性能报告中查看其形状和类型。
        compiled.launch(
            cbd.aicpu.current_raw_stream(0), source=source, output=output, count=source.numel()
        )
        torch.npu.synchronize()
        result = output.cpu().tolist()
        assert result == host_output.tolist()
        print(result)


if __name__ == "__main__":
    main()
```

预期结果：

```text
[2, 5, 9]
```
