# CompiledAicpuKernel.launch

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

`CompiledAicpuKernel.launch`在Host侧启动已经编译的AI CPU算子，并将参数传递给对应的AI CPU函数。

## 函数原型

```python
CompiledAicpuKernel.launch(
    stream_handle: int,
    **kwargs: object,
) -> int
```

`CompiledAicpuKernel`由[compile_aicpu_kernel](./compile.md)返回，不需要直接构造。

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `stream_handle` | 输入 | 有效的NPU stream整数句柄，可通过 [current_raw_stream](./current-raw-stream.md) 获取。 |
| `kwargs` | 输入 | 按参数类字段名称传入参数。标量字段传入Python整数，`interface`模式的GM字段可传入NPU `torch.Tensor`或整数设备地址；`legacy`模式仅传入已打包参数结构的设备地址`param_addr`。字段名称及值须与所选模式和参数声明对应。 |

### Tensor 参数与 profiling

以下增量能力已在Ascend 950PR验证，其他产品需按安装版本确认。

在`interface`模式下，传入Tensor对象可保留shape、dtype和format，例如`source=source`。只传`source.data_ptr()` 时仅保留地址，不能推导Tensor描述。

- Tensor必须在同一NPU上、连续且dtype与GM元素类型匹配：`I32`/`U32`/`I64`/`U64`分别对应`torch.int32`/`torch.uint32`/`torch.int64`/`torch.uint64`。
- 提交任务时，当前NPU必须与Tensor所在设备一致，且`stream_handle`必须与该设备当前TorchNPU stream的句柄一致。
- Tensor最多8维，各维大小须能用uint32表示。非NPU、非连续、超维或stream/device不匹配等情况在下发前报错；dtype不匹配抛出`TypeError`。
- 默认按`gm_in` / `gm_out`上报Tensor角色；若声明了`ProfileSpec`，只上报其选择的字段。显式选择的字段传入裸地址会抛出`TypeError`。
- 元数据上报不复制Tensor数据，也不为上报额外同步设备。调用方仍需保证缓冲区在任务执行期间有效。

需要重新编译`interface`动态库才能获得Tensor profiling上报能力；旧动态库可以沿用原启动入口，但不能因此获得缺失的上报信息。`legacy`模式不解析参数块中的Tensor。性能分析字段的配置见[AI CPU接口配置](../utils/diagnostics/profiling.md#ai-cpu接口配置)，采集示例见[AI CPU性能分析](../../guide/programming/debugging/aicpu-profiling.md)。

## 返回值说明

返回`0`表示Host侧启动调用已返回。如需排查任务下发异常，可参考CANN运行时日志。

AI CPU算子异步执行。已下发的任务可以在同一NPU stream上按顺序衔接。Host读取结果前应通过数据拷贝或同步接口等待相关任务完成。

## 约束说明

- 只能在Host侧调用，不能在`@aicpu_kernel`函数体或其他设备函数体中调用。
- `stream_handle`须由CANN或TorchNPU运行时获取。GM参数以整数设备地址传入时，调用方须确保地址有效，并与`stream_handle`对应同一NPU设备。
- 输入和输出缓冲区必须保持有效，直到对应stream完成。

## 调用示例

以下示例获取当前NPU stream，启动整数数组复制函数，并将设备输出复制到Host侧检查。

```python
import tempfile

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
        torch.testing.assert_close(output.cpu(), source.cpu())

    print("launch example passed")


if __name__ == "__main__":
    main()
```

预期结果：

```text
launch example passed
```
