# current_raw_stream

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

`current_raw_stream`获取当前NPU stream的整数句柄，供[CompiledAicpuKernel.launch](./launch.md)提交AI CPU算子。

## 函数原型

```python
current_raw_stream(device_id: int = 0) -> int
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `device_id` | 输入 | 可选，NPU设备编号，默认值为`0`。 |

## 返回值说明

返回当前设备stream的整数句柄。

## 约束说明

- 只能在Host侧调用。
- `device_id`必须对应当前运行环境中可用的NPU设备。
- 运行环境须安装支持获取当前NPU stream原始句柄的`torch_npu`。安装包缺少该能力时，接口会报错。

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

    print("current stream example passed")


if __name__ == "__main__":
    main()
```

预期结果：

```text
current stream example passed
```
