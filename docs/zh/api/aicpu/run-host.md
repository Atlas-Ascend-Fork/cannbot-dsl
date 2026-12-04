# Kernel.run_host

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

`run_host`在Host侧执行`@aicpu_kernel`函数，用于在启动设备算子前检查计算结果。结果写入传入的Host输出缓冲区。

## 函数原型

```python
Kernel.run_host(**kwargs: object) -> int
```

`Kernel`表示`@aicpu_kernel`返回的函数句柄。

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `kwargs` | 输入/输出 | 按参数类字段名称传入参数。所有声明的标量字段均为必选，传入Python整数。GM输入传入可读取的Host缓冲区，GM输出传入可写的Host缓冲区。省略GM字段时，该字段按空指针处理。 |

## 返回值说明

返回整型状态值。函数未显式返回状态值时，返回`0`。计算结果原地写入传入的GM输出缓冲区。

## 约束说明

函数访问GM字段时，调用方须为该字段提供有效的Host缓冲区，并确保缓冲区覆盖访问的元素范围。

## 调用示例

以下示例先使用`run_host`生成参考结果，再启动设备算子并比较两条执行路径的输出。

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
    golden = np.zeros_like(host_source)
    assert copy_values.run_host(
        source=host_source,
        output=golden,
        count=host_source.size,
    ) == 0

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
        torch.testing.assert_close(output.cpu(), torch.from_numpy(golden))

    print("run_host example passed")


if __name__ == "__main__":
    main()
```

预期结果：

```text
run_host example passed
```
