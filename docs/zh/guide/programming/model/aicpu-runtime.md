# 编译与调用

本例实现一个加 1 算子。AI CPU 核函数读取全局内存（GM）中的一个整数，将加 1 的结果写回 GM。调用方通过 Python 接口 `add_one(src)` 传入当前 NPU 上形状为 `(1,)` 的 `int32` Tensor，得到同形状、同类型的输出。

## 封装算子接口

`_add_one_kernel` 定义设备上的计算，`add_one` 分配输出并在当前执行流上启动核函数。

```python
from functools import lru_cache

import torch
import torch_npu

import cannbotdsl as cbd
import cannbotdsl.aicpu.toolchain


class _AddOneArgs:
    src: cbd.aicpu.gm_in(cbd.dtypes.int32)
    dst: cbd.aicpu.gm_out(cbd.dtypes.int32)


@cbd.aicpu.aicpu_kernel
def _add_one_kernel(args: _AddOneArgs):
    args.dst[0] = args.src[0] + 1
    return 0


@lru_cache(maxsize=1)
def _compiled_kernel():
    return cbd.aicpu.toolchain.compile_aicpu_kernel(_add_one_kernel)


def add_one(src: torch.Tensor) -> torch.Tensor:
    dst = torch.empty_like(src)
    program = _compiled_kernel()
    program.launch(cbd.aicpu.current_raw_stream(src.device.index), src=src, dst=dst)
    return dst
```

> [!NOTE]说明
> **复用编译结果。** `_compiled_kernel()` 首次调用时编译核函数，`@lru_cache(maxsize=1)` 保存这个程序供后续调用复用。
>
> **传入 Tensor。** 框架会对输入和输出调用 `record_stream`，防止其他执行流过早复用它们的存储。

## 调用算子

应用从算子模块 `aicpu_add_one` 导入 `add_one`，传入输入 Tensor。返回的 Tensor 可以直接用于同一执行流上的后续计算。

```python
import torch
import torch_npu

from aicpu_add_one import add_one

x = torch.tensor([7], dtype=torch.int32, device="npu")
y = add_one(x)
```

输入为 7 时，输出为 8。可用 `assert y.cpu().item() == 8` 检查结果。

### 从 Host 入口启动 AI CPU 核函数

在 `@cbd.host` 函数中可以直接调用 AI CPU 核函数，如下例中的 `_add_one_kernel`。

```python
@cbd.host
def run(src: cbd.Tensor, dst: cbd.Tensor):
    _add_one_kernel(src=src.ptr(0), dst=dst.ptr(0))
```
