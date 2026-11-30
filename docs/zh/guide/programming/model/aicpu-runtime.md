# 编译与调用

本例实现一个加 1 算子。AI CPU 核函数读取全局内存（GM）中的一个整数，将加 1 的结果写回 GM。调用方通过 Python 接口 `add_one(src)` 传入当前 NPU 上形状为 `(1,)` 的 `int32` Tensor，得到同形状、同类型的输出。

<span id="定义核函数"></span>
<span id="编译与独立启动"></span>
<span id="调用任务规划接口"></span>
<span id="编译与运行"></span>
<span id="在设备上运行"></span>
<span id="aicpu-s10"></span>
<span id="独立启动接口速查"></span>
<span id="单独编译与启动"></span>
<span id="aicpu-s5"></span>
<span id="复用独立编译结果"></span>
<span id="复用编译结果"></span>

<span id="aicpu-s9"></span>
<span id="发布与打包"></span>

## 封装算子接口

`_add_one_kernel` 定义设备上的计算，`add_one` 分配输出并在当前执行流上启动核函数。

```python
from functools import lru_cache

import torch
import torch_npu

import cannbotdsl as cbd
from cannbotdsl.aicpu import aicpu_kernel, current_raw_stream, gm_in, gm_out
from cannbotdsl.aicpu.toolchain import compile_aicpu_kernel


class _AddOneArgs:
    src: gm_in(cbd.dtypes.int32)
    dst: gm_out(cbd.dtypes.int32)


@aicpu_kernel
def _add_one_kernel(args: _AddOneArgs):
    args.dst[0] = args.src[0] + 1
    return 0


@lru_cache(maxsize=1)
def _compiled_kernel():
    return compile_aicpu_kernel(_add_one_kernel)


def add_one(src: torch.Tensor) -> torch.Tensor:
    dst = torch.empty_like(src)
    program = _compiled_kernel()
    program.launch(current_raw_stream(src.device.index), src=src, dst=dst)
    return dst
```

::: info 说明
**复用编译结果。** `_compiled_kernel()` 首次调用时编译核函数，`@lru_cache(maxsize=1)` 保存这个程序供后续调用复用。

**传入 Tensor。** 框架会对输入和输出调用 `record_stream`，防止其他执行流过早复用它们的存储。
:::

<span id="在网络代码中调用"></span>

## 调用算子

应用从算子模块 `aicpu_add_one` 导入 `add_one`，传入输入 Tensor。返回的 Tensor 可以直接用于同一执行流上的后续计算。

```python
import torch
import torch_npu

from aicpu_add_one import add_one

x = torch.tensor([7], dtype=torch.int32, device="npu")
y = add_one(x)
```

<span id="在host上检查结果"></span>
<span id="aicpu-s7"></span>
<span id="在host上验证计算逻辑"></span>
<span id="在host上检查任务规划逻辑"></span>

输入为 7 时，输出为 8。可用 `assert y.cpu().item() == 8` 检查结果。

<span id="从host入口调用"></span>

::: details 从 Host 入口启动 AI CPU 核函数
在 `@cbd.host` 函数中可以直接调用 AI CPU 核函数，如下例中的 `_add_one_kernel`。

```python
@cbd.host
def run(src: cbd.Tensor, dst: cbd.Tensor):
    _add_one_kernel(src=src.ptr(0), dst=dst.ptr(0))
```
:::
