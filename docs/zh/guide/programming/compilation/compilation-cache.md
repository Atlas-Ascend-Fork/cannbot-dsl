<span id="编译结果复用条件"></span>
<span id="重新编译条件"></span>
<span id="编译结果与执行存储"></span>
<span id="减少首次调用的编译开销"></span>
<span id="模块级缓存一份编译产物"></span>
<span id="在测试中预编译"></span>

# 编译结果复用

调用 `cbd.compile(...)` 或加载离线产物后，可以保留返回的 `program`。后续输入符合该程序的规格时，直接调用 `program(x, out)` 即可。

<span id="jit-arguments-s3"></span>
<span id="症状与对策"></span>
<span id="compiler-options-s5"></span>
<span id="jit-arguments-s4"></span>

<span id="区分程序与数据"></span>
<span id="复用一个程序对象"></span>

<span id="缓存与复用模式"></span>
<span id="内存与磁盘缓存"></span>
<span id="清空缓存"></span>

<span id="框架缓存与算子自身的缓存"></span>

<span id="按配置缓存程序对象"></span>

<span id="算子级缓存"></span>

<span id="缓存key的选择"></span>
<span id="缓存对调用开销的影响"></span>

## 按配置复用程序对象

调用 `y = copy_tensor(x)`，可以在 NPU 上得到输入 `x` 的一份副本。本例的输入是连续一维 `float32` Tensor。构建 wheel 时，`export_copy()` 分别导出长度为 64 和 128 的两个静态 shape 程序。

```python
from functools import cache

import cannbotdsl as cbd
import torch
import torch_npu
from cannbotdsl.aot import export


@cbd.kernel
def copy_kernel(x: cbd.Tensor, out: cbd.Tensor):
    buf = cbd.Buffer(cbd.MemLoc.UB, x.dtype, cbd.make_layout(x.shape))
    cbd.mem_copy(buf, x)
    cbd.mem_copy(out, buf)


@cbd.host
def run(x: cbd.Tensor, out: cbd.Tensor):
    copy_kernel[1](x, out)


@cache
def _compile(length, device):
    # device 用于区分不同 NPU 的缓存记录。
    spec = cbd.TensorSpec((length,), cbd.dtypes.float32)
    return cbd.compile(run, spec, spec)


@export("copy")
def export_copy():
    _compile.cache_clear()
    try:
        for length in (64, 128):
            program = _compile(length, torch.device("npu:0"))
            program.close()
    finally:
        _compile.cache_clear()


def copy_tensor(x):
    program = _compile(x.shape[0], x.device)
    out = torch.empty_like(x)
    program(x, out)
    return out
```

`export_copy()` 在构建时先清空 Python 函数缓存，使每个待发布的长度都能执行到 `cbd.compile`。每个规格导出后关闭构建用的程序对象，退出导出函数时一并清除缓存中的引用。安装后，应用在自己的进程中调用 `copy_tensor`。Python 的 `@cache` 先按输入长度和设备查找已取得的程序。找到后直接调用 `program(x, out)` 复制数据，找不到才执行 `_compile` 函数体。

以模块名 `copy_op` 为例，在同一设备上交替传入长度为 64 和 96 的 Tensor。

```python
import torch
import torch_npu
from ops.copy_op import copy_tensor

for i, length in enumerate((64, 96, 64, 96)):
    x = torch.full((length,), float(i), dtype=torch.float32, device="npu")
    y = copy_tensor(x)
    torch.testing.assert_close(y.cpu(), x.cpu())
```

默认配置下（`CANNBOTDSL_NATIVE_BINARY_MODE=prefer`），四次调用的过程如下。假设应用刚启动，框架也没有缓存长度 96 的编译产物。

| 调用顺序 | 输入长度 | 如何取得程序 |
| --- | --- | --- |
| 第 1 次 | 64 | `cbd.compile` 从 wheel 取得长度 64 的程序，`@cache` 保存该程序 |
| 第 2 次 | 96 | wheel 和框架编译缓存均未命中，框架在线编译。`@cache` 为长度 96 新增一条记录 |
| 第 3 次 | 64 | 命中第 1 次保存的记录，直接用长度 64 的程序复制本次输入 |
| 第 4 次 | 96 | 命中第 2 次保存的记录，直接用长度 96 的程序复制本次输入 |

<figure class="guide-diagram guide-diagram--asc">

![首次调用时，长度 64 从 wheel 取得程序，长度 96 在框架编译缓存未命中后在线编译。再次调用时，两种长度都从 Python 函数缓存直接取得程序并执行。](../../figures/copy-program-reuse.svg)

<figcaption>首次取得程序与再次执行复制的路径</figcaption>
</figure>

::: info 只允许使用预编译产物
如果应用以 `CANNBOTDSL_NATIVE_BINARY_MODE=require` 启动，长度 64 和 128 都可以从 wheel 取得程序。传入长度 96 时，框架找不到匹配的 Native 产物，会直接报错。
:::

### 使用 `@cache` 后省去了哪些步骤？

以上表第 4 次调用为例，此时框架已缓存长度 96 的编译产物。是否给 `_compile` 加上 `@cache`，决定了这次调用如何取得程序。

| 第 4 次调用的步骤 | 使用 `@cache`，命中 Python 函数缓存 | 不使用 `@cache`，命中框架编译缓存 |
| --- | --- | --- |
| 调用 `_compile(length, device)` | 按长度和设备取回已保存的 `program` | 进入 `_compile` 函数体，重新构造 `TensorSpec` |
| 调用 `cbd.compile` 匹配产物 | 跳过 | 构建中间表示（IR），先查 wheel，再查框架编译缓存，用命中的产物创建 `program` |
| 后端编译 | 跳过 | 跳过 |
| 执行本次复制 | 分配输出，调用 `program(x, out)` | 分配输出，调用 `program(x, out)` |

如果数据类型、格式或核数也影响程序选择，应将它们一并作为缓存键。`functools.cache` 会保留每种配置对应的程序，适合配置数量有限的场景。

<span id="离线程序与编译缓存"></span>

## 编译缓存

框架的编译缓存可保存在内存或磁盘中。

| 保存位置 | 可复用范围 |
| --- | --- |
| 内存（默认启用） | 在当前进程中复用已缓存的产物 |
| 磁盘（需配置目录） | 在兼容环境中，后续进程也可复用相同编译条件下生成的产物 |

需要在后续进程中复用编译产物时，在启动 Python 前设置磁盘缓存目录。

```bash
export CANNBOTDSL_CACHE_DIR="$HOME/.cache/cannbotdsl"
```

<span id="清理缓存与准备部署"></span>

## 清理缓存

排查编译结果时，可用 `cbd.clear_compile_cache` 清理框架的编译缓存。

```python
cbd.clear_compile_cache()                 # 清理进程内缓存
cbd.clear_compile_cache(clear_disk=True)  # 同时清理已配置的磁盘缓存
```

要清空本例中 `@cache` 保存的程序对象，调用 `_compile.cache_clear()`。

编译缓存的容量、禁用开关和读取时机见[编译配置参考](./compiler-options.md#编译缓存)。
