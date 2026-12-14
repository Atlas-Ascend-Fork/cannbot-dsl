# 编译结果复用

反复执行同一个算子时，可以保留已取得的 `program`，也可以每次让框架按规格查找编译产物。以相同规格的第二次调用为例，两种方式都会执行本次计算，但调用前的工作不同。

| 调用方式 | 第二次调用时，框架需要做什么 |
| --- | --- |
| 直接调用 `run(x, out)` | 根据本次实际参数匹配产物 |
| 再次执行 `cbd.compile(run, spec, spec)` | 按指定规格重新匹配产物，返回可调用的程序 |
| 直接调用已取得的 `program(x, out)` | 检查本次参数是否符合程序规格，提交执行 |
| 用 `@cache` 缓存获取程序的函数 | 命中时取回已有的 `program`，再调用 `program(x, out)` |

再次调用 `cbd.compile` 时，框架可以复用随 wheel 发布的预编译产物，也可以复用内存或磁盘中的编译缓存。命中后无需重新编译。直接调用已有的 `program` 时，无需再次查找编译产物。

## 复用同一个程序对象

下面的复制算子只调用一次 `cbd.compile`。两次执行使用同一个 `program`，输入和输出都是长度为 64 的一维 `float32` Tensor。

```python
import torch
import torch_npu

import cannbotdsl as cbd


@cbd.kernel
def copy_kernel(x: cbd.Tensor, out: cbd.Tensor):
    buf = cbd.Buffer(cbd.MemLoc.UB, x.dtype, cbd.make_layout(x.shape))
    cbd.mem_copy(buf, x)
    cbd.mem_copy(out, buf)


@cbd.host
def run(x: cbd.Tensor, out: cbd.Tensor):
    copy_kernel[1](x, out)


spec = cbd.TensorSpec((64,), cbd.dtypes.float32)
program = cbd.compile(run, spec, spec)

x1 = torch.arange(64, dtype=torch.float32, device="npu")
x2 = torch.ones_like(x1)
out1 = torch.empty_like(x1)
out2 = torch.empty_like(x2)
program(x1, out1)
program(x2, out2)
```

通过 `cbd.load` 加载离线保存的程序后，也可以重复调用返回的 `program`。

## 按配置复用程序对象

调用`y = copy_tensor(x)`，可以在NPU上得到输入`x`的一份副本。本例使用包含核函数源码的 wheel，在单个 NPU 上运行，输入是连续一维 `float32` Tensor。构建wheel时，`export_copy()`分别导出长度为64和128的两个静态shape程序。

```python
from functools import cache

import torch
import torch_npu

import cannbotdsl as cbd


@cbd.kernel
def copy_kernel(x: cbd.Tensor, out: cbd.Tensor):
    buf = cbd.Buffer(cbd.MemLoc.UB, x.dtype, cbd.make_layout(x.shape))
    cbd.mem_copy(buf, x)
    cbd.mem_copy(out, buf)


@cbd.host
def run(x: cbd.Tensor, out: cbd.Tensor):
    copy_kernel[1](x, out)


@cache
def _compile(length):
    spec = cbd.TensorSpec((length,), cbd.dtypes.float32)
    return cbd.compile(run, spec, spec)


@cbd.aot.export("copy")
def export_copy():
    _compile.cache_clear()
    try:
        for length in (64, 128):
            program = _compile(length)
            program.close()
    finally:
        _compile.cache_clear()


def copy_tensor(x):
    program = _compile(x.shape[0])
    out = torch.empty_like(x)
    program(x, out)
    return out
```

`export_copy()`在构建时先清空Python函数缓存，使每个待发布的长度都能执行到`cbd.compile`。每个规格导出后关闭构建用的程序对象，退出导出函数时一并清除缓存中的引用。安装后，应用在自己的进程中调用`copy_tensor`。Python的`@cache`先按输入长度查找已取得的程序。找到后直接调用`program(x, out)`复制数据，找不到才执行`_compile`函数体。

假设安装后的模块为 `ops.copy_op`，在同一设备上交替传入长度为64和96的Tensor。

```python
import torch
import torch_npu
from ops.copy_op import copy_tensor

for i, length in enumerate((64, 96, 64, 96)):
    x = torch.full((length,), float(i), dtype=torch.float32, device="npu")
    y = copy_tensor(x)
    torch.testing.assert_close(y.cpu(), x.cpu())
```

默认配置下（`CANNBOTDSL_BINARY_MODE=prefer`），四次调用的过程如下。假设应用刚启动，框架也没有缓存长度96的编译产物。

| 调用顺序 | 输入长度 | 如何取得程序 |
| --- | --- | --- |
| 第1次 | 64 | `cbd.compile`从wheel取得长度64的程序，`@cache`保存该程序 |
| 第2次 | 96 | wheel和框架编译缓存均未命中，框架在线编译。`@cache`为长度96新增一条记录 |
| 第3次 | 64 | 命中第1次保存的记录，直接用长度64的程序复制本次输入 |
| 第4次 | 96 | 命中第2次保存的记录，直接用长度96的程序复制本次输入 |

![长度64与96反复调用时的程序获取路径对比：首次分别取自wheel与在线编译，再次均命中Python函数缓存](../../figures/copy-program-reuse.svg)

> [!NOTE]只允许使用预编译产物
> 如果应用以`CANNBOTDSL_BINARY_MODE=require`启动，长度64和128都可以从wheel取得程序。传入长度96时，框架找不到匹配的预编译二进制产物，会直接报错。

### 使用 `@cache` 后省去了哪些步骤？

以上表第4次调用为例，此时框架已缓存长度96的编译产物。是否给`_compile`加上`@cache`，决定了这次调用如何取得程序。

| 第4次调用的步骤 | 使用`@cache`，命中Python函数缓存 | 不使用`@cache`，命中框架编译缓存 |
| --- | --- | --- |
| 调用`_compile(length)` | 按长度取回已保存的`program` | 进入`_compile`函数体，重新构造`TensorSpec` |
| 调用`cbd.compile`匹配产物 | 跳过 | 按规格匹配产物，使用命中的编译缓存取得`program` |
| 后端编译 | 跳过 | 跳过 |
| 执行本次复制 | 分配输出，调用`program(x, out)` | 分配输出，调用`program(x, out)` |

缓存键应覆盖影响程序选择的配置，例如数据类型、格式或核数。需要按 NPU 分开复用程序时，可将设备编号加入缓存键。`functools.cache`会保留每种配置对应的程序，适合配置数量有限的场景。

### 使用 `@cbd.aot.compile_cache` 复用程序

`@cbd.aot.compile_cache` 是 CANNBot-DSL 提供的装饰器，用于复用编译函数返回的 `program`。和前面的 `@cache` 一样，把它加在获取程序的函数上。该函数每次执行时调用一次 `cbd.compile`，并返回得到的程序。

| **对比项** | **Python 的 `@cache`** | **CANNBot-DSL 的 `@cbd.aot.compile_cache`** |
| --- | --- | --- |
| 复用依据 | 函数参数。将影响编译结果的配置作为参数传入 | 函数的编译配置和框架识别的编译环境 |
| 运行时命中 | 直接返回已保存的 `program` | 直接返回已保存且仍可用的 `program` |
| 构建 wheel | 导出前清空函数缓存，确保本次执行到 `cbd.compile` | 构建时自动绕过函数缓存并收集发布规格 |

例如，下面的函数只按长度取得一个程序，可以使用 `@cbd.aot.compile_cache`。`run` 是本页复制算子的 Host 入口。

```python
@cbd.aot.compile_cache
def compile_copy(length):
    spec = cbd.TensorSpec((length,), cbd.dtypes.float32)
    return cbd.compile(run, spec, spec)
```

> [!NOTE]如何选择缓存方式
> 两种缓存都命中时，Python 的 `@cache` 通常能更快地取回 `program`。`@cbd.aot.compile_cache` 还会核对编译环境，检查程序是否已关闭。这里比较的是 Host 侧获取程序的耗时，不包含 NPU 执行核函数的时间。
>
> 如果函数同时返回程序和工作空间规格等信息，可以用 Python 的 `@cache`。`@cbd.aot.compile_cache` 要求函数只调用一次 `cbd.compile`，并直接返回该次编译得到的程序。

## 编译缓存

命中框架编译缓存时，可以跳过后端编译。对于从源码生成程序的常规路径，框架先构建并校验中间表示（IR），再查找编译缓存。直接复用 `program` 时，连这次 IR 构建也可以省去。

编译产物可以保存在内存或磁盘中。

| 保存位置 | 可复用范围 |
| --- | --- |
| 内存（默认启用） | 在当前进程中复用已缓存的产物 |
| 磁盘（需配置目录） | 在兼容环境中，后续进程也可复用相同编译条件下生成的产物 |

需要在后续进程中复用编译产物时，设置非空 `CANNBOTDSL_CACHE_DIR` 指定磁盘缓存目录。未设置目录时磁盘缓存不启用；设置 `CANNBOTDSL_CACHE_DISK_DISABLE=1` 可临时禁用已配置的磁盘缓存。

```bash
export CANNBOTDSL_CACHE_DIR="$HOME/.cache/cannbotdsl"
```

在线编译同一算子时，单独切换源码归档或输入 Tensor 导出可复用匹配的二进制。开启源码归档后仍会生成并写出源码。Tiling 开关决定算子库是否包含分块描述，编译时开启和关闭分别匹配各自的缓存。

## 清理缓存

排查编译结果时，可用`cbd.clear_compile_cache`清理框架的编译缓存。

```python
cbd.clear_compile_cache()                 # 清理进程内缓存
cbd.clear_compile_cache(clear_disk=True)  # 同时清理已配置的磁盘缓存
```

要清空本例中`@cache`保存的程序对象，调用`_compile.cache_clear()`。

编译缓存的容量、禁用开关和读取时机见[编译配置参考](./compiler-options.md#编译缓存)。
