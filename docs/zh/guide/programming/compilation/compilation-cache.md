# 编译结果复用

同一输入规格的多次调用，可以复用程序对象或编译产物。不同方式省去的步骤如下。

| 复用对象 | 适用场景 | 命中后的行为 |
| --- | --- | --- |
| Python进程中的程序对象 | 同一进程内反复处理符合相同规格的输入 | 直接调用已有的`program`，省去再次调用`cbd.compile` |
| 框架编译缓存 | 重复编译相同配置，且内存或磁盘中已有匹配产物 | 框架从缓存取得产物并创建程序对象，省去后端编译 |
| 随wheel发布的预编译产物 | 安装算子包后执行已发布的输入规格 | 框架从已安装的算子包取得匹配产物，省去后端编译 |

## 复用同一个程序对象

对于已定义的`@host`入口`run(x, out)`，先按规格取得程序对象，再用它处理两组输入。本例的输入和输出均为同一设备上长度为64的连续一维`float32` Tensor。

```python
import cannbotdsl as cbd

spec = cbd.TensorSpec((64,), cbd.dtypes.float32)
program = cbd.compile(run, spec, spec)
program(x1, out1)
program(x2, out2)
```

通过`cbd.load`加载离线保存的程序后，也可以按相同方式重复调用。

## 按配置复用程序对象

调用`y = copy_tensor(x)`，可以在NPU上得到输入`x`的一份副本。本例的输入是连续一维`float32` Tensor。构建wheel时，`export_copy()`分别导出长度为64和128的两个静态shape程序。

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
def _compile(length, device):
    # device 用于区分不同 NPU 的缓存记录。
    spec = cbd.TensorSpec((length,), cbd.dtypes.float32)
    return cbd.compile(run, spec, spec)


@cbd.aot.export("copy")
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

`export_copy()`在构建时先清空Python函数缓存，使每个待发布的长度都能执行到`cbd.compile`。每个规格导出后关闭构建用的程序对象，退出导出函数时一并清除缓存中的引用。安装后，应用在自己的进程中调用`copy_tensor`。Python的`@cache`先按输入长度和设备查找已取得的程序。找到后直接调用`program(x, out)`复制数据，找不到才执行`_compile`函数体。

以模块名`copy_op`为例，在同一设备上交替传入长度为64和96的Tensor。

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

### 使用 @cache后省去了哪些步骤？

以上表第4次调用为例，此时框架已缓存长度96的编译产物。是否给`_compile`加上`@cache`，决定了这次调用如何取得程序。

| 第4次调用的步骤 | 使用`@cache`，命中Python函数缓存 | 不使用`@cache`，命中框架编译缓存 |
| --- | --- | --- |
| 调用`_compile(length, device)` | 按长度和设备取回已保存的`program` | 进入`_compile`函数体，重新构造`TensorSpec` |
| 调用`cbd.compile`匹配产物 | 跳过 | 构建中间表示（IR），先查wheel，再查框架编译缓存，用命中的产物创建`program` |
| 后端编译 | 跳过 | 跳过 |
| 执行本次复制 | 分配输出，调用`program(x, out)` | 分配输出，调用`program(x, out)` |

如果数据类型、格式或核数也影响程序选择，应将它们一并作为缓存键。`functools.cache`会保留每种配置对应的程序，适合配置数量有限的场景。

## 编译缓存

框架的编译缓存可保存在内存或磁盘中。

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
