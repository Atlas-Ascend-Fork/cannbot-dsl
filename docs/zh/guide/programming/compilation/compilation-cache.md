# 编译结果复用

同一规格的算子需要多次执行时，可以复用同一个程序对象，也可以再次调用`cbd.compile`获取程序。示例见[显式编译与程序复用](./jit-compilation.md#显式编译与程序复用)。

| 复用方式 | 省去了哪些步骤 |
| --- | --- |
| 直接调用`program(x, out)` | 无需再次查找编译产物，也无需重新编译 |
| 再次调用`cbd.compile`，命中框架编译缓存 | 仍需按规格查找编译产物，命中后无需重新编译 |

## 按配置复用程序对象

当输入长度交替变化时，可以为每种长度分别保存一个`program`。下面的复制算子在同一NPU上运行，输入为连续一维`float32` Tensor。

Python标准库的`@cache`按参数`length`保存`_compile`的返回值。再次传入相同长度时，直接取回已有的`program`，跳过`TensorSpec`的构造和`cbd.compile`的调用。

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
    # 构建时清空缓存，确保每种规格都执行 cbd.compile。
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

[构建wheel](./aot-packaging.md#构建wheel)时，`export_copy()`为长度64和128分别编译一份程序。算子包保留核函数源码。

在默认配置下，应用依次传入长度为64、96、64和96的输入。假设首次调用前，框架尚未缓存长度96的编译产物。

| 调用顺序 | 输入长度 | 如何取得程序 |
| --- | --- | --- |
| 第1次 | 64 | 从wheel加载预编译程序，`@cache`保存该程序 |
| 第2次 | 96 | wheel和框架编译缓存均未命中，在线编译后由`@cache`保存程序 |
| 第3次 | 64 | 直接复用第1次取得的程序 |
| 第4次 | 96 | 直接复用第2次取得的程序 |

![交替传入长度64和96的输入，首次分别加载预编译程序和在线编译，再次调用时直接复用对应的程序对象](../../figures/copy-program-reuse.svg)

### 选择缓存装饰器

| 对比项 | Python的`@cache` | CANNBot-DSL的[@cbd.aot.compile_cache](../../../api/utils/decorators/cache.md) |
| --- | --- | --- |
| 复用依据 | 只按函数参数查找。如果数据类型、核数等也会影响程序选择，需将它们作为参数传入 | 按函数参数、编译选项和编译环境查找 |
| 函数返回值 | 可以同时返回程序和工作空间规格等信息 | 函数须调用一次`cbd.compile`，直接返回该程序 |
| 构建算子包 | 导出前需清空已有缓存，避免跳过编译函数 | 构建时自动绕过缓存，无需调用`_compile.cache_clear()` |

两者都命中时，`@cache`通常能更快地取回程序。这里比较的是Host侧的程序查找时间，不包含NPU执行时间。

## 编译缓存

从核函数源码在线编译时，框架在生成中间表示（IR）后查找编译缓存。直接复用`program`还可以省去生成IR的步骤。

框架默认将编译产物缓存在当前进程的内存中。需要跨进程复用时，可设置[CANNBOTDSL_CACHE_DIR](../../appendix/env_vars/CANNBOTDSL_CACHE_DIR.md)启用磁盘缓存。

```bash
export CANNBOTDSL_CACHE_DIR="$HOME/.cache/cannbotdsl"
```

## 清理缓存

| 清理对象 | 调用方式 |
| --- | --- |
| `_compile`保存的程序对象 | `_compile.cache_clear()`。使用`@cbd.aot.compile_cache`时，还会关闭缓存中的程序，清理后需重新获取程序 |
| 框架编译缓存 | `cbd.clear_compile_cache()`清除进程内的编译缓存和设备函数导出缓存。传入`clear_disk=True`可同时清除已配置的磁盘缓存。详见[clear_compile_cache参数说明](../../../api/utils/compilation/host/clear-compile-cache.md#参数说明) |
