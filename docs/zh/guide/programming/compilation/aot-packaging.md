# 离线编译与部署

离线编译（Ahead-of-Time Compilation，AOT）是在部署前按指定的参数规格编译算子。以复制算子为例，应用可以加载程序文件，也可以安装算子包。

- 要在另一个进程中[加载单个程序](#保存与加载单个程序)，先用 `program.save` 保存程序，另一个进程用 `cbd.load` 加载后调用 `program(x, out)`。
- 要向应用[发布算子包](#构建与使用预编译算子包)，将 Python 接口和预编译产物打包成 wheel。应用安装后，导入并调用 `copy_tensor(x)` 即可。

部署环境需要安装 CANN 和 CANNBot-DSL，主机 CPU 架构和 NPU 型号应与编译目标匹配。

![单个程序在构建环境保存，在部署环境加载执行。对外发布时可构建wheel，安装后调用包中的Python接口。](../../figures/offline-program-delivery.svg)

## 保存与加载单个程序

以下示例将一维Tensor `x`复制到输出`out`。输入长度在部署时确定，核函数根据`x.shape[0]`分块，每次只搬运当前块的有效元素。`compile_copy`用同一个动态维度声明输入和输出的长度。本例的编译规格为长度1至1024的连续一维`float32` Tensor。

```python
import cannbotdsl as cbd

@cbd.kernel
def copy_kernel(x: cbd.Tensor, out: cbd.Tensor):
    buf = cbd.Buffer(cbd.MemLoc.UB, x.dtype, cbd.make_layout((128,)))
    for t in cbd.range((x.shape[0] + 127) // 128):
        src = cbd.tile_slice(x, (128,), (t,))
        dst = cbd.tile_slice(out, (128,), (t,))
        # 尾块只使用缓冲区中与输入切片等长的部分。
        active = buf[:src.shape[0],]
        cbd.mem_copy(active, src)
        cbd.mem_copy(dst, active)


@cbd.host
def run(x: cbd.Tensor, out: cbd.Tensor):
    copy_kernel[1](x, out)


def compile_copy():
    # 输入和输出共用 N，调用时两者长度一致。
    length = cbd.Dim("N", min=1, max=1024)
    spec = cbd.TensorSpec((length,), cbd.dtypes.float32)
    return cbd.compile(run, spec, spec)
```

**保存程序**。调用 `compile_copy()` 取得程序后，用 `program.save` 保存到文件。

```python
program = compile_copy()
# 同时保存程序文件和配套的 .meta.json 文件。
program.save("copy_tensor_npu.so")
```

> [!NOTE]说明
> 部署时，将`copy_tensor_npu.so`和`copy_tensor_npu.so.meta.json`放在同一目录。加载时向`cbd.load`传入`.so`的路径，框架会读取与其配套的元数据文件。

**加载程序**。在存放 `.so` 和元数据文件的目录中运行下面的代码。用 `cbd.load` 加载一次，再用同一个程序复制两组不同长度的输入。

```python
import torch
import torch_npu

import cannbotdsl as cbd


# 加载一次，后续调用复用同一个程序。
program = cbd.load("./copy_tensor_npu.so")
for length in (64, 1000):
    x = torch.arange(length, dtype=torch.float32, device="npu")
    out = torch.empty_like(x)
    program(x, out)
    torch.testing.assert_close(out.cpu(), x.cpu())
```

## 构建与使用预编译算子包

构建 wheel 时，构建工具调用导出函数生成预编译产物。应用安装 wheel 后，直接调用包提供的 Python 接口。

### 声明发布规格

本例的源码放在项目根目录下的 `src/copy_ops/`。下面两个文件组成构建 wheel 所需的算子源码。

先在 `src/copy_ops/copy_impl.py` 中实现复制算子。核函数按输入的实际长度分块，Host入口 `run` 启动核函数。

```python
import cannbotdsl as cbd


@cbd.kernel
def copy_kernel(x: cbd.Tensor, out: cbd.Tensor):
    buf = cbd.Buffer(cbd.MemLoc.UB, x.dtype, cbd.make_layout((128,)))
    for t in cbd.range((x.shape[0] + 127) // 128):
        src = cbd.tile_slice(x, (128,), (t,))
        dst = cbd.tile_slice(out, (128,), (t,))
        # 尾块只使用缓冲区中与输入切片等长的部分。
        active = buf[:src.shape[0],]
        cbd.mem_copy(active, src)
        cbd.mem_copy(dst, active)


@cbd.host
def run(x: cbd.Tensor, out: cbd.Tensor):
    copy_kernel[1](x, out)
```

接着在 `src/copy_ops/copy_api.py` 中声明输入规格和两个入口。本例发布一份支持长度1至1024的连续一维 `float32` Tensor的程序。

```python
import torch

import cannbotdsl as cbd

from .copy_impl import run


def compile_copy():
    # 输入和输出共用 N，调用时两者长度一致。
    length = cbd.Dim("N", min=1, max=1024)
    spec = cbd.TensorSpec((length,), cbd.dtypes.float32)
    return cbd.compile(run, spec, spec)


# 构建工具通过导出名 copy 找到这个函数。
@cbd.aot.export("copy")
def export_copy():
    compile_copy()


def copy_tensor(x):
    out = torch.empty_like(x)
    # 按发布时声明的规格获取程序，再传入本次输入和输出。
    program = compile_copy()
    program(x, out)
    return out
```

构建时，`cbd.aot.build` 根据导出名 `copy` 调用 `export_copy()`，为动态长度 `N` 编译一份程序。应用调用 `copy_tensor(x)` 时，`compile_copy()` 用同一个动态规格查找程序，再由 `program(x, out)` 处理本次数据。

### 构建 wheel

下面的命令和代码都从项目根目录运行。`src/copy_ops/` 存放源码，`stage/` 是构建 wheel 用的目录，最终安装的是其中的 `copy_ops` 包。

**生成预编译产物。** 从 `src/copy_ops/` 查找发布入口，为Ascend 950PR&950DT系列产品生成预编译产物，并写入 `stage/copy_ops/_native/`。

```python
import cannbotdsl as cbd


cbd.aot.build(
    collectors="src/copy_ops",  # 扫描此目录，查找 @cbd.aot.export 声明的发布入口。
    package="copy_ops",  # 安装后导入的 Python 包名。
    target="dav-3510",  # 对应 Ascend 950PR&950DT系列产品。
    output="stage/copy_ops/_native",  # 预编译产物和清单的输出目录。
)
```

**准备 wheel 中的 Python 文件。** 将算子实现 `copy_impl.py` 和应用调用接口 `copy_api.py` 复制到 `stage/copy_ops/`。

```bash
# 将 Python 文件放到与 _native 同一层，一起打包。
cp src/copy_ops/copy_impl.py src/copy_ops/copy_api.py stage/copy_ops/
```

接着新建 `stage/copy_ops/__init__.py`，写入下面的代码。这个文件会随 wheel 安装。应用执行 `from copy_ops import copy_tensor` 时，Python 先执行这个文件。它将同一包目录下的 `_native/` 注册给 CANNBot-DSL，再从 `copy_api.py` 导出 `copy_tensor`。

```python
from pathlib import Path

import cannbotdsl as cbd

# 用安装后的包位置找到 _native，与应用的工作目录无关。
artifact_dir = Path(__file__).resolve().parent / "_native"
cbd.aot.register_directory(artifact_dir)

# 让应用可以直接从 copy_ops 导入 copy_tensor。
from .copy_api import copy_tensor
```

**生成 wheel。** 在 `stage/` 中准备项目的 Python 打包配置，例如 `pyproject.toml`。打包时应包含整个 `copy_ops`，包括 `_native/` 下的全部文件。根据产物支持的主机平台设置 wheel 的平台标签，例如 Linux x86_64 使用 `linux_x86_64`。配置完成后，在项目根目录运行下面的命令，wheel 将写入 `stage/dist/`。

```bash
# 读取 stage/ 中的打包配置，将 wheel 写入 stage/dist/。
python -m build --wheel --outdir stage/dist stage
```

### 安装并调用

在部署环境中，用 `pip` 安装生成的 wheel。请将下面的示例文件名替换为实际生成的文件名。

```bash
# 使用实际生成的 wheel 文件名。
python -m pip install stage/dist/copy_ops-0.1.0-py3-none-linux_x86_64.whl
```

安装后，在应用代码中导入 `copy_tensor`。下面用一个 NPU Tensor 验证复制结果。

```python
import torch
import torch_npu

from copy_ops import copy_tensor


x = torch.arange(64, dtype=torch.float32, device="npu")
out = copy_tensor(x)
# 在 CPU 上比较复制结果与原输入。
torch.testing.assert_close(out.cpu(), x.cpu())
```

> [!NOTE]动态规格如何匹配
> 本例的 `cbd.compile` 使用长度范围为 1～1024 的动态规格，`program(x, out)` 接收长度为 64 的实际 Tensor。若把 `compile_copy()` 中的规格改成静态长度 64，框架会查找静态长度 64 的产物。即使 64 落在动态范围内，这两种编译规格也不同。

### 发布不含核函数源码的 wheel

前面的构建方式会把核函数源码和预编译产物一起打进 wheel。如果希望交付时省去核函数源码，可以用框架生成的 Host 入口替换原来的 `copy_impl.py`。

| **对比项** | **包含核函数源码** | **不包含核函数源码** |
| --- | --- | --- |
| wheel 中的 `copy_impl.py` | 包含核函数和 Host 入口 | 由框架生成，提供加载预编译程序的 Host 入口 |
| 应用调用方式 | `copy_tensor(x)` | `copy_tensor(x)` |
| 找不到匹配的预编译产物 | 默认模式下继续查找编译缓存，未命中时在线编译 | 报错 |

两种 wheel 都保留 Python 调用接口和预编译产物。要发布不含核函数源码的 wheel，在打包前从项目根目录运行以下代码。

```python
import cannbotdsl as cbd


# 根据已发布的产物清单生成 generated/copy_impl.py。
cbd.aot.generate_entry_modules("stage/copy_ops/_native", "generated", package="copy_ops")
```

将生成的入口复制到 `stage/copy_ops/`，替换其中的 `copy_impl.py`。接着用前面的命令生成 wheel。

```bash
# 用生成的 Host 入口替换打包目录中的核函数源码文件。
cp generated/copy_impl.py stage/copy_ops/copy_impl.py
```

各模式的行为见[CANNBOTDSL_BINARY_MODE](../../appendix/env_vars/CANNBOTDSL_BINARY_MODE.md)。
