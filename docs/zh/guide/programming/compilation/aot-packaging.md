# 离线编译与部署

离线编译（Ahead-of-Time Compilation，AOT）是在部署前按指定的参数规格编译算子。以复制算子为例，应用可以加载程序文件，也可以安装算子包。

- 要在另一个进程中[加载单个程序](#保存与加载单个程序)，先用`program.save`保存程序，另一个进程用`cbd.load`加载后调用`program(x, out)`。
- 要向应用[发布算子包](#构建与使用预编译算子包)，将Python接口和预编译产物打包成wheel。应用安装后，导入并调用`copy_tensor(x)`即可。

部署环境需要安装CANN和CANNBot-DSL，主机CPU架构和NPU型号应与编译目标匹配。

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

**保存程序**。调用`compile_copy()`取得程序后，用`program.save`保存到文件。

```python
program = compile_copy()
# 同时保存程序文件和配套的 .meta.json 文件。
program.save("copy_tensor_npu.so")
```

> [!NOTE]说明
> 部署时，将`copy_tensor_npu.so`和`copy_tensor_npu.so.meta.json`放在同一目录。加载时向`cbd.load`传入`.so`的路径，框架会读取与其配套的元数据文件。

**加载程序**。在存放`.so`和元数据文件的目录中运行下面的代码。用`cbd.load`加载一次，再用同一个程序复制两组不同长度的输入。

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

将复制算子发布为`copy_ops`包后，应用只需调用`copy_tensor(x)`，无需自行加载程序文件。

### 声明发布规格

`src/copy_ops/copy_impl.py`沿用[复制算子示例](#保存与加载单个程序)中的核函数`copy_kernel`和Host入口`run`。在同一目录的`copy_api.py`中，导出函数和算子接口共用`compile_copy()`声明的参数规格。

- **构建时**，`cbd.aot.build`调用`export_copy()`，预先编译一份支持长度1至1024的程序。
- **运行时**，应用调用`copy_tensor(x)`。`cbd.compile`按相同的规格查找预编译程序，`program(x, out)`执行复制。

```python
import torch
import cannbotdsl as cbd

from .copy_impl import run


def compile_copy():
    # 输入和输出共用动态维度 N，长度相同。
    length = cbd.Dim("N", min=1, max=1024)
    spec = cbd.TensorSpec((length,), cbd.dtypes.float32)
    return cbd.compile(run, spec, spec)


@cbd.aot.export("copy")
def export_copy():
    compile_copy()


def copy_tensor(x):
    program = compile_copy()
    out = torch.empty_like(x)
    program(x, out)
    return out
```

### 构建wheel

调用`cbd.aot.build`生成预编译产物。构建选项见[aot.build参数说明](../../../api/utils/compilation/opkit/publication.md#参数说明)。

```python
import cannbotdsl as cbd

cbd.aot.build(
    collectors="src/copy_ops",        # 查找 @cbd.aot.export 标记的函数。
    target="dav-3510",                # 对应 Ascend 950PR&950DT系列产品。
    output="stage/copy_ops/_native",  # 存放二进制文件和清单。
)
```

将`copy_impl.py`和`copy_api.py`放入`stage/copy_ops/`。在该目录的`__init__.py`中注册预编译产物目录，并对外提供`copy_tensor`。

```python
from pathlib import Path

import cannbotdsl as cbd

# 应用导入 copy_ops 时，注册包内的预编译产物。
cbd.aot.register_directory(Path(__file__).resolve().parent / "_native")

from .copy_api import copy_tensor
```

最后，使用项目的Python打包工具生成wheel。将`stage/copy_ops/`中的Python文件和`_native/`下的全部文件一起打包。

### 安装并调用

使用`pip`安装wheel后，应用可直接导入`copy_tensor`。

```python
import torch
import torch_npu
from copy_ops import copy_tensor

x = torch.arange(64, dtype=torch.float32, device="npu")
out = copy_tensor(x)
torch.testing.assert_close(out.cpu(), x.cpu())
```

本例中，框架根据核函数源码生成中间表示（IR），再查找匹配的预编译产物。若希望在生成IR前查找程序，可按调用规格发布。

<a id="按调用规格发布预编译产物"></a>

## 按调用规格发布预编译产物（试验）

**按调用规格发布时，可以选择是否交付核函数源码。**

运行时，`cbd.compile`根据Host入口、参数规格和SuperKernel配置查找预编译产物。找到匹配的程序后，框架直接加载，无需生成IR。SuperKernel的配置示例见[使用SuperKernel预编译程序](../advanced/superkernel.md#使用superkernel预编译程序)。

| 预编译产物匹配方式 | `cbd.aot.build`的`package`参数 | 保留核函数源码 | 隐藏核函数源码 |
| --- | --- | --- | --- |
| 按IR匹配 | 不指定 | 支持 | 不支持 |
| 按调用规格匹配（试验） | 指定Python包名 | 支持 | 支持 |

> [!CAUTION]注意
> 通过`package`按调用规格发布和加载预编译产物，以及通过`cbd.aot.generate_entry_modules`生成入口模块，均为试验特性。这些特性不保证兼容性，后续版本可能发生变更，暂不支持应用于生产环境。

### 构建预编译产物

沿用[声明发布规格](#声明发布规格)中的复制算子。调用`cbd.aot.build`时增加`package`参数，指定应用导入的Python包名`"copy_ops"`。

```python
import cannbotdsl as cbd


# 按导出函数中指定的参数规格和编译配置生成预编译产物。
cbd.aot.build(
    collectors="src/copy_ops",
    package="copy_ops",
    target="dav-3510",
    output="stage/copy_ops/_native",
)
```

构建完成后，选择要打包的Python文件。无论是否交付核函数源码，应用都通过`copy_tensor(x)`调用算子。

- **保留核函数源码**。按[构建wheel](#构建wheel)中的步骤打包原来的`copy_impl.py`和`copy_api.py`。默认情况下，找不到匹配的预编译产物时，框架可以复用编译缓存或在线编译。
- **隐藏核函数源码**。保留`copy_api.py`，用生成的入口模块替换原来的`copy_impl.py`。安装后只能使用包中已发布的程序。

<a id="隐藏核函数源码"></a>

### 隐藏核函数源码（可选）

调用`cbd.aot.generate_entry_modules`生成`generated/copy_impl.py`。该文件保留Host入口`run`，不包含核函数`copy_kernel`的实现。`copy_api.py`中的导入语句`from .copy_impl import run`无需修改。

```python
import cannbotdsl as cbd


# 将生成的模块写入新目录，保留 src/copy_ops/ 中的原始实现。
cbd.aot.generate_entry_modules("stage/copy_ops/_native", "generated", package="copy_ops")
```

参数说明见[aot.generate_entry_modules](../../../api/utils/compilation/opkit/generate-entry-modules.md#参数说明)。

按[构建wheel](#构建wheel)中的步骤打包时，将生成的`copy_impl.py`放入`stage/copy_ops/`，保留`copy_api.py`和`__init__.py`。打包时排除原实现文件、私有辅助模块和源码归档。应用的调用方式不变，见[安装并调用](#安装并调用)。

> [!CAUTION]注意
> 隐藏核函数源码后，算子无法在线编译。找不到匹配的产物时，`cbd.compile`会报错。请保留`force_jit=False`，并将[CANNBOTDSL_BINARY_MODE](../../appendix/env_vars/CANNBOTDSL_BINARY_MODE.md#使用约束)设为`prefer`（默认值）或`require`。
