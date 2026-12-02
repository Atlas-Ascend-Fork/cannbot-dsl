# 离线编译与部署

离线编译（Ahead-of-Time Compilation，AOT）是在部署前按指定规格编译算子。可以将一个程序保存为文件，在部署环境加载并执行。需要向应用发布算子时，也可以将 Python 接口和预编译产物一起打成 wheel。

部署时，Host 的 CPU 架构和 NPU 型号应与产物的编译目标匹配，并安装所需的 CANN 和 CANNBot-DSL。

两种交付方式如下图所示。

![单个程序在构建环境保存，在部署环境加载执行。对外发布时可构建 wheel，安装后调用包中的 Python 接口。](../../figures/offline-program-delivery.svg)

## 定义复制算子

以下示例将一维 Tensor `x` 复制到输出 `out`。输入长度在部署时确定，核函数根据 `x.shape[0]` 分块，每次只搬运当前块的有效元素。`compile_copy` 用同一个动态维度声明输入和输出的长度。本例的编译规格为长度 1 至 1024 的连续一维 `float32` Tensor。

```python
import cannbotdsl as cbd

@cbd.kernel
def copy_kernel(x: cbd.Tensor, out: cbd.Tensor):
    buf = cbd.Buffer(cbd.MemLoc.UB, x.dtype, cbd.make_layout((128,)))
    for t in cbd.range((x.shape[0] + 127) // 128):
        src = cbd.tile_slice(x, (128,), (t,))
        dst = cbd.tile_slice(out, (128,), (t,))
        active = buf[:src.shape[0],]
        cbd.mem_copy(active, src)
        cbd.mem_copy(dst, active)


@cbd.host
def run(x: cbd.Tensor, out: cbd.Tensor):
    copy_kernel[1](x, out)


def compile_copy():
    length = cbd.Dim("N", min=1, max=1024)
    spec = cbd.TensorSpec((length,), cbd.dtypes.float32)
    return cbd.compile(run, spec, spec)
```

## 保存与加载单个程序

**构建时**，按声明的规格编译并保存程序。

```python
program = compile_copy()
program.save("copy_tensor_npu.so")
```

> [!NOTE]说明
> 部署时，将 `copy_tensor_npu.so` 和 `copy_tensor_npu.so.meta.json` 放在同一目录。加载时向 `cbd.load` 传入 `.so` 的路径，框架会读取与其配套的元数据文件。

**部署时**，调用 `cbd.load` 一次，即可用同一个程序处理规格范围内的不同输入长度。下面用两组数据验证复制结果。

```python
import torch
import torch_npu

import cannbotdsl as cbd


program = cbd.load("./copy_tensor_npu.so")
for length in (64, 1000):
    x = torch.arange(length, dtype=torch.float32, device="npu")
    out = torch.empty_like(x)
    program(x, out)
    torch.testing.assert_close(out.cpu(), x.cpu())
```

## 通过Native算子包发布

下面以复制算子为例，`export_copy()` 供打包工具在构建时调用，`copy_tensor(x)` 供应用在安装后调用。

```python
import torch

import cannbotdsl as cbd


@cbd.kernel
def copy_kernel(x: cbd.Tensor, out: cbd.Tensor):
    buf = cbd.Buffer(cbd.MemLoc.UB, x.dtype, cbd.make_layout((128,)))
    for t in cbd.range((x.shape[0] + 127) // 128):
        src = cbd.tile_slice(x, (128,), (t,))
        dst = cbd.tile_slice(out, (128,), (t,))
        active = buf[:src.shape[0],]
        cbd.mem_copy(active, src)
        cbd.mem_copy(dst, active)


@cbd.host
def run(x: cbd.Tensor, out: cbd.Tensor):
    copy_kernel[1](x, out)


def compile_copy():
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

> [!NOTE]构建与调用
>
> - 生成的 wheel 文件包含算子的 Python 源码、预编译的 AI Core 二进制文件和产物清单。构建步骤见 [Native 编译与打包说明](https://gitcode.com/cann/cannbot-dsl/blob/master/packaging/README.md)。
> - 安装 wheel 后，从算子模块导入 `copy_tensor`，调用 `y = copy_tensor(x)` 即可取得输入 Tensor 的副本。

默认配置下，未匹配到预编译产物时可以回退到在线编译。验证发布规格时，可设置 `CANNBOTDSL_NATIVE_BINARY_MODE=require`，使缺少匹配产物的调用直接报错。
