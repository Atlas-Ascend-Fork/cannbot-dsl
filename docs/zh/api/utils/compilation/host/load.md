# load

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

从指定的`.so`文件加载预编译程序。加载后可直接传入实际参数执行。

## 函数原型

```python
cbd.load(so_path: str) -> ProviderCallable
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `so_path` | 输入 | 程序的`.so`文件路径。 |

## 返回值说明

返回可重复调用的程序对象。

## 约束说明

- 使用[program.save](./program-save.md)保存程序时，框架同时生成`.so`文件和`.so.meta.json`文件。两个文件须保留原文件名并存放在同一目录。例如，执行`cbd.load("copy.so")`时，框架会自动读取`copy.so.meta.json`。
- 部署环境的CPU架构、目标NPU和运行库须与程序兼容。传入的参数须符合编译时的规格。

## 调用示例

先保存复制程序，再加载并调用，检查输出与输入是否一致。

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch_npu
import cannbotdsl as cbd


@cbd.kernel
def copy_kernel(x: cbd.Tensor, out: cbd.Tensor):
    buf = cbd.Buffer(cbd.MemLoc.UB, x.dtype, cbd.make_layout((64,)))
    cbd.mem_copy(buf, x)
    cbd.mem_copy(out, buf)


@cbd.host
def run(x: cbd.Tensor, out: cbd.Tensor):
    copy_kernel[1](x, out)


spec = cbd.TensorSpec((64,), cbd.dtypes.float32)
with TemporaryDirectory() as directory:
    # 构建阶段。实际部署时将两个文件一并交付。
    program = cbd.compile(run, spec, spec)
    path = program.save(str(Path(directory) / "copy.so"))

    # 运行阶段。加载一次后可以多次调用。
    loaded = cbd.load(path)
    x = torch.arange(64, dtype=torch.float32, device="npu")
    out = torch.empty_like(x)
    loaded(x, out)
    torch.testing.assert_close(out.cpu(), x.cpu())
```
