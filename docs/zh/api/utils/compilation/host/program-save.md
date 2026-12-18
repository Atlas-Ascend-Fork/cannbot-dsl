# program.save

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

将已编译的程序保存为动态库文件（`.so`）和元数据文件（`.so.meta.json`）。可在其他进程中用[load](./load.md)加载程序。

## 函数原型

```python
program.save(dst_path: str) -> str
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `dst_path` | 输入 | 目标文件路径或已有目录的路径。指定目录时，按程序符号名生成`.so`文件名。 |

## 返回值说明

返回实际保存的`.so`文件路径。

## 约束说明

- 仅支持保存具有独立动态库的有效程序。依赖已安装算子包资源的程序、携带调试信息的程序及已关闭的程序不能保存。
- 部署时将两个文件放在同一目录，保留文件名。

## 调用示例

将复制程序保存到临时目录，检查生成的两个文件。

```python
from pathlib import Path
from tempfile import TemporaryDirectory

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
    program = cbd.compile(run, spec, spec)
    path = program.save(str(Path(directory) / "copy.so"))
    assert Path(path).is_file()
    assert Path(path + ".meta.json").is_file()
```
