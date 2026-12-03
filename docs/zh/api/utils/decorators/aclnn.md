# @opkit.aclnn

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

`@opkit.aclnn(name)` 根据函数的参数注解和显式返回值声明ACLNN Host入口。[opkit.build](../compilation/opkit/aclnn-build.md) 收集该入口并编译为ACLNN Host C++ 源码。普通Python调用执行原函数。

## 函数原型

```python
opkit.aclnn(name: str) -> Callable
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `name` | 输入 | ACLNN导出名称。构建时可通过`operators`选择。 |

## 返回值说明

返回装饰器。装饰后的对象保留入口声明，可直接调用并返回原函数的结果。

## 约束说明

- 每个输入都必须有类型注解，例如`torch.Tensor`。Tensor的形状和数据类型要求可在函数体中用`assert`声明。
- 须显式返回一个或多个局部Tensor；各分支返回的输出数量须一致，输出不能直接引用输入参数或重复使用同一局部变量。
- 同一次扫描中，两个不同的 `@opkit.aclnn`入口不能使用相同的发布名称。
- 普通ACLNN源码构建可与同名 [@aot.export](./export.md) 配对。OpKit会先执行该编译任务，再处理ACLNN入口。

## 调用示例

将脚本保存为`build_copy.py`。`CopyTile`的两个同名入口分别提供设备编译任务和ACLNN Host声明。使用`mode="host"` 生成Host源码并检查算子目录中的C++ 文件。

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import opkit
import torch
import torch_npu
import cannbotdsl as cbd
from cannbotdsl import aot


@cbd.kernel
def copy_tile(x, out):
    tile = cbd.Buffer(cbd.MemLoc.UB, x.dtype, cbd.make_layout((32, 32)))
    cbd.mem_copy(tile, x)
    cbd.mem_copy(out, tile)


class Copy:
    @cbd.host
    def run(self, x, out):
        copy_tile[1](x, out)


@aot.export("CopyTile")
def export_copy():
    spec = cbd.TensorSpec((32, 32), cbd.dtypes.float32)
    program = aot.compile(Copy().run, spec, spec)
    program.close()


@opkit.aclnn("CopyTile")
def copy(x: torch.Tensor):
    assert x.ndim == 2 and x.shape[0] == 32 and x.shape[1] == 32
    assert x.dtype == torch.float32
    out = torch.empty_like(x)
    Copy().run(x, out)
    return out


def main():
    source = Path(__file__).resolve()
    with TemporaryDirectory() as temp:
        result = opkit.build(
            collectors=source.parent,
            pattern=source.name,
            operators=["CopyTile"],
            target="dav-3510",
            output=Path(temp) / "output",
            mode="host",
        )
        assert any((result / "aclnn").rglob("*.cpp"))
        print("ACLNN Host source generated")


if __name__ == "__main__":
    main()
```

预期结果

```text
ACLNN Host source generated
```
