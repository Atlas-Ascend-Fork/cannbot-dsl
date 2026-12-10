# @aot.export

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

`@aot.export(name)` 为编译任务指定发布名称。发布预编译的二进制产物时，[aot.build](../compilation/opkit/publication.md) 按名称收集并执行这些入口。

## 函数原型

```python
aot.export(name: str) -> Callable
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `name` | 输入 | 发布任务名称，可在构建时通过`operators`选中。 |

## 返回值说明

返回装饰器。装饰器标记并返回原函数。

## 约束说明

- 发布入口必须是无参数的普通Python函数，不能使用`async def`。导入脚本时不会执行入口函数体。
- 同一次扫描中，两个不同的 `@aot.export`入口不能使用相同的发布名称。
- 构建时，入口须通过 [aot.compile](../compilation/opkit/compile.md) 等编译调用提供产物。
- [opkit.build](../compilation/opkit/aclnn-build.md) 也可以收集该入口；与 [@opkit.aclnn](./aclnn.md) 使用相同发布名时，OpKit会先执行此编译任务，再处理ACLNN入口。

## 调用示例

将脚本保存为`publish_index.py`。示例通过 `@aot.export("write_index")` 标记编译任务，再按该名称构建并检查生成的清单。

```python
from pathlib import Path
from tempfile import TemporaryDirectory
import torch
import torch_npu
import cannbotdsl as cbd
from cannbotdsl import aot


@cbd.kernel
def write_index(out):
    i = cbd.get_block_idx()
    cbd.scalar.vec_store_bypass(out.ptr(i), i)


@cbd.host
def run(out):
    write_index[1](out)


@aot.export("write_index")
def publish():
    program = aot.compile(run, cbd.TensorSpec((1,), cbd.dtypes.int64))
    program.close()


def main():
    source = Path(__file__).resolve()
    with TemporaryDirectory() as temp:
        result = aot.build(
            collectors=source.parent, pattern=source.name, operators=["write_index"],
            target="dav-3510", output=Path(temp) / "output",
        )
        assert (result / "manifest.json").is_file()
        print("publication verified")


if __name__ == "__main__":
    main()
```

预期结果：

```text
publication verified
```
