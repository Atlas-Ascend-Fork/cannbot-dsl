# aot.register_directory

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

`register_directory`将 [aot.build](./publication.md) 生成的产物目录加入当前进程的查找路径，使后续Host调用可以复用其中已发布的编译结果。部署时可直接注册已发布的目录。

## 函数原型

```python
aot.register_directory(path: str | PathLike[str]) -> None
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `path` | 输入 | 包含预编译二进制产物及其清单的目录路径，可以是字符串或PathLike。 |

## 返回值说明

无返回值。

## 约束说明

- `path`须指向包含预编译二进制产物及其清单的目录。产物目录及其中的文件不能使用符号链接。
- 注册时只记录目录路径，不执行编译。后续查找编译结果时，框架读取产物清单，并按需读取匹配的二进制文件。

## 调用示例

将脚本保存为`register_index.py`。示例先构建预编译的二进制产物及清单，再将生成目录注册到当前进程。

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
        assert aot.register_directory(result) is None
        print("publication verified")


if __name__ == "__main__":
    main()
```

预期结果：

```text
publication verified
```
