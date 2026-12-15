# aot.build

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

`aot.build`扫描并执行 [@aot.export](../../decorators/export.md) 标记的发布入口，将预编译的二进制产物和清单写入输出目录，供Python包分发。

## 函数原型

```python
aot.build(
    *,
    collectors: str | PathLike[str],
    target: str,
    output: str | PathLike[str],
    operators: Iterable[str] | None = None,
    pattern: str = "*.py",
    jobs: int = 1,
    package: str | None = None,
) -> Path
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `collectors` | 输入 | 包含 [@aot.export](../../decorators/export.md) 发布入口脚本的扫描目录。 |
| `target` | 输入 | 目标设备型号。 |
| `output` | 输入 | 预编译二进制产物的输出目录。 |
| `operators` | 输入 | 要构建的发布入口名称列表。默认值为`None`，构建扫描到的全部入口。 |
| `pattern` | 输入 | Python文件名匹配模式，默认值为 `"*.py"`。 |
| `jobs` | 输入 | 并行编译任务数，取正整数，默认值为`1`。 |
| `package` | 输入 | 可选，指定安装后用于导入的Python包名，例如`"copy_ops"`。指定包名时，构建过程会记录发布入口信息，供后续生成Python入口模块使用。默认值为`None`。 |

## 返回值说明

返回生成目录的绝对路径，类型为`pathlib.Path`。部署时可通过 [aot.register_directory](./runtime-registration.md) 注册该目录。

## 约束说明

- 每个选中的发布入口都必须收集到编译产物。可在入口中调用 [aot.compile](./compile.md)。
- 输出目录必须是新的发布目录，不能覆盖已有产物。
- 构建场景见[工程构建](./index.md)。

## 调用示例

将脚本保存为`publish_index.py`。示例发现本文件中的发布入口，构建预编译的二进制产物并检查清单。

```python
from pathlib import Path
from tempfile import TemporaryDirectory
import torch
import torch_npu
import cannbotdsl as cbd


@cbd.kernel
def write_index(out):
    i = cbd.get_block_idx()
    cbd.scalar.vec_store_bypass(out.ptr(i), i)


@cbd.host
def run(out):
    write_index[1](out)


@cbd.aot.export("write_index")
def publish():
    program = cbd.aot.compile(run, cbd.TensorSpec((1,), cbd.dtypes.int64))
    program.close()


def main():
    source = Path(__file__).resolve()
    with TemporaryDirectory() as temp:
        result = cbd.aot.build(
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
