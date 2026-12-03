# opkit.build

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

`opkit.build`从DSL源码收集编译任务，按模式生成设备产物、ACLNN Host C++ 源码或Native Host静态库。生成的Host产物供后续C++/CMake工程使用。

## 函数原型

```python
opkit.build(
    *, collectors: str | PathLike[str], target: str, output: str | PathLike[str] | None = None, out_dir: str | PathLike[str] | None = None, operators: Iterable[str] | None = None,
    pattern: str = "*.py", mode: str = "all", l0: bool = False, l2: bool = False, native: bool | None = None, jobs: int | None = None,
    soc: str | None = None, group: tuple[int, ...] | None = None,
) -> Path
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `collectors` | 输入 | 用于扫描发布入口的目录。可收集 [@opkit.aclnn](../../decorators/aclnn.md) 或 [@aot.export](../../decorators/export.md) 标记的入口，具体条件见约束说明。 |
| `target` | 输入 | 目标设备型号。 |
| `output` | 输入 | 指定本次构建的输出目录，默认值为`None`。 |
| `out_dir` | 输入 | 构建工作目录。构建器按模式在其下创建产物子目录，默认值为`None`。 |
| `operators` | 输入 | 可选，算子名称筛选列表。默认值为`None`。 |
| `pattern` | 输入 | 可选，扫描Python文件的匹配模式。默认值为`'*.py'`。 |
| `mode` | 输入 | `"all"` 同时发布设备和Host产物，为默认模式；`"kernel"` 仅发布设备产物；`"host"` 仅生成Host产物；`"prepare"` 收集并降低DSL编译请求，生成待构建的IR。 |
| `l0` | 输入 | 可选，是否生成L0相关ACLNN实现，默认值为`False`（关闭）。 |
| `l2` | 输入 | 可选，是否生成L2相关ACLNN实现，默认值为`False`（关闭）。 |
| `native` | 输入 | 默认为`None`。设置为`True`且构建Host文件时，发布可重定位的Host静态库；此时`l0`、`l2`不能为`True`。 |
| `jobs` | 输入 | 并行构建任务数。可指定正整数，默认为`None`，使用构建器的默认设置。 |
| `soc` | 输入 | 可选的SoC型号字符串，用于选择`dav-9201`目标的发布子目录。默认值为`None`。 |
| `group` | 输入 | 可选的分组元组 `(count, index)`。只处理序号模`count`等于`index`的设备调用，默认值为`None`。 |


## 返回值说明

返回生成目录的绝对路径，类型为`pathlib.Path`。

## 约束说明

- `output`和`out_dir`必须且只能指定一个。
- `native`为`None`或`False`时，`mode="all"` 和`mode="host"` 至少需要一个 [@opkit.aclnn](../../decorators/aclnn.md) 入口。仅构建设备产物的`mode="kernel"` 可以只使用 [@aot.export](../../decorators/export.md)。
- `native=True`时，`"all"` 和 `"host"` 生成Native Host静态库，使用 `@aot.export`提供编译任务。`"prepare"` 也要求`native=True`。`native`开关不影响 `"kernel"` 的设备产物。
- `group`仅可用于 `"kernel"` 和 `"prepare"`，且须满足`0 <= index < count`。分组构建要求发布入口通过循环调用同一个编译工厂。
- 最终库文件的名称、链接和安装由使用这些产物的工程决定。发布方式的适用场景见 [Native与ACLNN的选择](./native-or-aclnn.md)。

## 调用示例

将脚本保存为`build_index.py`。示例使用 `@aot.export`提供设备编译任务，选择`mode="kernel"` 并检查生成的目标文件。ACLNN Host源码构建见 [@opkit.aclnn的调用示例](../../decorators/aclnn.md#调用示例)。

```python
from pathlib import Path
from tempfile import TemporaryDirectory
import opkit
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
        result = opkit.build(
            collectors=source.parent, pattern=source.name, operators=["write_index"],
            target="dav-3510", output=Path(temp) / "output",
            mode="kernel",
        )
        assert any(result.rglob("*.o"))
        print("publication verified")


if __name__ == "__main__":
    main()
```

预期结果：

```text
publication verified
```
