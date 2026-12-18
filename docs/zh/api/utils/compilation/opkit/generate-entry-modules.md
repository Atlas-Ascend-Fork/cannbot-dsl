# aot.generate_entry_modules（试验）

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持（试验）

## 功能说明

根据预编译产物清单生成保留原Host入口名称的Python模块。发布算子包时，用生成的模块替换原实现模块，即可在不交付核函数源码的情况下调用已发布的程序。

## 函数原型

```python
cbd.aot.generate_entry_modules(
    native_root: str | PathLike[str],
    output: str | PathLike[str],
    *,
    package: str,
) -> Path
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `native_root` | 输入 | 调用[aot.build](./publication.md)并指定`package`后生成的产物目录，包含`manifest.json`。 |
| `output` | 输入 | 写入生成模块的新目录，按相对于包根目录的路径组织文件。 |
| `package` | 输入 | 构建时指定的Python包名。 |

## 返回值说明

返回生成目录的绝对路径，类型为`pathlib.Path`。

## 约束说明

> [!CAUTION]注意
> 该接口为试验特性，不保证兼容性，后续版本可能发生变更，暂不支持应用于生产环境。

- 在指定包的实现模块中定义Host入口。将应用调用的Python接口和包初始化代码与实现模块分开，替换实现模块时保留这些代码。
- `output`须为新目录。该接口仅生成入口模块，不会删除原始源码或生成wheel。
- 安装后，须先用[aot.register_directory](./runtime-registration.md)注册包内的`_native`目录。
- 生成的Host入口不支持在线编译。如果禁用预编译产物或找不到匹配的产物，调用[cbd.compile](./compile.md)会报错。

打包方法见[隐藏核函数源码](../../../../guide/programming/compilation/aot-packaging.md#隐藏核函数源码)。

## 调用示例

在`copy_ops`目录下分别编写算子实现和发布入口。

**算子实现`copy_ops/impl.py`**

```python
import cannbotdsl as cbd


@cbd.kernel
def copy_kernel(x: cbd.Tensor, out: cbd.Tensor):
    buf = cbd.Buffer(cbd.MemLoc.UB, x.dtype, cbd.make_layout((64,)))
    cbd.mem_copy(buf, x)
    cbd.mem_copy(out, buf)


@cbd.host
def run(x: cbd.Tensor, out: cbd.Tensor):
    copy_kernel[1](x, out)
```

**发布入口`copy_ops/publish.py`**

```python
import cannbotdsl as cbd
from .impl import run


@cbd.aot.export("copy")
def export_copy():
    spec = cbd.TensorSpec((64,), cbd.dtypes.float32)
    cbd.compile(run, spec, spec)
```

**构建脚本**

在`copy_ops`的上级目录运行。`generated/impl.py`对应源码中的`copy_ops/impl.py`。

```python
import cannbotdsl as cbd

# 按调用规格发布预编译产物（试验）。
root = cbd.aot.build(
    collectors="copy_ops",
    package="copy_ops",
    target="dav-3510",
    output="stage/copy_ops/_native",
)
# 生成替代实现模块，原始源码保持不变。
generated = cbd.aot.generate_entry_modules(root, "generated", package="copy_ops")
assert (generated / "impl.py").is_file()
```
