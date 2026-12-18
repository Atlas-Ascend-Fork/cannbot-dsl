# export_device

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

将[@kernel](../../decorators/kernel.md)核函数导出为可在设备侧调用的Ascend C函数，供其他工程编译和调用。导出结果包含函数源码及参数描述，不包含可直接运行的二进制程序。

## 函数原型

```python
cbd.export_device(
    kernel: Callable,
    /,
    *args: object,
    arch: str = "dav-3510",
    **kwargs: object,
) -> DeviceExport
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `kernel` | 输入 | 尚未配置启动参数的核函数或绑定实例方法，按位置传入。 |
| `args` | 输入 | 按核函数参数顺序传入的规格或编译期常量。 |
| `arch` | 输入 | 目标架构，使用默认值`"dav-3510"`。 |
| `kwargs` | 输入 | 按核函数参数名提供的规格或编译期常量。`arch`是导出选项的保留名称。 |

## 返回值说明

`export_device`返回`DeviceExport`对象。`source`为设备函数源码，`manifest`为描述调用参数和编译要求的字典。

调用返回对象的`write(directory)`方法可将以下文件保存到指定目录。目录不存在时自动创建，方法返回输出目录的`pathlib.Path`对象。

| 文件 | 用途 |
| --- | --- |
| `device_callable.hpp` | 包含导出的设备函数，供外部工程编译。 |
| `manifest.json` | 描述入口、参数和编译要求，供调用方准备参数和安排执行。 |

## 约束说明

- 在普通Python代码中调用。核函数不能返回计算结果，输出通过参数写回。无需定义Host入口。
- 运行时参数支持标量和GM中的ND Tensor。Tensor的元素位宽至少为8 bit，最内维stride为1，各维stride为正，行之间不得重叠。
- 每次导出一个AIC、AIV或Mix任务。Mix任务需要一个AIC和两个AIV配合执行。不支持SIMT、通信句柄和由Host管理的性能采集。
- 外部工程须配置CANN编译环境，并将`cbd.get_include()`返回的CANNBot-DSL扩展头文件目录加入编译器的头文件搜索路径。

## 调用示例

为两个长度为64的`float32` Tensor导出复制核函数。导出前可通过`cbd.inspect_kernel(kernel)`查询核函数信息。对核函数或绑定实例方法，该接口返回的对象包含以下属性。传入其他对象时返回`None`。

| 属性 | 说明 |
| --- | --- |
| `kind` | `"function"`表示函数，`"bound_method"`表示绑定实例方法。 |
| `signature` | 核函数的参数签名。绑定实例方法的签名不包含`self`。 |
| `configured` | 是否已设置启动参数。导出时该值须为`False`。 |

```python
import cannbotdsl as cbd


@cbd.kernel
def copy_kernel(x: cbd.Tensor, out: cbd.Tensor):
    buf = cbd.Buffer(cbd.MemLoc.UB, x.dtype, cbd.make_layout((64,)))
    cbd.mem_copy(buf, x)
    cbd.mem_copy(out, buf)


# 检查核函数的参数和启动配置。
info = cbd.inspect_kernel(copy_kernel)
assert info is not None and not info.configured
assert list(info.signature.parameters) == ["x", "out"]

spec = cbd.TensorSpec((64,), cbd.dtypes.float32)
exported = cbd.export_device(copy_kernel, spec, spec)
# 将设备函数和对应的参数描述写入同一个目录。
directory = exported.write("build/copy")
assert (directory / "device_callable.hpp").is_file()
assert (directory / "manifest.json").is_file()

# 输出外部工程编译时使用的头文件搜索选项。
include_dir = cbd.get_include()
print(f"-I{include_dir}")
```
