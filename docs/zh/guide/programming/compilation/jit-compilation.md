# 在线编译与调用

从Python运行算子时，可以直接把Tensor传给Host入口。如果要用同一规格处理多组数据，也可以先取得一个可调用的程序对象，后续把每组数据传给它。下面用同一个复制算子说明这两种写法。

## 直接调用Host入口

下面的核函数将一维输入`x`复制到输出`out`。`run`是它的Host入口。

```python
import cannbotdsl as cbd

@cbd.kernel
def copy_kernel(x: cbd.Tensor, out: cbd.Tensor):
    buf = cbd.Buffer(cbd.MemLoc.UB, x.dtype, cbd.make_layout(x.shape))
    cbd.mem_copy(buf, x)
    cbd.mem_copy(out, buf)


@cbd.host
def run(x: cbd.Tensor, out: cbd.Tensor):
    copy_kernel[1](x, out)
```

`copy_tensor(x)`分配输出，调用`run(x, out)`，然后返回结果。

```python
import torch
import torch_npu


def copy_tensor(x):
    out = torch.empty_like(x)
    run(x, out)
    return out
```

执行到`run(x, out)`时，框架开始匹配程序。例如，传入长度为64的连续一维`float32` Tensor，输入和输出的shape均为`(64,)`、`stride`均为`(1,)`。框架按这些规格和当前编译配置查找产物。在默认配置下，框架依次查找预编译的二进制产物和编译缓存，两处都未命中才启动后端编译。

![直接调用Host入口时，先匹配预编译二进制产物，再查编译缓存。任一命中即可提交执行，两处均未命中才进行后端编译。](../../figures/host-artifact-lookup.svg)

假设开始时没有可用产物，同一设备上连续三次调用`copy_tensor(x)`，只改变输入长度。

| 输入长度 | 通过Host入口执行时 |
| --- | --- |
| 64 | 编译长度64的程序，执行复制 |
| 128 | 编译长度128的程序，执行复制 |
| 64 | 复用第一次的编译产物，复制本次输入 |

传入一个长度为64的NPU Tensor，调用上面的`copy_tensor`。将结果读回CPU后，与输入逐元素比较。

```python
x = torch.arange(64, dtype=torch.float32, device="npu")
out = copy_tensor(x)
torch.testing.assert_close(out.cpu(), x.cpu())
```

## 显式编译与程序复用

除了直接调用Host入口，还可以在应用运行时用`cbd.compile`显式指定输入和输出的规格，取得可重复调用的程序对象`program`。框架优先复用已有的编译产物，必要时才进行在线编译。

本例的输入`x`和输出`out`都是长度为64的连续一维`float32` Tensor。下面两个`spec`分别对应`run`的参数`x`和`out`。

```python
spec = cbd.TensorSpec((64,), cbd.dtypes.float32)
program = cbd.compile(run, spec, spec)
```

> [!NOTE]什么时候会触发在线编译？
> 默认情况下，框架先查找预编译产物，再查找编译缓存。两处都未命中时，框架在线编译。
>
> 如果希望本例的`run`跳过预编译产物查找，可在`cbd.compile`前调用[run.setOpConfig](../../../api/utils/compilation/host/set-op-config.md)，设置`compile={"force_jit": True}`。此时仍可复用编译缓存。
>
> 本例只调用一次`cbd.compile`。随后两次调用`program`都直接执行同一个程序，无需再次查找产物或编译。

下面分别复制两组长度相同、数值不同的输入。

```python
x = torch.arange(64, dtype=torch.float32, device="npu")
out = torch.empty_like(x)
program(x, out)

x2 = x + 1
out2 = torch.empty_like(x2)
program(x2, out2)

torch.testing.assert_close(out.cpu(), x.cpu())
torch.testing.assert_close(out2.cpu(), x2.cpu())
```

本例把长度固定为64。传入长度为128的Tensor时，`program`会报错。要支持不同长度，可以使用[动态形状](./jit-arguments.md#同一核函数如何处理静态和动态形状)，也可以为不同长度分别保存程序，见[按配置复用程序对象](./compilation-cache.md#按配置复用程序对象)。
