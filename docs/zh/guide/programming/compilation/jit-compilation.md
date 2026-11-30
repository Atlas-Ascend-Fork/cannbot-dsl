# 在线编译与调用

<span id="jit编译"></span>

<span id="直接调用"></span>
<span id="使用参数规格编译"></span>
<span id="introduction-s3"></span>
<span id="组织host调用与kernel启动"></span>
<span id="六个装饰器"></span>
<span id="每种代码能写在哪"></span>
<span id="code-generation-s6"></span>
<span id="动态参数与配置"></span>
<span id="异步执行与发布"></span>

从 Python 运行算子时，可以直接把 Tensor 传给 Host 入口。如果要用同一规格处理多组数据，也可以先取得一个可调用的程序对象，后续把每组数据传给它。下面用同一个复制算子说明这两种写法。

<span id="准备核函数与host入口"></span>

<span id="直接调用host函数"></span>

<span id="jit编译流程"></span>

## 直接调用 Host 入口

下面的核函数将一维输入 `x` 复制到输出 `out`。`run` 是它的 Host 入口。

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

`copy_tensor(x)` 分配输出，调用 `run(x, out)`，然后返回结果。

```python
import torch
import torch_npu


def copy_tensor(x):
    out = torch.empty_like(x)
    run(x, out)
    return out
```

执行到 `run(x, out)` 时，框架开始匹配程序。例如，传入长度为 64 的连续一维 `float32` Tensor，输入和输出的 shape 均为 `(64,)`、`stride` 均为 `(1,)`。框架按这些规格和当前编译配置查找产物。在默认配置下，框架依次查找Native预编译产物和编译缓存，两处都未命中才启动后端编译。

<figure class="guide-diagram guide-diagram--asc">

![直接调用Host入口时，先匹配Native预编译产物，再查编译缓存。任一命中即可提交执行，两处均未命中才进行后端编译。](../../figures/host-artifact-lookup.svg)

<figcaption>直接调用Host入口时的默认执行流程</figcaption>
</figure>

<span id="相同规格的再次调用"></span>

假设开始时没有可用产物，同一设备上连续三次调用 `copy_tensor(x)`，只改变输入长度。

| 输入长度 | 通过Host入口执行时 |
| --- | --- |
| 64 | 编译长度64的程序，执行复制 |
| 128 | 编译长度128的程序，执行复制 |
| 64 | 复用第一次的编译产物，复制本次输入 |

<span id="提前取得编译结果"></span>



<span id="声明参数规格"></span>

<span id="生成可调用程序"></span>

<span id="传入实际数据执行"></span>

<span id="输入形状与编译结果复用"></span>

<span id="使用动态维度编译"></span>

<span id="任务提交与结果读取"></span>

<span id="运行示例"></span>

传入一个长度为 64 的 NPU Tensor，调用上面的 `copy_tensor`。将结果读回 CPU 后，与输入逐元素比较。

```python
x = torch.arange(64, dtype=torch.float32, device="npu")
out = copy_tensor(x)
torch.testing.assert_close(out.cpu(), x.cpu())
```

<span id="显式编译与调用"></span>

## 按输入规格获取并调用程序

**获取程序。** 本例要多次复制长度为 64 的连续一维 `float32` Tensor。`cbd.compile(run, spec, spec)` 中，第一个 `spec` 描述输入 `x`，第二个描述输出 `out`。`cbd.compile` 返回可调用的程序对象 `program`。

```python
spec = cbd.TensorSpec((64,), cbd.dtypes.float32)
program = cbd.compile(run, spec, spec)
```

::: info 什么时候会触发在线编译？
应用执行到 `cbd.compile` 时，默认先查找匹配的 Native 预编译产物，再查找编译缓存。两处都未命中，才为这个规格编译程序。
:::

**调用程序。** 把实际的输入和输出传给 `program`，即可执行复制。下面用同一个程序处理两组长度相同、数值不同的输入。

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

::: info 说明
**使用相同规格的输入再次运行时，哪一步会匹配编译产物？**

- **直接调用 Host 入口。** 每次调用 `run(x, out)`，框架都会根据本次参数匹配产物。命中已有产物后直接执行。
- **先取得程序，再调用。** 执行 `program = cbd.compile(run, spec, spec)` 时，框架按给定规格匹配产物。保留返回的 `program` 后，每次调用 `program(x, out)` 都直接执行这个程序。如果每次运行前都重新调用 `cbd.compile(...)`，即使规格相同，也会再次匹配产物。命中时无需重新编译。
:::

需要用一个程序处理多种输入长度时，可以[用 `Dim` 声明动态维度](./jit-arguments.md#同一核函数如何处理静态和动态shape)。如果要为多组固定规格分别保留程序，可以[按配置复用程序对象](./compilation-cache.md#按配置复用程序对象)。
