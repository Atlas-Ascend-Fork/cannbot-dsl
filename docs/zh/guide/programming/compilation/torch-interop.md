# 算子接口与调用

可以将算子封装成 Python 函数。调用方传入 PyTorch Tensor，函数负责分配输出、调用 Host 入口并返回计算结果。

## 组织算子接口

下面的复制算子接收一个长度为 64 的一维 `float32` NPU Tensor。调用方只需传入 `x`，由 `copy_tensor` 分配输出 `out`，并将输入和输出一起传给 Host 入口 `run`。

```python
import torch
import torch_npu
import cannbotdsl as cbd

@cbd.kernel
def copy_kernel(x: cbd.Tensor, out: cbd.Tensor):
    buf = cbd.Buffer(cbd.MemLoc.UB, x.dtype, cbd.make_layout(x.shape))
    cbd.mem_copy(buf, x)
    cbd.mem_copy(out, buf)


@cbd.host
def run(x: cbd.Tensor, out: cbd.Tensor):
    copy_kernel[1](x, out)


def copy_tensor(x):
    out = torch.empty_like(x)
    # 提交复制任务，结果由核函数写入 out。
    run(x, out)
    return out
```

核函数把结果写入 `out`。`copy_tensor` 返回的就是这个 Tensor。需要临时保存中间结果时，也可以由 Python 函数分配工作空间，再通过 Host 入口传给核函数。

## Tensor参数与数据类型

使用PyTorch NPU Tensor前，需要导入`torch_npu`注册NPU后端。输入所在设备、形状、`stride`和类型应满足算子及编译参数规格的要求；只有要求连续输入的实现，才应将连续性作为接口限制。

常见数据类型的对应关系如下：

| DSL数据类型 | PyTorch侧表示 |
| --- | --- |
| `float16`、`bfloat16`、`float32` | `torch`中的同名类型 |
| `float8_e4m3fn`、`float8_e5m2` | `torch`中的同名类型 |
| `float8_e8m0` | `torch.float8_e8m0fnu`，或使用约定的字节表示 |
| `hifloat8` | 使用约定的字节表示 |
| `fp4x2_e2m1`、`fp4x2_e1m2` | 使用`torch.int8`或`torch.uint8`保存打包字节 |

按字节传递低精度数据时，调用方必须按算子约定准备实际编码和存储格式。例如，逻辑形状为`(16, 64)`的FP4输入包含1024个4位元素，可由`(16, 32)`的8位Tensor保存。FP4的编码见[浮点数据类型](../../appendix/data-types.md#低精度浮点格式)。

Tensor列表可使用[TensorListSpec](../../../api/utils/compilation/specs/tensor_list_spec.md)描述，结构化参数可使用`StructSpec`。参数声明方法见[参数规格与形状](./jit-arguments.md)。

## 准备输出与工作空间

输出用于保存算子结果，工作空间用于保存计算过程中的中间数据。两者通常由Host侧调用代码分配，并作为GM Tensor传入DSL程序。

| 项目 | 处理原则 |
| --- | --- |
| 形状与容量 | 根据Tiling和实际中间数据确定，并计入对齐与补齐 |
| 数据类型 | 根据保存的数据选择；可以是部分和、量化数据、缩放因子或其他中间结果 |
| 初始值 | 完整覆盖后再读取的区域无需预先清零；依赖初值的累加或同步状态需按协议初始化 |
| 使用期间 | 在设备任务使用期间保持底层存储有效 |
| 并发调用 | 输出和中间数据需使用互不冲突的存储，或建立正确的复用依赖 |

可以将程序对象和工作空间的规格一起缓存。执行时再按规格为本次调用分配输出和工作空间，避免并发任务写入同一片存储。

允许调用方提供工作空间时，应检查容量、类型、设备和布局。只读辅助数据则可按形状、类型和设备缓存。

## 执行流与结果读取

在同一执行流（Stream）上，后续算子可以直接使用前一个算子返回的 Tensor。

下面的代码在同一执行流上先复制 `x`，再给复制结果的每个元素加 1。

```python
x = torch.arange(64, dtype=torch.float32, device="npu")
y = copy_tensor(x)
z = y + 1  # 同一执行流上的加法会在复制完成后读取 y。
result = z.cpu()  # 默认阻塞复制，返回后 CPU 可读取结果。
```

| 后续操作 | 处理方式 |
| --- | --- |
| 同一流上的设备计算 | 按流内顺序提交，不必在每个算子后等待设备完成 |
| 不同流访问同一数据 | 使用事件或流同步建立依赖 |
| 复制到 CPU | 默认情况下，`z.cpu()` 返回后即可在 CPU 上读取结果 |
| 设备调试输出回读 | 按相应调试接口要求等待完成 |

含NPU Tensor的DSL调用可根据Tensor确定设备，并使用对应的当前执行流。AI CPU显式启动所需的流句柄在[AI CPU编译与调用](../model/aicpu-runtime.md)中介绍。

将算子用于图模式时，还需声明构图所需的输出规格，见[算子入图](../advanced/graph-integration.md)。
