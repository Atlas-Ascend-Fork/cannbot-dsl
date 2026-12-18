# vf

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

在核函数中用`with cbd.vf(...)`声明矢量计算区域。SIMD模式下，一条矢量指令操作多个元素。SIMT模式下，多个线程分别执行区域内的代码。

## 函数原型

```python
cbd.vf(
    *,
    mode: str = "simd",
    thread: int | None = None,
    unroll: int = 1,
    outputs: Sequence | None = None,
) -> ContextManager
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `mode` | 输入 | 计算模式。默认为`"simd"`，也可指定`"simt"`。 |
| `thread` | 输入 | 混合编程时指定当前SIMT区域的线程数，取值为1～2048的编译期整数。纯SIMT核函数由Host通过[dim3](../../simt/thread/dim3.md)指定线程数。 |
| `unroll` | 输入 | 保留参数，使用默认值1。 |
| `outputs` | 输入 | 保留参数，使用默认值`None`。 |

## 返回值说明

返回用于声明计算区域的上下文管理器。

## 约束说明

不能嵌套使用`cbd.vf`。SIMD区域无需设置`thread`。

## 调用示例

将64个`float32`元素搬入UB，在SIMD区域中将每个元素乘以2。

```python
import torch
import torch_npu
import cannbotdsl as cbd


@cbd.kernel
def double_kernel(x: cbd.Tensor, out: cbd.Tensor):
    src = cbd.Buffer(cbd.MemLoc.UB, x.dtype, cbd.make_layout((64,)))
    dst = cbd.Buffer(cbd.MemLoc.UB, x.dtype, cbd.make_layout((64,)))
    cbd.mem_copy(src, x)
    with cbd.vf(mode="simd"):
        # 加载一组 64 个元素，全部参与计算。
        mask, _ = cbd.reg.update_mask(64, elem_bits=32)
        v = cbd.reg.vload(src)
        cbd.reg.vstore(dst, 0, cbd.reg.vadd(v, v, mask=mask), mask)
    cbd.mem_copy(out, dst)


@cbd.host
def run(x, out):
    double_kernel[1](x, out)


x = torch.arange(64, dtype=torch.float32, device="npu")
out = torch.empty_like(x)
run(x, out)
torch.testing.assert_close(out.cpu(), 2 * x.cpu())
```

纯SIMT模式的完整示例见[dim3](../../simt/thread/dim3.md#调用示例)。
