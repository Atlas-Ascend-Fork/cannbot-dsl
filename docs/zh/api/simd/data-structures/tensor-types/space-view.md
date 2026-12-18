# view（片上存储空间）

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

将整个片上存储空间表示为`uint8`类型的Tensor，每个元素对应1字节。调用该方法不会分配新的存储空间，也不会复制数据。

支持的片上存储空间及其调用方式见[约束说明](#约束说明)。

## 函数原型

```python
view(self, *shape: int | tuple | list, dtype: DType | None = None) -> Tensor
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `shape` | 输入 | 静态形状，可逐个传入各维度的大小，也可传入一个元组或列表。各维度的乘积必须等于该空间的总字节数。 |
| `dtype` | 输入 | 默认使用`cbd.dtypes.uint8`，只支持该类型。 |

## 返回值说明

返回覆盖整个存储空间的`uint8` Tensor。在同一核函数中，多次调用同一存储空间的`view`共享底层存储。

## 约束说明

各片上存储空间的物理容量及`view`方法的调用方式如下表所示。

| 存储空间 | 容量 | 调用方式 |
| --- | --- | --- |
| UB | 256KiB | `cbd.UB.view(262144)` |
| L1 | 512KiB | `cbd.L1.view(524288)` |
| L0A | 64KiB | `cbd.L0A.view(65536)` |
| L0B | 64KiB | `cbd.L0B.view(65536)` |
| L0C | 256KiB | `cbd.L0C.view(262144)` |
| BIAS | 4KiB | `cbd.BIAS.view(4096)` |
| SSBUF | 3KiB | `cbd.SSBUF.view(3072)` |
| FBUF | 4KiB | `cbd.FBUF.view(4096)` |
| FBUF_ACT | 2KiB | `cbd.FBUF_ACT.view(2048)` |

以UB为例，`cbd.UB.view(262144)`覆盖全部256KiB。划分缓冲区时须避开预留空间。`cbd.get_mem_size("ub")`返回的248KiB已扣除默认预留的8KiB，不能用作`cbd.UB.view`的形状参数。详见[核算内存占用](../../../../guide/programming/advanced/onchip-memory.md#核算内存占用)。

选取的区域须满足后续操作的对齐和容量要求。用`Tensor.view`指定元素类型和形状，用`make_buffer`或`make_ring_buffer`将视图绑定到缓冲区。示例见[手动划分片上内存](../../../../guide/programming/advanced/onchip-memory.md#手动划分片上内存)。

## 调用示例

调用`cbd.UB.view(262144)`获取整个UB的视图，再用`ub[:256,]`选取前256字节，用于搬运64个`float32`元素。

```python
import torch
import torch_npu
import cannbotdsl as cbd


@cbd.kernel
def copy_kernel(x: cbd.Tensor, out: cbd.Tensor):
    ub = cbd.UB.view(262144)
    region = ub[:256,].view(cbd.dtypes.float32).view(64)
    buf = cbd.make_buffer(region)
    cbd.mem_copy(buf, x)
    cbd.mem_copy(out, buf)


@cbd.host
def run(x: cbd.Tensor, out: cbd.Tensor):
    copy_kernel[1](x, out)


x = torch.arange(64, dtype=torch.float32, device="npu")
out = torch.empty_like(x)
run(x, out)
torch.testing.assert_close(out.cpu(), x.cpu())
```
