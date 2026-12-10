# FP32 Channel Split

<span id="fp32通道拆分"></span>

## 特性说明

对NZ结构的FP32源`Tensor`搬出，`channel_split`控制目标`Tensor`的**物理分块**：开启时，每个16×16的L0C Buffer源块沿 -1维度拆成两个16×8的目标块；关闭时，目标按16×16块存放。

## 特性约束

源、目标须均为FP32，目标须声明为NZ。显式通道拆分限单目标。`channel_split`的取值须与目标物理布局匹配。

| `channel_split` | 行为 |
| --- | --- |
| `None` | 按目标`Tensor`的`layout`选择：内轴C0=8时拆分，显式声明为C0=16时不拆分。 |
| `True` | 每个16×16源块拆为两个C0=8的目标块，要求目标`Tensor`采用标准FP32 NZ布局。 |
| `False` | 按源块原样搬出，要求目标`Tensor`采用C0=16的布局。 |

在FP32原值写回GM时，显式指定`channel_split=False`要求有效列数为16的整数倍。按有效列数判断，目标预留的补齐列不计入。

## 使用示例

<a id="fp32-通道拆分示例"></a>

下图以64行、32列的矩阵为例。开启`channel_split`后，每个16×16的源块沿列拆成两个16×8的目标块：前8列写入一块，后8列写入另一块。矩阵仍为64行、32列。

![FP32通道拆分，无尾部无效数据](../../../../figures/fixpipe_channel_split.svg)

下图中的矩阵有24列。前16列拆成两个8列宽的目标块，剩余8列写入第三个目标块。源块中灰色的8列超出了矩阵的有效范围。

![FP32通道拆分，源端有无效数据](../../../../figures/fixpipe_channel_split_with_dirty.svg)

以下代码演示第一张图中的拆分方式。矩阵大小为128×128，每个源块的16列都有效。代码通过`channel_split=True`将FP32结果写入GM，再按每块8列的布局还原矩阵，与矩阵乘法的结果比较。

```python
import cannbotdsl as cbd
import torch
import torch_npu
from cannbotdsl.tensor import make_pointer


@cbd.kernel
def channel_split_kernel(a, b, out_addr: cbd.dtypes.uint64):
    shape = (128, 128)
    l1_a = cbd.RingBuffer(cbd.MemLoc.L1, cbd.dtypes.float16,
                         cbd.make_layout(shape), depth=1).next_write()
    l1_b = cbd.RingBuffer(cbd.MemLoc.L1, cbd.dtypes.float16,
                         cbd.make_layout(shape), depth=1).next_write()
    l0a = cbd.RingBuffer(cbd.MemLoc.L0A, cbd.dtypes.float16,
                        cbd.make_layout(shape), depth=1).next_write()
    l0b = cbd.RingBuffer(cbd.MemLoc.L0B, cbd.dtypes.float16,
                        cbd.make_layout(shape), depth=1).next_write()
    l0c = cbd.RingBuffer(cbd.MemLoc.L0C, cbd.dtypes.float32,
                        cbd.make_layout(shape), depth=1).next_write()
    gm_nz = cbd.make_tensor(
        make_pointer(cbd.dtypes.float32, out_addr, cbd.MemLoc.GM),
        cbd.make_layout(shape, stride=(128, 1)), data_format="nz"
    )

    cbd.mem_copy(l1_a, a)
    cbd.mem_copy(l1_b, b)
    cbd.mem_copy(l0a, l1_a)
    cbd.mem_copy(l0b, l1_b)
    cbd.matmul(l0c, l0a, l0b, init=True)
    cbd.mem_copy(gm_nz, l0c, options=cbd.copy_options(channel_split=True))


@cbd.host
def channel_split_copy(a, b, out_addr: cbd.dtypes.uint64):
    channel_split_kernel[1](a, b, out_addr)


def main():
    a_cpu = torch.randn((128, 128), dtype=torch.float16) * 0.125
    b_cpu = torch.randn((128, 128), dtype=torch.float16) * 0.125
    a, b = a_cpu.to("npu:0"), b_cpu.to("npu:0")
    raw = torch.empty(128 * 128, dtype=torch.float32, device="npu:0")
    channel_split_copy(a, b, raw.data_ptr())
    torch.npu.synchronize()
    result = raw.cpu().view(16, 8, 16, 8).permute(1, 2, 0, 3).reshape(128, 128)
    torch.testing.assert_close(result, a_cpu.float() @ b_cpu.float().t(),
                               rtol=1e-3, atol=1e-3)
    print("channel_split example passed")


if __name__ == "__main__":
    main()
```

预期结果：

```text
channel_split example passed
```

NZ原始输出还原后与矩阵乘结果一致。
