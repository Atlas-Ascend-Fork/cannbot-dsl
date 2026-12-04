# Int8 Channel Merge

<span id="低位宽通道合并"></span>

## 特性说明

将L0C Buffer结果量化后写入低位宽NZ目标时，相邻的源通道归入更宽的目标分形。C0表示一个分形在列方向容纳的逻辑元素数。合并改变物理分块，每个元素的逻辑列号保持不变。

## 特性约束

INT8 NZ目标使用C0=32，打包的INT4目标`int4x2`使用C0=64。目标视图须按相应的C0声明物理布局。量化通过源视图的[`convert`](../../../data-structures/tensor-types/tensor/convert.md)描述。`channel_split=True`用于FP32拆分。

## 使用示例

L0C Buffer中连续64列按每16列一组存放。写入INT8 NZ目标后，每32列组成一组。写入INT4 NZ目标后，每64列组成一组。

![64列数据在L0C Buffer、INT8 NZ和INT4 NZ中的分组](../../../../figures/matrix-low-bit-channel-merge.svg)

以下脚本取19行64列的FP32 L0C Buffer结果，以0.5为缩放系数量化为INT8，写入`C0=32`的NZ目标。GM目标矩阵的逻辑形状为(48, 192)。Host直接比较GM的原始字节，校验两个目标分组中的量化结果和写入区之外的初始值。

```python
import cannbotdsl as cbd
import torch
import torch_npu


@cbd.kernel
def store_kernel(a, b, raw):
    l1_a = cbd.Buffer(cbd.MemLoc.L1, cbd.dtypes.float16, cbd.make_layout((32, 128)))
    l1_b = cbd.Buffer(cbd.MemLoc.L1, cbd.dtypes.float16, cbd.make_layout((192, 128)))
    l0a = cbd.Buffer(cbd.MemLoc.L0A, cbd.dtypes.float16, cbd.make_layout((32, 128)))
    l0b = cbd.Buffer(cbd.MemLoc.L0B, cbd.dtypes.float16, cbd.make_layout((192, 128)))
    acc = cbd.Buffer(cbd.MemLoc.L0C, cbd.dtypes.float32, cbd.make_layout((32, 192)))
    cbd.mem_copy(l1_a, a)
    cbd.mem_copy(l1_b, b)
    cbd.mem_copy(l0a, l1_a)
    cbd.mem_copy(l0b, l1_b)
    cbd.matmul(acc, l0a, l0b, init=True)

    target = cbd.from_tensor(
        raw,
        dtype=cbd.dtypes.int8,
        layout=cbd.make_layout((48, 192)),
        physical_layout=cbd.make_layout((6, 3, 16, 32), stride=(2048, 512, 32, 1)),
        offset=64,
        data_format="nz",
    )
    src = acc[3:22, 16:80]
    dst = target[4:23, 32:96]
    cbd.mem_copy(dst, src.convert(cbd.dtypes.int8, scale=0.5))


@cbd.host
def run(a, b, raw):
    store_kernel[1](a, b, raw)


def main():
    a = (torch.arange(32 * 128).reshape(32, 128) % 37 - 18).half()
    rows = torch.arange(192)
    b = torch.zeros((192, 128), dtype=torch.float16)
    b[rows, rows % 128] = 1
    raw = torch.full((16384,), 0xA5, dtype=torch.uint8, device="npu:0")
    run(a.to("npu:0"), b.to("npu:0"), raw)
    torch.npu.synchronize()

    matrix = a.float() @ b.float().t()
    quantized = (matrix[3:22, 16:80] * 0.5).round().to(torch.int8)
    expected = torch.full((16384,), 0xA5, dtype=torch.uint8)
    # 每个列分组的跨度为64行，取第1、2组内实际写入的19行。
    groups = expected[64:64 + 6 * 64 * 32].view(6, 64, 32)
    packed = quantized.reshape(19, 2, 32).permute(1, 0, 2)
    groups[1:3, 4:23, :].copy_(packed.view(torch.uint8))
    torch.testing.assert_close(raw.cpu(), expected, rtol=0, atol=0)
    print("Int8 Channel Merge example passed")


if __name__ == "__main__":
    main()
```

预期结果：

```text
Int8 Channel Merge example passed
```
