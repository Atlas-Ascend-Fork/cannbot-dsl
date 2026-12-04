# Load3DDestination

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

显式描述 [load3d](./load3d.md) 结果在目标中的存放间距和起点。用于重复展开、非自动推导的数据类型或自定义目标放置；不改变源窗口，也不分配目标存储。

## 函数原型

```python
Load3DDestination(
    *, k_stride_fractals: int, m_start_fractals: int = 0,
) -> Load3DDestination
```

整数参数也可传入核函数中计算得到的整数值，取值范围见参数说明。

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| k_stride_fractals | 输入 | 目标K方向的分形块间距，0～65535，单位为512字节分形块。常规fp16 NZ矩阵按其实际物理间距设置，不按源矩阵宽度猜测。 |
| m_start_fractals | 输入 | 可选，相对目标Tensor起点的M方向分形块偏移，0～65535，单位为512字节，默认值为`0`。 |

## 返回值说明

返回不可变的`Load3DDestination`配置对象。

## 约束说明

目标间距和起点须与目标Tensor的实际存储布局一致。目标容量须覆盖全部重复搬运，以及转置和起点偏移后的写入范围；未写入的位置保持原值，读取前须先初始化。

## 调用示例

以下示例展开L1 Buffer特征图，通过单位矩阵乘法读回结果并校验。

```python
import cannbotdsl as cbd
import torch
import torch_npu

@cbd.kernel
def kernel(src, eye, out):
    fmap = cbd.Buffer(cbd.MemLoc.L1, cbd.dtypes.float16, cbd.make_layout((256,)), data_format="nd")
    identity = cbd.Buffer(cbd.MemLoc.L1, cbd.dtypes.float16, cbd.make_layout((16, 16)))
    a = cbd.Buffer(cbd.MemLoc.L0A, cbd.dtypes.float16, cbd.make_layout((16, 16)))
    b = cbd.Buffer(cbd.MemLoc.L0B, cbd.dtypes.float16, cbd.make_layout((16, 16)))
    c = cbd.Buffer(cbd.MemLoc.L0C, cbd.dtypes.float32, cbd.make_layout((16, 16)))
    cbd.mem_copy(fmap, src)
    cbd.mem_copy(identity, eye)
    cbd.load3d(a, fmap,
        feature=cbd.Load3DFeatureMap(height=2, width=8, channels=16),
        window=cbd.Load3DWindow(m_extent=16, k_extent=16),
        destination=cbd.Load3DDestination(k_stride_fractals=1),
        repeat=cbd.Load3DRepeat(count=1), padding=cbd.Load3DPadding.value(0))
    cbd.mem_copy(b, identity)
    cbd.matmul(c, a, b, init=True)
    cbd.mem_copy(out, c)

@cbd.host
def launch(src, eye, out):
    kernel[1](src, eye, out)

def main():
    matrix = torch.arange(256, dtype=torch.float16).reshape(16, 16)
    # One C1 plane: (C1, H, W, C0) = (1, 2, 8, 16).
    src = matrix.flatten().to("npu:0")
    eye = torch.eye(16, dtype=torch.float16, device="npu:0")
    out = torch.empty((16, 16), dtype=torch.float32, device="npu:0")
    launch(src, eye, out)
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu(), matrix.float(), rtol=0, atol=0)
    print("load3d example passed")

if __name__ == "__main__":
    main()
```

预期结果：

```text
load3d example passed
```
