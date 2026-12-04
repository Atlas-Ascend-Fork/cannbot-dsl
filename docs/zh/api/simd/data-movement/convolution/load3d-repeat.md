# Load3DRepeat

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

控制 [load3d](./load3d.md) 的重复展开和源窗口推进。`stride`控制源窗口间隔；目标结果按所选方向连续拼接，不等同于在目标中留下同样大小的空洞。

## 函数原型

```python
Load3DRepeat(
    *, count: int = 1, stride: int = 0, direction: str | int = "m",
) -> Load3DRepeat
```

整数参数也可传入核函数中计算得到的整数值，取值范围见参数说明。

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| count | 输入 | 可选，重复次数，0～255；0不访问数据，默认值为`1`。 |
| stride | 输入 | 可选，相邻重复的源窗口起点差，0～65535。M方向以16个M元素为单位；K方向以C0个K元素为单位。默认值为`0`，重复读取相同源窗口。 |
| direction | 输入 | 可选，`"m"`/`0`沿展开矩阵M方向推进；`"k"`/`1`沿K方向推进。默认值为`'m'`。 |

## 返回值说明

返回不可变的`Load3DRepeat`配置对象。

## 约束说明

多次展开应同时传入 [Load3DDestination](./load3d-destination.md)，并为所有重复结果预留容量；自动目标推导只适用于单次展开。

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
