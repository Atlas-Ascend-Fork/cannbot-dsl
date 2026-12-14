# Load3DPadding

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

为 [load3d](./load3d.md) 指定特征图边界外的单元素补值。`value`按源元素类型解释数值；`bits`直接提供该元素的存储位模式，不执行数值转换。它与通用`storage_bits`包装类型不同，不能相互替代。

## 函数原型

### 直接构造

```python
cbd.Load3DPadding(payload: int | float, storage_bits: bool) -> Load3DPadding
```

### 按数值构造

```python
cbd.Load3DPadding.value(value: int | float) -> Load3DPadding
```

### 按位模式构造

```python
cbd.Load3DPadding.bits(bits: int) -> Load3DPadding
```

使用`cbd.Load3DPadding.value(0.75)`按数值指定填充值，或使用`cbd.Load3DPadding.bits(0x3a00)`按位编码指定同一个`float16`填充值。参数也可使用核函数中计算得到的对应数值或整数编码。

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| payload | 输入 | 构造器保存的数值或单元素位模式，具体解释由storage_bits决定。 |
| storage_bits | 输入 | True按存储位模式解释，False按数值解释；与同名包装函数不是同一对象。 |
| value | 输入 | 数值补值。普通类型按源元素类型转换；FP8/HIF8的非零补值使用bits。数值零可直接使用默认配置。 |
| bits | 输入 | 单个源元素的无符号位模式。源元素位宽为b时，要求 $0\le\mathrm{bits}<2^b$。不是把一个字节重复填满所有类型，例如fp16的0.75为0x3a00。 |

## 返回值说明

返回不可变的`Load3DPadding`配置对象。

## 约束说明

只影响展开中命中边界补值的位置，不修改L1 Buffer原数据，也不清零目标分形块中所有未覆盖元素。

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
