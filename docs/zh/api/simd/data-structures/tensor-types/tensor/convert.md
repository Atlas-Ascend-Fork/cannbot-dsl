# convert

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

在L0C Buffer结果搬出时执行类型转换、缩放和可选激活，用法为`mem_copy(dst, src.convert(...))`。需要多个输出时，分别配置转换参数并调用`mem_copy`。

支持`offset`、`negative_scale`、`relu_limit`。`negative_scale`按原累加值是否为负选择独立系数，并非先乘scale再乘一个负半轴斜率；`relu_limit`则先对原累加值做ReLU，转换后再上限截断。与`src.relu()` 不同，它还包含输出阈值。

令x为`src`的累加元素、s为scale、a为negative_scale，负分支模式在输出转换前计算：

$$
z=\begin{cases}ax,&x<0,\\sx,&x\ge0.\end{cases}
$$

标量INT8/UINT8量化中，offset加在缩放结果舍入并限制到有符号9位之后，再按输出类型饱和：

$$
y=\operatorname{sat}_{\mathrm{dtype}}\!\left(\operatorname{clip}_{[-256,255]}(\operatorname{round}_{\mathrm{even}}(sx))+\mathrm{offset}\right).
$$

`relu_limit`模式先取$\max(x,0)$，再按缩放、量化规则计算输出，最后取与阈值的较小值。scale为负时输出仍可能为负，不应把它理解成对最终输出做$\operatorname{clamp}(0,\mathrm{limit})$。

## 函数原型

```python
convert(
    self, dtype: DType, *,
    scale: float | Tensor | None = None,
    offset: int = 0,
    negative_scale: float | Tensor | None = None,
    relu_limit: float | StorageBits | None = None,
    rounding_mode: str | None = None,
) -> Tensor
```

标量scale/negative_scale接受Python数值或DSL float32标量；offset接受Python整数或DSL int64标量。数值relu_limit接受Python数值或DSL float32标量。

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| self | 输入 | L0C Buffer累加结果Tensor，常用float32或int32。源数据及参数表在对应的`mem_copy`执行时读取。 |
| dtype | 输入 | 目的元素类型，必须与mem_copy目标一致。offset支持int4x2、int8和uint8；relu_limit支持float16、bfloat16、int4x2、int8、uint8、float8_e4m3fn、hifloat8，不支持float32。具体类型组合还须满足累加类型和搬运目标的转换能力。 类型见[DType](../../data-types.md)。 |
| scale | 输入 | 可选，标量缩放系数，或逐输出通道的编码量化表；表格式见[量化参数表格式](#量化参数表格式)。不启用量化控制时省略表示普通类型转换；使用激活或偏移控制而省略scale时默认系数为1.0。默认值为`None`。 |
| offset | 输入 | 可选，标量量化输出偏移，默认值为`0`。int4x2输出取值范围为[-16, 15]，int8/uint8输出取值范围为[-256, 255]。与量化表一起使用时不得另传非零或动态偏移，表内已含偏移。 |
| negative_scale | 输入 | 可选，对原始值小于0的L0C Buffer结果使用的独立缩放系数；可传入标量，对所有负值使用同一系数，也可传入逐输出通道参数表，分别缩放各通道的负值。该能力不限定卷积场景。<br>默认值为`None`，不单独处理负值。支持数值或位于L1 Buffer/FBUF_ACT的`Tensor`；参数表须为连续`float32[N]`，每项对应一个输出通道，N须覆盖输出列数且为1～512。L1 Buffer表自动暂存时长度须为64B的整数倍、源起点按32B对齐；FBUF_ACT表起点须按64B对齐。表可从GM经L1 Buffer准备，或用`mem_copy`显式搬入FBUF_ACT后复用。 |
| relu_limit | 输入 | 可选，输出上限，必须在目的类型中为正且有限；整数输出阈值必须为整数且不超过类型最大值。FP8/HIF8必须用 [storage_bits](./storage-bits.md) 提供有效单元素编码；FP16/BF16/INT4/INT8/UINT8也可使用编码。默认值为`None`。 |
| rounding_mode | 输入 | 可选，默认值为`None`，使用转换的默认舍入方式。支持`"half_away"`和`"hybrid"`，用于L0C Buffer的float32转换为hifloat8。 |

### 量化参数表格式

`scale`传入Tensor时，使用逐输出通道的编码量化表，每个通道对应一个64位编码项，通常以`int32[2*N]` 存放，N为表项数。它不是直接存放缩放系数的`float32[N]` 数组。

| 编码字段 | 含义 |
| --- | --- |
| 低32位 | FP32缩放系数的位编码。 |
| 第37～45位 | INT8输出偏移，采用有符号9位编码。 |
| 第46位 | 选择有符号输出。 |

浮点输出示例可将每项的高32位清零。表从GM搬到L1 Buffer后可作为`scale`传入，也可先通过`mem_copy`显式搬入FBUF后复用；FBUF目标起点须按128B对齐。将量化表由L1 Buffer搬入FBUF时，每个搬运burst的长度须为128B的整数倍，应相应补齐量化表及其实际分配空间。建议将补齐区初始化为0；补齐区随量化表一起搬运至FBUF，但不参与有效输出通道的量化。使用前须完成参数表初始化，并保持有效直至搬运完成。

此编码表与`negative_scale`使用的连续FP32系数表不同，两者及其存储位置FBUF、FBUF_ACT不能互换。

## 返回值说明

返回供`mem_copy`用作搬运源的Tensor，转换在对应的搬运过程中执行。

## 约束说明

- `negative_scale`与`relu_limit`不能在同一次`convert`调用中同时启用。
- L0C Buffer源数据、量化表及负值缩放系数表须保持有效，直到对应的`mem_copy`完成。多个输出可以使用同一L0C Buffer源，但须分别传入各自的转换参数。
- 不把本接口用于任意GM/UB上的逐元素转换；本页描述的是L0C Buffer结果搬出路径。

## 调用示例

以下完整示例通过矩阵乘法生成正负累加值，分别验证INT8偏移、独立负分支系数、FBUF_ACT表和两种阈值表达方式。

<!-- example: convert_example.py -->

```python
import torch
import torch_npu
import cannbotdsl as cbd

class Output:
    def __init__(self, mode):
        self.mode = mode

    @cbd.kernel
    def compute(self, x, w, alpha, y):
        xl = cbd.Buffer(cbd.MemLoc.L1, cbd.dtypes.float16, cbd.make_layout((16, 32)))
        wl = cbd.Buffer(cbd.MemLoc.L1, cbd.dtypes.float16, cbd.make_layout((32, 32)))
        a = cbd.Buffer(cbd.MemLoc.L0A, cbd.dtypes.float16, cbd.make_layout((16, 32)))
        b = cbd.Buffer(cbd.MemLoc.L0B, cbd.dtypes.float16, cbd.make_layout((32, 32)))
        c = cbd.Buffer(cbd.MemLoc.L0C, cbd.dtypes.float32, cbd.make_layout((16, 32)))
        cbd.mem_copy(xl, x)
        cbd.mem_copy(wl, w)
        cbd.mem_copy(a, xl)
        cbd.mem_copy(b, wl)
        cbd.matmul(c, a, b)
        if self.mode == "offset":
            cbd.mem_copy(y, c.convert( cbd.dtypes.int8, scale=0.5, offset=-3))
        elif self.mode == "negative":
            cbd.mem_copy(y, c.convert( cbd.dtypes.float16, scale=0.5, negative_scale=0.25))
        elif self.mode == "table" or self.mode == "space":
            al = cbd.Buffer(cbd.MemLoc.L1, cbd.dtypes.float32, cbd.make_layout((32,)), data_format="nd")
            af = (cbd.Buffer(cbd.MemLoc.FBUF_ACT, cbd.dtypes.float32, cbd.make_layout((32,)), data_format="nd")
                  if self.mode == "table" else
                  cbd.make_buffer(cbd.FBUF_ACT.view(2048)[64:192,].view(dtype=cbd.dtypes.float32).view(32)))
            cbd.mem_copy(al, alpha)
            cbd.mem_copy(af, al)
            cbd.mem_copy(y, c.convert( cbd.dtypes.float16, scale=0.5, negative_scale=af))
        elif self.mode == "clip":
            cbd.mem_copy(y, c.convert( cbd.dtypes.float16, scale=0.5, relu_limit=6.0))
        else:
            cbd.mem_copy(y, c.convert( cbd.dtypes.float16, scale=0.5, relu_limit=cbd.storage_bits(0x4600)))

    @cbd.host
    def run(self, x, w, alpha, y):
        self.compute[1](x, w, alpha, y)

def main():
    assert torch.npu.is_available(), "NPU is required"
    x = (torch.arange(512).reshape(16, 32) % 19 - 9).half()
    w = (torch.arange(1024).reshape(32, 32) % 17 - 8).half()
    alpha = 2.0 ** -(torch.arange(32) % 4 + 1).float()
    product = x.float() @ w.float().T
    for mode in ("offset", "negative", "table", "space", "clip", "clip_bits"):
        dtype = torch.int8 if mode == "offset" else torch.float16
        y = torch.empty((16, 32), dtype=dtype, device="npu")
        Output(mode).run(x.npu(), w.npu(), alpha.npu(), y)
        torch.npu.synchronize()
        if mode == "offset":
            ref = ((product * 0.5).round().clamp(-256, 255) - 3).clamp(-128, 127)
        elif mode in ("negative", "table", "space"):
            ref = torch.where(product < 0, product * (0.25 if mode == "negative" else alpha), product * 0.5)
        else:
            ref = (product.clamp_min(0) * 0.5).clamp_max(6)
        torch.testing.assert_close(y.cpu(), ref.to(dtype), rtol=0, atol=0)
    print("convert example passed (6 scenarios)")

if __name__ == "__main__":
    main()
```
<!-- end-example -->

预期结果：

```text
convert example passed (6 scenarios)
```
