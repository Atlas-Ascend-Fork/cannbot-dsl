# vcast_exp_sub

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

根据`mask`将`lhs`与`rhs`按元素相减，并计算以差值为指数的自然指数函数，将结果作为返回值返回。`lhs`、`rhs`允许使用不同的元素数据类型；混合精度输入时，将半精度一侧转换为单精度后参与计算，结果元素类型为`dtypes.float32`。本接口与[`vexp_sub`](./vexp-sub.md)的计算操作相同，区别在于支持混合精度输入。计算公式如下：

$$
result_i = e^{lhs_i - rhs_i}
$$

## 函数原型

```python
vcast_exp_sub(lhs: RawVReg, rhs: RawVReg, *, mask: Mask, dtype: DType = None, part: str = "even") -> RawVReg
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `lhs` | 输入 | 源操作数0（矢量数据寄存器）。 |
| `rhs` | 输入 | 源操作数1（矢量数据寄存器）。 |
| `mask` | 输入 | 掩码寄存器，用于控制各元素是否参与计算。`mask`中与输出元素对应的比特位为1时，该元素参与计算；为0时，该元素不参与计算。<br>`mask`掩码位为0时，结果对应元素置0。 |
| `dtype` | 输入 | 可选，返回值的数据类型，仅支持`dtypes.float32`，默认值为`None`。取值为`None`时，返回值的数据类型为`dtypes.float32`。 |
| `part` | 输入 | 可选，指示源操作数的读取位置。取值为`"even"`时读取偶数索引元素；取值为`"odd"`时读取奇数索引元素。默认值为`"even"`。 |

**支持的元素数据类型：**

源操作数`lhs`、`rhs`的元素数据类型各自支持`dtypes.float16`、`dtypes.float32`，允许二者不同。

## 返回值说明

返回保存计算结果的矢量数据寄存器值，类型为`RawVReg`，其中元素的数据类型固定为`dtypes.float32`。

## 约束说明

- `mask`按输出元素的位置筛选结果，建议使用`elem_bits=32`创建掩码，使用其他位宽的掩码时，调用者须自行保证选中的元素正确。混合输入先按本页规则完成类型转换。
- 本接口需在`vf(mode="simd")`作用域内调用。
- `mask`掩码位为0时，结果对应元素置0。
- 只有当输出数据类型位宽大于输入时，计算时才会有精度提升。

## 调用示例

以下示例演示输入数据类型为`float32`时`vcast_exp_sub`接口的调用方式，并在Host侧校验计算结果。

```python
import torch
import torch_npu

import cannbotdsl as cbd

@cbd.kernel
def _vcast_exp_sub_kernel(src0, src1, dst):
    buf0 = cbd.Buffer(cbd.MemLoc.UB, src0.dtype, cbd.make_layout((64,)))
    buf1 = cbd.Buffer(cbd.MemLoc.UB, src1.dtype, cbd.make_layout((64,)))
    out = cbd.Buffer(cbd.MemLoc.UB, dst.dtype, cbd.make_layout((64,)))

    cbd.mem_copy(buf0, src0)
    cbd.mem_copy(buf1, src1)

    in0 = buf0
    in1 = buf1
    res = out
    with cbd.vf(mode="simd"):
        mask = cbd.reg.full_mask()
        r = cbd.reg.vcast_exp_sub(cbd.reg.vload(in0, 0), cbd.reg.vload(in1, 0), mask=mask)
        cbd.reg.vstore(res, 0, r, mask)

    cbd.mem_copy(dst, out)

@cbd.host
def run(src0, src1, dst):
    _vcast_exp_sub_kernel[1](src0, src1, dst)

def main():
    src0 = torch.arange(64, dtype=torch.float32, device="npu:0") / 16.0
    src1 = torch.arange(64, dtype=torch.float32, device="npu:0") / 256.0
    dst = torch.empty(64, dtype=torch.float32, device="npu:0")

    run(src0, src1, dst)
    torch.npu.synchronize()

    torch.testing.assert_close(dst.cpu(), torch.exp(src0 - src1).cpu())
    print("vcast_exp_sub example passed")
    print(f"first={float(dst.cpu()[0]):.4f}, last={float(dst.cpu()[-1]):.4f}")

if __name__ == "__main__":
    main()
```

预期结果：

```text
vcast_exp_sub example passed
first=1.0000, last=40.1012
```

以下示例演示输入数据类型为`float16`时`vcast_exp_sub`接口的调用方式，并在Host侧校验计算结果。

```python
import torch
import torch_npu

import cannbotdsl as cbd

@cbd.kernel
def half_cast_exp_sub(src0, src1, dst):
    left = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.float16, cbd.make_layout((128,)))
    right = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.float16, cbd.make_layout((128,)))
    out = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.float32, cbd.make_layout((128,)))
    cbd.mem_copy(left, src0)
    cbd.mem_copy(right, src1)
    with cbd.vf(mode="simd"):
        a = cbd.reg.vload(left, 0)
        b = cbd.reg.vload(right, 0)
        output_mask = cbd.reg.create_mask(elem_bits=32)
        even = cbd.reg.vcast_exp_sub(a, b, mask=output_mask, part="even")
        odd = cbd.reg.vcast_exp_sub(a, b, mask=output_mask, part="odd")
        cbd.reg.vstore(out, 0, even, output_mask)
        cbd.reg.vstore(out, 64, odd, output_mask)
    cbd.mem_copy(dst, out)

@cbd.host
def run_half(src0, src1, dst):
    half_cast_exp_sub[1](src0, src1, dst)

def main():
    a = torch.linspace(-0.75, 0.75, 128, dtype=torch.float16, device="npu:0")
    b = torch.linspace(0.5, -0.25, 128, dtype=torch.float16, device="npu:0")
    dst = torch.empty(128, dtype=torch.float32, device="npu:0")
    run_half(a, b, dst)
    torch.npu.synchronize()
    restored = dst.cpu().reshape(2, 64).t().contiguous().reshape(128)
    expected = torch.exp(a.cpu().float() - b.cpu().float())
    torch.testing.assert_close(restored, expected, atol=2e-4, rtol=2e-3)
    print("vcast_exp_sub fp16 even/odd example passed")

if __name__ == "__main__":
    main()
```

预期结果：

```text
vcast_exp_sub fp16 even/odd example passed
```
