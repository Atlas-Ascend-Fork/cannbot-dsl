# vsubbo

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

该接口根据`mask`，对源操作数`src0`、`src1`进行按元素求差操作，将差值作为返回值返回，同时将每个元素的借位输出写入`carry`（存放借位标志的掩码寄存器）。

Carry flag（进位/借位标志）用于表示加法进位或者减法无借位。该接口在`carry`（掩码寄存器）中标记减法是否无借位：无借位时，对应位置每4bit的最低位写1；有借位时写0。

**带借位输出减法**：双目的操作数，硬件计算时按照32位无符号数处理，将补码加法和的低32位作为返回值中的`dst`返回，同时将每个元素补码加法产生的进位输出写入返回值中的`carry`，计算公式如下：

$$
\{carry_i, dst_i\} = \{1'b0, src0_i\} + \{1'b0, \sim src1_i\} + 33'b1
$$

以`dtypes.uint64`类型数据计算`0xFFFFFFFF FFFFFFFF` - `0x00000000 00000008` = `0xFFFFFFFF FFFFFFF7`为例，`vsub`/`vsubc`接口的适用场景如下图：

![vsubc scenario示意图](../../../../figures/vsubc_scenario.svg)

## 函数原型

```python
vsubbo(src0: RawVReg, src1: RawVReg, *, mask: Mask) -> tuple[Mask, RawVReg]
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `src0` | 输入 | 源操作数（矢量数据寄存器）。 |
| `src1` | 输入 | 源操作数（矢量数据寄存器）。元素数据类型须与`src0`一致。 |
| `mask` | 输入 | 源操作数掩码（掩码寄存器），用于指示在计算过程中哪些元素参与计算。对应位置为1时参与计算，为0时不参与计算。mask未筛选的元素在输出中置零。 |

**支持的元素数据类型：**

`dtypes.int32`、`dtypes.uint32`。

## 返回值说明

- 返回`(carry, dst)`：`dst`为矢量数据寄存器，存储计算结果的低32位，数据类型与`src0`一致；`carry`为掩码寄存器，用于存储减法借位输出，减法不借位等价于补码加法进位。

## 约束说明

- `mask`按32位数据元素的位置解释，输出借位标志也按该元素位宽组织。建议使用`elem_bits=32`创建掩码，使用其他位宽的掩码时，调用者须自行保证选中的元素正确。
- 本接口需在`vf(mode="simd")`作用域内调用。

- 运算输出完整计算结果（包含借位标志），硬件不会对输出进行饱和或截断。

## 调用示例

以下示例演示`vsubbo`的调用，并在Host侧校验结果。

```python
import torch
import torch_npu

import cannbotdsl as cbd

@cbd.kernel
def _vsubbo_kernel(src0, src1, dst, carry_out):
    buf0 = cbd.Buffer(cbd.MemLoc.UB, src0.dtype, cbd.make_layout((64,)))
    buf1 = cbd.Buffer(cbd.MemLoc.UB, src1.dtype, cbd.make_layout((64,)))
    out = cbd.Buffer(cbd.MemLoc.UB, dst.dtype, cbd.make_layout((64,)))
    cbuf = cbd.Buffer(cbd.MemLoc.UB, carry_out.dtype, cbd.make_layout((8,)))

    cbd.mem_copy(buf0, src0)
    cbd.mem_copy(buf1, src1)

    in0 = buf0
    in1 = buf1
    res = out
    cout = cbuf
    with cbd.vf(mode="simd"):
        mask = cbd.reg.create_mask()
        carry, acc = cbd.reg.vsubbo(cbd.reg.vload(in0, 0), cbd.reg.vload(in1, 0), mask=mask)
        cbd.reg.vstore(res, 0, acc, mask)
        cbd.reg.vmask_store(cout, 0, carry)

    cbd.mem_copy(dst, out)
    cbd.mem_copy(carry_out, cbuf)

@cbd.host
def run(src0, src1, dst, carry_out):
    _vsubbo_kernel[1](src0, src1, dst, carry_out)

def main():
    src0 = torch.tensor([7, 3] * 32, dtype=torch.int32, device="npu:0")
    src1 = torch.tensor([3, 7] * 32, dtype=torch.int32, device="npu:0")
    dst = torch.zeros_like(src0)
    carry_out = torch.zeros((8,), dtype=torch.int32, device="npu:0")

    run(src0, src1, dst, carry_out)
    torch.npu.synchronize()

    torch.testing.assert_close(dst.cpu(),
                               torch.tensor([4, -4] * 32, dtype=torch.int32))
    carry_words = carry_out.cpu()
    print("vsubbo example passed")
    print(f"first={int(dst.cpu()[0])}, last={int(dst.cpu()[-1])}, "
          f"carry_ok={bool((carry_words != 0).any())}")

if __name__ == "__main__":
    main()
```

预期结果：

```text
vsubbo example passed
first=4, last=-4, carry_ok=True
```
