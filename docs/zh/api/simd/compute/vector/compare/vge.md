# vge

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

ge表示大于等于（greater than or equal to），该接口用于逐元素比较两个源操作数大小，将比较结果（$lhs_i \geq rhs_i$）作为返回值返回。如果比较结果为真，则对应比特位为1，否则为0。

计算公式如下：

$$
dst_i = (lhs_i \geq rhs_i)
$$

## 函数原型

```python
vge(lhs: RawVReg, rhs: RawVReg, *, mask: Mask) -> Mask
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `lhs` | 输入 | 源操作数（矢量数据寄存器）。 |
| `rhs` | 输入 | 源操作数（矢量数据寄存器）。元素数据类型须与`lhs`一致。 |
| `mask` | 输入 | 源操作数掩码（掩码寄存器），用于指示在计算过程中哪些元素参与计算。mask中与元素对应的比特位为1时，该元素参与计算；为0时，该元素不参与计算。<br>64位整数路径中，建议使用`elem_bits=64`创建掩码。 |

**支持的元素数据类型：**

`dtypes.int8`、`dtypes.uint8`、`dtypes.int16`、`dtypes.uint16`、`dtypes.float16`、`dtypes.bfloat16`、`dtypes.int32`、`dtypes.uint32`、`dtypes.float32`、`dtypes.int64`、`dtypes.uint64`。

## 返回值说明

返回保存逐元素比较结果的掩码寄存器值，类型为`Mask`。

## 约束说明

- `mask`按`lhs`、`rhs`的元素位置解释。建议按相同元素位宽创建掩码，使用其他位宽的掩码时，调用者须自行保证选中的元素正确。
- 本接口需在VF作用域内调用，`lhs`、`rhs`为矢量数据寄存器。
- `mask`比特位为0时，计算结果对应比特位写0。
- 浮点比较时，+0.0与-0.0视为相等。
- 浮点比较输入含nan时，计算结果对应比特位写0。

## 调用示例

以下示例演示`vge`的调用，并在Host侧校验结果。

```python
import torch
import torch_npu

import cannbotdsl as cbd

@cbd.kernel
def _vge_kernel(src0, src1, dst):
    buf0 = cbd.Buffer(cbd.MemLoc.UB, src0.dtype, cbd.make_layout((64,)))
    buf1 = cbd.Buffer(cbd.MemLoc.UB, src1.dtype, cbd.make_layout((64,)))
    out = cbd.Buffer(cbd.MemLoc.UB, dst.dtype, cbd.make_layout((64,)))
    cbd.mem_copy(buf0, src0)
    cbd.mem_copy(buf1, src1)

    in0, in1, res = buf0, buf1, out
    with cbd.vf(mode="simd"):
        mask = cbd.reg.create_mask()
        pred = cbd.reg.vge(cbd.reg.vload(in0, 0), cbd.reg.vload(in1, 0), mask=mask)
        r = cbd.reg.vselect(cbd.reg.vdups(1.0, cbd.dtypes.float32),
                           cbd.reg.vdups(0.0, cbd.dtypes.float32), cond_mask=pred)
        cbd.reg.vstore(res, 0, r, mask)
    cbd.mem_copy(dst, out)

@cbd.host
def run(src0, src1, dst):
    _vge_kernel[1](src0, src1, dst)

def main():
    src0 = torch.arange(64, dtype=torch.float32, device="npu:0")
    src1 = torch.flip(src0, [0])
    dst = torch.empty_like(src0)

    run(src0, src1, dst)
    torch.npu.synchronize()

    torch.testing.assert_close(dst.cpu(), (src0 >= src1).float().cpu())
    print(f"count={int(dst.sum().item())}")

if __name__ == "__main__":
    main()
```

预期结果：

```text
count=32
```
