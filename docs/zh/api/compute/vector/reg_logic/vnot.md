# vnot
## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

根据`mask`对源操作数`src`执行按位取反操作，将结果作为返回值返回。

- 矢量数据寄存器按位取反：对矢量数据寄存器执行按`dtype`位宽按位取反，结果为矢量数据寄存器。

计算公式如下：

$$
dst_i = \sim src_i
$$

## 函数原型

```python
vnot(src: RawVReg, *, mask: Mask) -> RawVReg
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `src` | 输入 | 源操作数（矢量数据寄存器）。 |
| `mask` | 输入 | 源操作数掩码（掩码寄存器）。<br>&bull;源操作数为矢量数据寄存器时，对应位置为1时参与计算，为0时不参与计算。mask未筛选的元素在输出中置零。<br>64位整数路径中，建议使用`elem_bits=64`创建掩码。 |

**支持的元素数据类型：**

`dtypes.int8`、`dtypes.uint8`、`dtypes.int16`、`dtypes.uint16`、`dtypes.float16`、`dtypes.int32`、`dtypes.uint32`、`dtypes.float32`、`dtypes.int64`、`dtypes.uint64`。

## 返回值说明

返回保存按位取反结果的矢量数据寄存器值，类型为`RawVReg`，其中元素的数据类型与`src`一致。

## 约束说明

- `mask`按`src`的元素位置解释。建议按相同元素位宽创建掩码，使用其他位宽的掩码时，调用者须自行保证选中的元素正确。
- 本接口需在`vf(mode="simd")`作用域内调用。

- 参与计算的元素个数由矢量长度（VL）决定：矢量数据寄存器按位取反中元素个数 = VL ÷ sizeof(dtype)。
- `mask`比特位为0时，计算结果对应比特位写0。

## 调用示例

以下示例对矢量数据寄存器执行按位取反操作，并在Host侧校验结果。

```python
import torch
import torch_npu

from cannbotdsl import Buffer, host, make_layout, mem_copy
from cannbotdsl.lang.kernel import kernel
from cannbotdsl.lang.vf import vf
from cannbotdsl.ops.reg import full_mask, vload, vnot, vstore
from cannbotdsl.tensor import MemLoc

@kernel
def _vnot_kernel(src, dst):
    buf = Buffer(MemLoc.UB, src.dtype, make_layout((64,)))
    out = Buffer(MemLoc.UB, dst.dtype, make_layout((64,)))

    mem_copy(buf, src)

    in0 = buf
    res = out
    with vf(mode="simd"):
        mask = full_mask()
        vstore(res, 0, vnot(vload(in0, 0), mask=mask), mask)

    mem_copy(dst, out)

@host
def run(src, dst):
    _vnot_kernel[1](src, dst)

def main():
    src = torch.arange(64, dtype=torch.int32, device="npu:0")
    dst = torch.empty_like(src)

    run(src, dst)
    torch.npu.synchronize()

    torch.testing.assert_close(dst.cpu(), (~src).cpu())
    print("vnot example passed")
    print(f"first={int(dst.cpu()[0])}, last={int(dst.cpu()[-1])}")

if __name__ == "__main__":
    main()
```

预期结果：

```text
vnot example passed
first=-1, last=-64
```
