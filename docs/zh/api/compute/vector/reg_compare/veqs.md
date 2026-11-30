# veqs
## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

根据`mask`将源操作数`src`按元素与标量`scalar`进行二进制比较，若$src_i = scalar$则计算结果对应位为1，否则为0。计算结果作为返回值返回，每个元素的比较结果占一个bit。计算公式如下：

$$
dst_i =
\begin{cases}
1, & src_i = scalar \\
0, & src_i \neq scalar \\
\end{cases}
$$

## 函数原型

```python
veqs(src: RawVReg, scalar, *, mask: Mask) -> Mask
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `src` | 输入 | 源操作数（矢量数据寄存器）。 |
| `scalar` | 输入 | 标量的数据类型须与`src`的元素数据类型保持一致。 |
| `mask` | 输入 | 源操作数掩码（掩码寄存器），用于指示在计算过程中哪些元素参与计算。mask中与元素对应的比特位为1时，该元素参与计算；为0时，该元素不参与计算。<br>64位整数路径中，建议使用`elem_bits=64`创建掩码。 |

**支持的元素数据类型：**

`dtypes.int8`、`dtypes.uint8`、`dtypes.int16`、`dtypes.uint16`、`dtypes.float16`、`dtypes.bfloat16`、`dtypes.int32`、`dtypes.uint32`、`dtypes.float32`、`dtypes.int64`、`dtypes.uint64`。

## 返回值说明

返回保存逐元素比较结果的掩码寄存器值，类型为`Mask`。

## 约束说明

- `mask`按`src`的元素位置解释。建议按相同元素位宽创建掩码，使用其他位宽的掩码时，调用者须自行保证选中的元素正确。
- 直接传入的Python常量也须满足上述类型要求；需要指定数据类型时，可使用`dtypes`显式构造。

- 本接口需在VF作用域内调用，`src`为矢量数据寄存器。
- `mask`比特位为0时，计算结果对应比特位写0。
- 浮点比较时，+0.0与-0.0视为相等。
- 浮点比较输入含nan时，计算结果对应比特位写0。

## 调用示例

以下示例演示`veqs`的调用，并在Host侧校验结果。

```python
import torch
import torch_npu

from cannbotdsl import Buffer, dtypes, host, make_layout, mem_copy
from cannbotdsl.lang.kernel import kernel
from cannbotdsl.lang.vf import vf
from cannbotdsl.ops.reg import full_mask, vdups, veqs, vload, vselect, vstore
from cannbotdsl.tensor import MemLoc

@kernel
def _veqs_kernel(src, dst):
    buf = Buffer(MemLoc.UB, src.dtype, make_layout((64,)))
    out = Buffer(MemLoc.UB, dst.dtype, make_layout((64,)))
    mem_copy(buf, src)

    in0, res = buf, out
    with vf(mode="simd"):
        mask = full_mask()
        pred = veqs(vload(in0, 0), 3.0, mask=mask)
        r = vselect(vdups(1.0, dtypes.float32),
                           vdups(0.0, dtypes.float32), cond_mask=pred)
        vstore(res, 0, r, mask)
    mem_copy(dst, out)

@host
def run(src, dst):
    _veqs_kernel[1](src, dst)

def main():
    src0 = torch.arange(64, dtype=torch.float32, device="npu:0") % 8.0
    dst = torch.empty_like(src0)

    run(src0, dst)
    torch.npu.synchronize()

    torch.testing.assert_close(dst.cpu(), (src0 == 3.0).float().cpu())
    print(f"count={int(dst.sum().item())}")

if __name__ == "__main__":
    main()
```

预期结果：

```text
count=8
```
