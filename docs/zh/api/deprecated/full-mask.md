# full_mask

> [!CAUTION]注意
> 此接口后续版本会废弃，请使用[create_mask](../simd/compute/vector/mask/create-mask.md)。`cbd.reg.full_mask()`可直接替换为`cbd.reg.create_mask()`。原调用若指定了位宽，请保留`elem_bits`，例如将`cbd.reg.full_mask(64)`改为`cbd.reg.create_mask(pattern="all", elem_bits=64)`。

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

生成在`elem_bits`所指定元素位宽下所有逻辑元素均有效的掩码寄存器（all），支持8、16、32、64位元素。不同元素位宽生成的原始位图可能不同，不表示所有物理掩码位恒为1。建议按消费接口推荐的元素位宽创建掩码，使用其他位宽的掩码时，调用者须自行保证选中的元素正确。`elem_bits`不是数值数据类型；部分有效元素应使用`create_mask`或`update_mask`。

位宽模式说明：

- b8模式：每个bit对应一个8bit元素（共256元素），用于8bit数据类型的矢量计算。
- b16模式：每2个bit为一组对应一个16bit元素（共128元素），用于16bit数据类型的矢量计算。
- b32模式：每4个bit为一组对应一个32bit元素（共64元素），用于32bit数据类型的矢量计算。
- b64模式：对应32个完整64位元素，用于`int64`、`uint64`数据。

## 函数原型

```python
full_mask(elem_bits: int = 32) -> Mask
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `elem_bits` | 输入 | 可选，掩码元素位宽，支持`8`、`16`、`32`、`64`。默认值为`32`。 |

## 返回值说明

返回掩码寄存器，类型为`Mask`。

## 约束说明

- 本接口需在VF作用域内调用。
- 掩码寄存器的数量上限为8，超过上限的掩码寄存器会写入预留的8K Unified Buffer（UB）内存中，可能引起性能劣化。编译器会自动复用生命周期结束的寄存器和预留内存，若两者均可用，优先复用寄存器。

## 调用示例

以下示例演示`full_mask`的调用，并在Host侧校验结果。

```python
import torch
import torch_npu

import cannbotdsl as cbd

@cbd.kernel
def _full_mask_kernel(src0, dst):
    buf = cbd.Buffer(cbd.MemLoc.UB, src0.dtype, cbd.make_layout((64,)))
    out = cbd.Buffer(cbd.MemLoc.UB, dst.dtype, cbd.make_layout((64,)))
    cbd.mem_copy(buf, src0)

    in0 = buf
    res = out
    with cbd.vf(mode="simd"):
        full = cbd.reg.full_mask()
        zero = cbd.reg.vdups(0.0, cbd.dtypes.float32)
        acc = cbd.reg.vselect(cbd.reg.vload(in0, 0), zero, cond_mask=full)
        cbd.reg.vstore(res, 0, acc, full)

    cbd.mem_copy(dst, out)

@cbd.host
def run(src0, dst):
    _full_mask_kernel[1](src0, dst)

def main():
    src0 = torch.arange(64, dtype=torch.float32, device="npu:0")
    dst = torch.empty_like(src0)

    run(src0, dst)
    torch.npu.synchronize()

    torch.testing.assert_close(dst.cpu(), src0.cpu())
    print(f"first={float(dst.cpu()[0]):.4f}, last={float(dst.cpu()[-1]):.4f}")

if __name__ == "__main__":
    main()
```

预期结果：

```text
first=0.0000, last=63.0000
```
