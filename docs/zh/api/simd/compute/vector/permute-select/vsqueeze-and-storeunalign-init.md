# vsqueeze_and_storeunalign_init

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

初始化一组连续搬出操作，返回非对齐寄存器 `ureg`。

硬件用一个特殊的地址寄存器（AR）记录已选中元素的累计字节数。本接口默认将 AR 清零。随后每次调用 [vsqueeze_and_storeunalign](./vsqueeze-and-storeunalign.md) 时，硬件根据 AR 中的字节数确定写入位置，并更新累计值。最后调用 [vsqueeze_and_storeunalign_finalize](./vsqueeze-and-storeunalign-finalize.md)，将 `ureg` 中暂存的数据写入 UB。

## 函数原型

```python
vsqueeze_and_storeunalign_init(tensor: Tensor, *, no_clear_ar: bool = False) -> SqueezeStoreReg
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `tensor` | 输出 | 位于Unified Buffer（UB）中的目的张量，后续搬出操作将结果写入该张量。 |
| `no_clear_ar` | 输入 | 可选。默认值为 `False`，将 AR 清零。设为 `True` 时保留 AR 中的累计字节数，从上一组数据的末尾继续写入。 |

## 返回值说明

- 返回非对齐搬出状态句柄`ureg`，类型为`SqueezeStoreReg`，用于后续`vsqueeze_and_storeunalign`和`vsqueeze_and_storeunalign_finalize`调用。

## 约束说明

- 每组连续搬出操作开始前调用一次本接口。组内再次按默认参数调用会将 AR 清零，后续写入可能覆盖已有数据。
- 开始新一组操作前，需先调用`vsqueeze_and_storeunalign_finalize`完成上一组操作，避免上一组暂存在非对齐寄存器中的尾块数据丢失。
- 本接口执行后，首次调用`vsqueeze_and_storeunalign`时使用的非对齐寄存器无需预先初始化。
- 本接口需在VF作用域内调用。

## 调用示例

以下示例演示`vsqueeze_and_storeunalign_init`的调用，并在Host侧校验结果。

```python
import torch
import torch_npu

import cannbotdsl as cbd

@cbd.kernel
def _vsqueeze_and_storeunalign_init_kernel(src0, dst):
    buf = cbd.Buffer(cbd.MemLoc.UB, src0.dtype, cbd.make_layout((64,)))
    out = cbd.Buffer(cbd.MemLoc.UB, dst.dtype, cbd.make_layout((64,)))

    cbd.mem_copy(buf, src0)

    in0 = buf
    res = out
    with cbd.vf(mode="simd"):
        mask = cbd.reg.create_mask(pattern="m3", elem_bits=32)
        ureg = cbd.reg.vsqueeze_and_storeunalign_init(res)
        cbd.reg.vsqueeze_and_storeunalign(res, 0, cbd.reg.vload(in0, 0), ureg, mask=mask)
        cbd.reg.vsqueeze_and_storeunalign_finalize(res, 0, ureg)

    cbd.mem_copy(dst, out)

@cbd.host
def run(src0, dst):
    _vsqueeze_and_storeunalign_init_kernel[1](src0, dst)

def main():
    src0 = torch.arange(64, dtype=torch.float32, device="npu:0")
    dst = torch.empty_like(src0)

    run(src0, dst)
    torch.npu.synchronize()

    torch.testing.assert_close(dst.cpu()[:22], src0.cpu()[0::3])
    print("vsqueeze_and_storeunalign_init example passed")
    print(f"first={float(dst.cpu()[0]):.1f}, last={float(dst.cpu()[21]):.1f}")

if __name__ == "__main__":
    main()
```

预期结果：

```text
vsqueeze_and_storeunalign_init example passed
first=0.0, last=63.0
```
