# vsqueeze_and_storeunalign

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

按 `mask` 筛选源向量 `src` 中的元素，保持原顺序，连续写入 UB。硬件用一个特殊的地址寄存器（AR）记录选中元素的累计字节数，用于确定下一次写入的位置。

1. 调用 [vsqueeze_and_storeunalign_init](./vsqueeze-and-storeunalign-init.md) 初始化，默认将 AR 清零。
2. 调用一次或多次 `vsqueeze_and_storeunalign`，每次使用相同的目标张量 `tensor`、元素偏移 `offset` 和非对齐寄存器 `ureg`。
3. 调用 [vsqueeze_and_storeunalign_finalize](./vsqueeze-and-storeunalign-finalize.md)，将 `ureg` 中暂存的数据写入 UB。

## 函数原型

```python
vsqueeze_and_storeunalign(tensor: Tensor, offset: int | ScalarValue, src: RawVReg, ureg: SqueezeStoreReg, *, mask: Mask) -> None
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `tensor` | 输出 | 位于Unified Buffer（UB）中的目的张量，用于接收连续搬出的有效元素。<br>`tensor`的地址无需32B对齐，但需按`sizeof(dtype)`字节对齐。 |
| `offset` | 输入 | 相对于`tensor`的元素偏移。 |
| `src` | 输入 | 原始源向量，元素类型与目标一致。 |
| `mask` | 输入 | 选择参与压紧的元素，位宽须与源向量匹配。 |
| `ureg` | 输入 | 非对齐寄存器，由`vsqueeze_and_storeunalign_init`返回。 |

**支持的元素数据类型：**

`dtypes.int4x2`、`dtypes.int8`、`dtypes.uint8`、`dtypes.fp4x2_e2m1`、`dtypes.fp4x2_e1m2`、`dtypes.float8_e8m0`、`dtypes.float8_e5m2`、`dtypes.float8_e4m3fn`、`dtypes.int16`、`dtypes.uint16`、`dtypes.float16`、`dtypes.bfloat16`、`dtypes.int32`、`dtypes.uint32`、`dtypes.float32`。

## 返回值说明

无返回值。结果写入`tensor`。

## 约束说明

- `mask`按`src`的元素位置解释。建议按相同元素位宽创建掩码，使用其他位宽的掩码时，调用者须自行保证选中的元素正确。
- 本接口运行在[`PIPE.V`](../../../data-structures/pipeline.md)流水上。

### 通用约束

- UB 容量上限为 256 KB，实际可用容量随编译选项和编程场景变化。需确保从 `tensor` 的指定偏移开始，有足够的空间容纳 AR 记录的累计字节数，否则会发生写越界。
- 如果本接口与其他指令存在UB地址重叠，需要插入同步指令[`vmem_bar`](../synchronization/vmem-bar.md)，保证多个指令串行化。

### 指令约束

- 本接口需在VF作用域内调用。
- 每组连续搬出操作开始前，需调用一次`vsqueeze_and_storeunalign_init`。连续调用本接口时，需保持`tensor`和`ureg`不变；最后一次调用后，需调用一次`vsqueeze_and_storeunalign_finalize`完成收尾。

## 调用示例

以下示例演示`vsqueeze_and_storeunalign`的调用，并在Host侧校验结果。

```python
import torch
import torch_npu

import cannbotdsl as cbd

@cbd.kernel
def _vsqueeze_and_storeunalign_kernel(src0, dst):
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
    _vsqueeze_and_storeunalign_kernel[1](src0, dst)

def main():
    src0 = torch.arange(64, dtype=torch.float32, device="npu:0")
    dst = torch.empty_like(src0)

    run(src0, dst)
    torch.npu.synchronize()

    torch.testing.assert_close(dst.cpu()[:22], src0.cpu()[0::3])
    print("vsqueeze_and_storeunalign example passed")
    print(f"first={float(dst.cpu()[0]):.1f}, last={float(dst.cpu()[21]):.1f}")

if __name__ == "__main__":
    main()
```

预期结果：

```text
vsqueeze_and_storeunalign example passed
first=0.0, last=63.0
```
