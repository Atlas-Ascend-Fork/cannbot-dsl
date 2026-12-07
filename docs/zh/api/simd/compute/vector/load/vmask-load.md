# vmask_load

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

从Unified Buffer（UB）搬入掩码，普通、上采样、下采样模式分别读取32B、16B、64B，返回32B掩码寄存器。支持手动元素偏移和Post Update地址自更新。

本接口返回32字节掩码，源必须是32位整数存储。`vload`返回256字节矢量数据，两者搬运量不同。

![vmask load示意图](../../../../figures/vmask_load.svg)

## 函数原型

```python
vmask_load(tensor: Tensor, offset: int | ScalarValue = 0, *, elem_bits: int = 32, dist: str = 'norm', post_update: bool = False) -> Mask
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `tensor` | 输入 | 32位有符号或无符号整数UB源。实际读取量和地址对齐要求由`dist`决定。 |
| `offset` | 输入 | 可选，默认值为`0`，单位为32位源元素。`post_update=False`时，从`tensor`起始地址加`offset × 4`字节处读取。`post_update=True`时，先从当前地址读取，再将地址增加`offset × 4`字节。 |
| `post_update` | 输入 | 默认`False`；`True`开启掩码搬入地址自更新。 |
| `elem_bits` | 输入 | 可选，掩码元素位宽，支持`8`、`16`、`32`，对应b8、b16、b32模式，默认值为`32`。 |
| `dist` | 输入 | 可选，搬入模式，取值为`'norm'`、`'upsample'`或`'downsample'`，默认值为`'norm'`。取值为`'norm'`时搬入VL/8长度数据；取值为`'upsample'`时读取VL/16长度数据；取值为`'downsample'`时读取VL/4长度数据。 |

| `dist` | 实际读取量 | 实际读取地址对齐要求 |
| --- | --- | --- |
| `norm` | 32B | 32B |
| `upsample` | 16B，逐bit重复两次 | 16B |
| `downsample` | 64B，保留偶数bit | 32B |

`post_update=True`时，首次从`tensor`的起始地址读取。当前读取地址和更新后的地址都须满足所选模式的对齐要求。静态步长须为正数，换算为字节后须在`int32`范围内。

## 返回值说明

返回掩码寄存器值，类型为`Mask`。

## 约束说明

- 本接口需在VF作用域内调用。
- 例如，`tensor`起始地址按32字节对齐时，`vmask_load(tensor, offset=4, dist="upsample")` 从起始地址后16字节处读取。该地址满足`upsample`的16字节对齐要求。使用相同偏移调用`norm`或`downsample`时，实际读取地址不满足32字节对齐要求。
- 如果本指令与其他指令存在UB地址重叠，需要插入同步指令[`vmem_bar`](../synchronization/vmem-bar.md)，保证多个指令串行化。

## 调用示例

以下示例演示`vmask_load`的调用，并在Host侧校验结果。

```python
import torch
import torch_npu

import cannbotdsl as cbd

@cbd.kernel
def _vmask_load_kernel(src0, dst):
    buf = cbd.Buffer(cbd.MemLoc.UB, src0.dtype, cbd.make_layout((64,)))
    tmp = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.int32, cbd.make_layout((64,)))
    out = cbd.Buffer(cbd.MemLoc.UB, dst.dtype, cbd.make_layout((64,)))

    cbd.mem_copy(buf, src0)

    in0 = buf
    saved = tmp
    reloaded = tmp
    res = out
    with cbd.vf(mode="simd"):
        mask = cbd.reg.full_mask()
        saved_mask = cbd.reg.create_mask(pattern="vl32", elem_bits=32)
        cbd.reg.vmask_store(saved, 0, saved_mask)
        cbd.reg.vmem_bar()
        kept = cbd.reg.vmask_load(reloaded, 0)
        cbd.reg.vstore(res, 0, cbd.reg.vselect(cbd.reg.vload(in0, 0),
                                            cbd.reg.vdups(0.0, cbd.dtypes.float32),
                                            cond_mask=kept), mask)

    cbd.mem_copy(dst, out)

@cbd.host
def run(src0, dst):
    _vmask_load_kernel[1](src0, dst)

def main():
    src0 = torch.arange(1, 65, dtype=torch.float32, device="npu:0")
    dst = torch.empty_like(src0)
    expected = src0.cpu().clone()
    expected[32:] = 0.0

    run(src0, dst)
    torch.npu.synchronize()

    assert bool((dst.cpu() == expected).all()), f"mask mismatch: {dst.cpu()[:4].tolist()}"
    print("vmask_load example passed")
    print(f"kept={int((dst.cpu() != 0).sum())}, last_kept={float(dst.cpu()[31]):.4f}")

if __name__ == "__main__":
    main()
```

预期结果：

```text
vmask_load example passed
kept=32, last_kept=32.0000
```
