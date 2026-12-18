# 概述

Reg矢量计算接口提供面向Reg矢量计算架构的寄存器级矢量计算能力，用户可以通过该接口直接对芯片中涉及Vector计算的寄存器进行操作，实现更大的灵活性和更好的性能。Reg矢量计算接口的输入或输出数据使用矢量数据寄存器`RawVReg`和掩码寄存器`Mask`，而不是Unified Buffer（UB）。对于计算类接口，其功能是从给定的寄存器获取数据，进行计算，并将结果保存在给定的寄存器。对于搬运类接口，其功能是实现UB和寄存器之间的数据搬运。由此可见，Reg矢量计算接口将数据搬运和Reg计算过程交给用户自主控制，从而实现更大的开发自由度。

## 如何使用Reg矢量计算接口

基于寄存器的编程模型是指将数据从UB通过Reg搬运指令（[Reg数据搬入](./load/overview.md)）加载到寄存器中，进行复杂的数学计算后通过Reg搬运指令（[Reg数据搬出](./store/overview.md)）搬出到UB中，所有的计算逻辑均在寄存器中完成，从而减少UB中间数据的反复读写，大大提升整体性能，具体流程如下所示：

![Reg矢量计算](../../../figures/reg_vector_overview.svg)

下面以矢量加法为例，介绍Vector Function的计算过程。

- 在核函数中使用`vf`定义矢量计算区域。
- 调用`update_mask`生成掩码，指定本次参与计算的64个元素。
- 使用`vload`将两个输入从UB加载到矢量寄存器。
- 使用`vadd`将两个输入逐元素相加。
- 使用`vstore`将结果写回UB。

当数据量超过一个矢量长度（VL）时，可在循环中逐批处理，每轮根据剩余元素个数更新掩码。具体用法见[update_mask调用示例](./mask/update-mask.md#调用示例)。

## 调用示例

```python
import torch
import torch_npu

import cannbotdsl as cbd

@cbd.kernel
def _reg_add_kernel(src0, src1, dst):
    buf0 = cbd.Buffer(cbd.MemLoc.UB, src0.dtype, cbd.make_layout((64,)))
    buf1 = cbd.Buffer(cbd.MemLoc.UB, src1.dtype, cbd.make_layout((64,)))
    out = cbd.Buffer(cbd.MemLoc.UB, dst.dtype, cbd.make_layout((64,)))

    # GM 数据搬运至 UB
    cbd.mem_copy(buf0, src0)
    cbd.mem_copy(buf1, src1)

    in0 = buf0
    in1 = buf1
    res = out
    # Vector Function：更新 mask、搬入、计算、搬出
    with cbd.vf(mode="simd"):
        mask, _ = cbd.reg.update_mask(64, 32)
        acc = cbd.reg.vadd(cbd.reg.vload(in0, 0), cbd.reg.vload(in1, 0), mask=mask)
        cbd.reg.vstore(res, 0, acc, mask)

    # UB 数据搬运至 GM
    cbd.mem_copy(dst, out)

@cbd.host
def run(src0, src1, dst):
    _reg_add_kernel[1](src0, src1, dst)

def main():
    src0 = torch.arange(64, dtype=torch.float32, device="npu:0")
    src1 = torch.arange(64, dtype=torch.float32, device="npu:0") + 1.0
    dst = torch.empty_like(src0)

    run(src0, src1, dst)
    torch.npu.synchronize()

    torch.testing.assert_close(dst.cpu(), (src0 + src1).cpu())
    print("reg compute example passed")
    print(f"first={float(dst.cpu()[0]):.4f}, last={float(dst.cpu()[-1]):.4f}")

if __name__ == "__main__":
    main()
```

预期结果：

```text
reg compute example passed
first=1.0000, last=127.0000
```

## 通用约束

- GM与UB间的数据搬运需通过[mem_copy](../../data-movement/basic/mem-copy.md)完成。
- Vector Function的流水类型为`PIPE.V`，Vector Function内部如存在UB地址重叠或跨流水依赖，需要根据具体接口约束插入[vmem_bar](./synchronization/vmem-bar.md)。
- Reg矢量计算接口仅在AIV上生效，在非AIV上调用时不执行计算。
- Reg矢量计算接口需要在VF作用域内调用，不支持在核函数中直接调用。
- 传入`mask`前须先为掩码寄存器赋值。可使用[create_mask](./mask/create-mask.md)按指定模式生成掩码。未赋值时，参与计算的元素位置不确定。
