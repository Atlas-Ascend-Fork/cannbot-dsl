# vmask_store

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

将掩码寄存器的位数据写入Unified Buffer（UB）。`norm`原样写入全部掩码位，共32字节。`pack`保留从0开始的偶数位并连续写入，共16字节。

## 函数原型

```python
vmask_store(tensor: Tensor, offset: int | ScalarValue, mask: Mask, *, dist: str = 'norm') -> None
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `tensor` | 输出 | 用于存放掩码位的UB Tensor，元素类型为8、16或32位有符号或无符号整数。 |
| `offset` | 输入 | 相对`tensor`起始地址的偏移量，单位为目的Tensor的元素个数。实际写入地址为`tensor`起始地址加上`offset × 每个元素的字节数`。 |
| `mask` | 输入 | 源操作数（掩码寄存器）。 |
| `dist` | 输入 | 可选，掩码搬出模式。取值为 `"norm"` 或 `"pack"`，默认值为 `"norm"`。 |

| `dist` | 实际写入量 | 实际写入地址对齐要求 |
| --- | --- | --- |
| `norm` | 32字节 | 32字节 |
| `pack` | 16字节 | 16字节 |

## 返回值说明

无返回值。结果写入`tensor`。

## 约束说明

- 本接口搬出掩码自身的位模式，不是以`mask`筛选数值数据；`tensor`的存储元素位宽不决定该掩码的逻辑`elem_bits`。掩码的元素解释应与生成及后续消费它的接口保持一致。
- 本接口需在VF作用域内调用。
- UB容量上限为256KB，用户可用容量随编译选项与编程场景变化（默认预留6KB SIMD VF栈+2KB框架预留，可用248KB；SIMD与SIMT混合编程时再划分32KB~128KB作Data Cache，可用容量进一步减少）。实际写入地址须满足所选模式的对齐要求，且整个写入范围须位于可用的UB地址范围内。
- 例如，`int32` Tensor的起始地址按32字节对齐时，`offset=4`对应16字节的偏移。该地址满足`pack`的16字节对齐要求，从该地址写入16字节。相同地址用于`norm`时不满足32字节对齐要求。
- 如果本指令与其他指令存在UB地址重叠，需要插入同步指令[`vmem_bar`](../synchronization/vmem-bar.md)，保证多个指令串行化，防止出现异常数据。

## 调用示例

以下示例演示`vmask_store`的调用，并在Host侧校验结果。

```python
import torch
import torch_npu

import cannbotdsl as cbd

@cbd.kernel
def _vmask_store_kernel(dst):
    out = cbd.Buffer(cbd.MemLoc.UB, dst.dtype, cbd.make_layout((8,)))

    res = out
    with cbd.vf(mode="simd"):
        mask = cbd.reg.create_mask(pattern="vl32", elem_bits=32)
        cbd.reg.vmask_store(res, 0, mask)

    cbd.mem_copy(dst, out)

@cbd.host
def run(dst):
    _vmask_store_kernel[1](dst)

def main():
    dst = torch.zeros((8,), dtype=torch.int32, device="npu:0")

    run(dst)
    torch.npu.synchronize()

    words = [int(w) & 0xFFFFFFFF for w in dst.cpu().tolist()]
    assert sum(w.bit_count() for w in words) == 32, f"unexpected mask layout: {words}"
    print("vmask_store example passed")
    print(f"word0={words[0]:#010x}, set_bits={sum(w.bit_count() for w in words)}")

if __name__ == "__main__":
    main()
```

预期结果：

```text
vmask_store example passed
word0=0x11111111, set_bits=32
```
