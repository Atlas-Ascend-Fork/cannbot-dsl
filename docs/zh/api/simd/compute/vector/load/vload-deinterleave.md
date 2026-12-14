# vload_deinterleave

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

从Unified Buffer（UB）中32字节对齐的起始地址读取2×VL长度数据，将偶数下标元素和奇数下标元素分别写入两个矢量数据寄存器，结果作为返回值返回。本接口提供以下功能模式，并支持`post_update=True`地址自更新：

- **对齐搬入模式**：`post_update=False`，从相对`tensor`起始地址偏移`offset`个源元素的位置读取数据并解交织，不自动更新源地址。
- **立即数偏移搬入模式**：`post_update=True`，从当前源地址读取数据并解交织，读取完成后按`offset`更新源地址。

## 函数原型

```python
vload_deinterleave(tensor: Tensor, offset: int | ScalarValue = 0, *, width: str | None = None, post_update: bool = False) -> tuple[RawVReg, RawVReg]
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `tensor` | 输入 | 源UB地址，实际读取地址必须按32字节对齐。 |
| `offset` | 输入 | 可选，整型数值，默认`0`。`post_update=False`时表示相对`tensor`起始地址的读取偏移，单位为源元素个数；`post_update=True`时表示每次读取后的地址更新步长，按`width`所选位宽计数，省略`width`时按源元素位宽计数。 |
| `width` | 输入 | 可选，支持`b8`、`b16`、`b32`，默认按源dtype位宽。不得大于源位宽；与源元素等位宽时保留源dtype，小于源位宽时返回对应的无符号整型。 |
| `post_update` | 输入 | 可选，是否在读取后自动更新源地址，默认`False`。为`False`时，不自动更新；为`True`时，从当前源地址读取，读取完成后按`offset`更新源地址。 |

**支持的元素数据类型：**

dtype支持的数据类型为`dtypes.int4x2`、`dtypes.int8`、`dtypes.uint8`、`dtypes.fp4x2_e2m1`、`dtypes.fp4x2_e1m2`、`dtypes.hifloat8`、`dtypes.float8_e8m0`、`dtypes.float8_e5m2`、`dtypes.float8_e4m3fn`、`dtypes.int16`、`dtypes.uint16`、`dtypes.float16`、`dtypes.bfloat16`、`dtypes.int32`、`dtypes.uint32`、`dtypes.float32`。当dtype为`dtypes.int4x2`时，返回的两个矢量数据寄存器的实际类型均为`dtypes.int4x2`。

## 返回值说明

返回由两个`RawVReg`组成的元组，分别保存按`width`指定的元素位宽拆分的偶数下标元素和奇数下标元素。`width`省略或与`tensor`的元素位宽相同时，返回元素类型与`tensor`一致；`width`小于`tensor`的元素位宽时，返回元素类型为该位宽对应的无符号整型。例如，16位源元素配合`width="b8"`时，返回两个元素类型为`dtypes.uint8`的寄存器值。

## 约束说明

- 当`post_update=True`时，以常量形式传入的`offset`须为正数，按`width`所选位宽换算后的字节数须为32的整数倍；省略`width`时按源元素位宽换算。
- 本接口需在VF作用域内调用。
- 各功能模式下的实际读取地址必须按32字节对齐，且实际读取范围必须在UB地址空间内且不越界，否则会报错。
- UB容量上限为256KB，用户可用容量随编译选项与编程场景变化（默认预留6KB SIMD VF栈 + 2KB框架预留，可用248KB；SIMD与SIMT混合编程时再划分32KB～128KB作Data Cache，可用容量进一步减少）。UB地址偏移后不可超过实际可用容量，否则会报错。
- 如果本指令与其他指令存在UB地址重叠，需要插入同步指令[`vmem_bar`](../synchronization/vmem-bar.md)，保证多个指令串行化，防止出现异常数据。

## 调用示例

以下示例演示`vload_deinterleave`的调用，并在Host侧校验结果。

```python
import torch
import torch_npu

import cannbotdsl as cbd

@cbd.kernel
def _vload_deinterleave_kernel(src0, dst0, dst1):
    buf = cbd.Buffer(cbd.MemLoc.UB, src0.dtype, cbd.make_layout((128,)))
    out0 = cbd.Buffer(cbd.MemLoc.UB, dst0.dtype, cbd.make_layout((64,)))
    out1 = cbd.Buffer(cbd.MemLoc.UB, dst1.dtype, cbd.make_layout((64,)))

    cbd.mem_copy(buf, src0)

    in0 = buf
    res0 = out0
    res1 = out1
    with cbd.vf(mode="simd"):
        mask = cbd.reg.full_mask()
        even, odd = cbd.reg.vload_deinterleave(in0, 0)
        cbd.reg.vstore(res0, 0, even, mask)
        cbd.reg.vstore(res1, 0, odd, mask)

    cbd.mem_copy(dst0, out0)
    cbd.mem_copy(dst1, out1)

@cbd.host
def run(src0, dst0, dst1):
    _vload_deinterleave_kernel[1](src0, dst0, dst1)

def main():
    src0 = torch.arange(128, dtype=torch.float32, device="npu:0")
    dst0 = torch.empty((64,), dtype=torch.float32, device="npu:0")
    dst1 = torch.empty((64,), dtype=torch.float32, device="npu:0")

    run(src0, dst0, dst1)
    torch.npu.synchronize()

    torch.testing.assert_close(dst0.cpu(), src0.cpu()[0::2])
    torch.testing.assert_close(dst1.cpu(), src0.cpu()[1::2])
    print("vload_deinterleave example passed")
    print(f"even_first={float(dst0.cpu()[0]):.4f}, odd_first={float(dst1.cpu()[0]):.4f}")

if __name__ == "__main__":
    main()
```

预期结果：

```text
vload_deinterleave example passed
even_first=0.0000, odd_first=1.0000
```
