# vstore

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

将矢量数据寄存器中的数据以对齐的方式搬出到Unified Buffer（UB）。单次搬出量为VL（256字节），支持配置掩码用于指示参与搬出的元素，掩码为1的元素写入目的地址，掩码为0的元素保留目的地址原数据。搬运过程中数据格式与内容保持不变。目的操作数为UB地址。掩码寄存器中的数据搬出由[`vmask_store`](./vmask-store.md)提供。

本接口提供以下两种连续对齐搬出模式：

- **连续对齐搬出模式**：`post_update=False`，将数据写入相对`tensor`起始地址偏移`offset`个目的元素的位置，不自动更新目的地址。
- **立即数偏移搬出模式**：`post_update=True`，向当前目的地址写入，写入完成后按`offset`更新目的地址。

若需要配置相邻DataBlock步长的非连续对齐搬出，请使用[`vstore_strided`](./vstore-strided.md)接口。

## 函数原型

```python
vstore(tensor: Tensor, offset: int | ScalarValue, value: RawVReg, mask: Mask, *, post_update: bool = False) -> None
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `tensor` | 输出 | 目的操作数（矢量）的起始地址。起始地址需32字节对齐。 |
| `offset` | 输入 | 类型为`dtypes.int32`，单位为目的元素个数。`post_update=False`时表示相对`tensor`起始地址的写入偏移；`post_update=True`时表示每次写入后的地址更新步长。 |
| `value` | 输入 | 源操作数（矢量数据寄存器）。dtype须与`tensor`一致。 |
| `mask` | 输入 | 源操作数掩码（掩码寄存器），用于指示参与搬出的元素。对应位置为1时参与搬出，为0时不参与搬出。<br>64位整数路径中，建议使用`elem_bits=64`创建掩码。 |
| `post_update` | 输入 | 可选，是否在写入后自动更新目的地址，默认`False`。为`False`时，不自动更新；为`True`时，在当前目的地址写入，写入完成后按`offset`更新目的地址。 |

**支持的元素数据类型：**

dtype支持的数据类型为`dtypes.int4x2`、`dtypes.int8`、`dtypes.uint8`、`dtypes.fp4x2_e1m2`、`dtypes.fp4x2_e2m1`、`dtypes.hifloat8`、`dtypes.float8_e8m0`、`dtypes.float8_e5m2`、`dtypes.float8_e4m3fn`、`dtypes.int16`、`dtypes.uint16`、`dtypes.float16`、`dtypes.bfloat16`、`dtypes.int32`、`dtypes.uint32`、`dtypes.float32`、`dtypes.int64`、`dtypes.uint64`。

## 返回值说明

无返回值。结果写入`tensor`。

## 约束说明

- 当`post_update=True`时，以常量形式传入的`offset`须为正数，换算后的字节数须为32的整数倍。
- 每次实际写入地址须按32字节对齐。
- `mask`按`value`寄存器的元素位置解释。建议按相同元素位宽创建掩码，使用其他位宽的掩码时，调用者须自行保证选中的元素正确。目的存储视图和地址偏移单位不改变掩码的取位规则。

### 通用约束

- 本接口需在VF作用域内调用。
- UB容量上限为256KB，用户可用容量随编译选项与编程场景变化（默认预留6KB SIMD VF栈+2KB框架预留，可用248KB；SIMD与SIMT混合编程时再划分32KB~128KB作Data Cache，可用容量进一步减少）。目的操作数地址偏移后不可超过实际可用容量，否则会报错。
- 如果本指令与其他指令存在UB地址重叠，需要插入同步指令[`vmem_bar`](../synchronization/vmem-bar.md)，保证多个指令串行化，防止出现异常数据。

### 矢量数据寄存器搬出场景

- `mask`比特位为0的位置采用保持模式：`tensor`对应位置保持原值不变，不写入`value`数据。

## 调用示例

以下示例演示`vstore`的调用，并在Host侧校验结果。

```python
import torch
import torch_npu

import cannbotdsl as cbd

@cbd.kernel
def _vstore_kernel(src0, dst):
    buf = cbd.Buffer(cbd.MemLoc.UB, src0.dtype, cbd.make_layout((64,)))
    out = cbd.Buffer(cbd.MemLoc.UB, dst.dtype, cbd.make_layout((64,)))

    cbd.mem_copy(buf, src0)

    in0 = buf
    res = out
    with cbd.vf(mode="simd"):
        mask = cbd.reg.full_mask()
        cbd.reg.vstore(res, 0, cbd.reg.vload(in0, 0), mask)

    cbd.mem_copy(dst, out)

@cbd.host
def run(src0, dst):
    _vstore_kernel[1](src0, dst)

def main():
    src0 = torch.arange(64, dtype=torch.float32, device="npu:0")
    dst = torch.empty_like(src0)

    run(src0, dst)
    torch.npu.synchronize()

    torch.testing.assert_close(dst.cpu(), src0.cpu())
    print("vstore example passed")
    print(f"first={float(dst.cpu()[0]):.4f}, last={float(dst.cpu()[-1]):.4f}")

if __name__ == "__main__":
    main()
```

预期结果：

```text
vstore example passed
first=0.0000, last=63.0000
```
