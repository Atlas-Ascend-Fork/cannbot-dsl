# vload

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

将UB中的数据连续搬入矢量数据寄存器，每次搬入256字节。搬入过程中，数据类型和值保持不变。

- **对齐搬入模式**：`post_update=False`，从相对`tensor`起始地址偏移`offset`个源元素的位置读取，不自动更新源地址。
- **立即数偏移搬入模式**：`post_update=True`，从当前源地址读取，读取完成后按`offset`更新源地址。

本接口只返回矢量数据寄存器。搬入掩码使用[`vmask_load`](./vmask-load.md)；单次搬入多个非连续DataBlock使用[`vload_strided`](./vload-strided.md)。

![vload示意图](../../../../figures/vload.svg)

## 函数原型

```python
vload(tensor: Tensor, offset: int | ScalarValue = 0, *, post_update: bool = False) -> RawVReg
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `tensor` | 输入 | 源UB地址，实际读取地址必须按32字节对齐。 |
| `offset` | 输入 | 可选，整型数值，单位为源元素个数，默认`0`。`post_update=False`时表示相对`tensor`起始地址的读取偏移；`post_update=True`时表示每次读取后的地址更新步长。 |
| `post_update` | 输入 | 可选，是否在读取后自动更新源地址，默认`False`。为`False`时，不自动更新；为`True`时，从当前源地址读取，读取完成后按`offset`更新源地址。 |

**支持的元素数据类型：**

dtype支持的数据类型为`dtypes.int4x2`、`dtypes.int8`、`dtypes.uint8`、`dtypes.fp4x2_e2m1`、`dtypes.fp4x2_e1m2`、`dtypes.hifloat8`、`dtypes.float8_e8m0`、`dtypes.float8_e5m2`、`dtypes.float8_e4m3fn`、`dtypes.int16`、`dtypes.uint16`、`dtypes.float16`、`dtypes.bfloat16`、`dtypes.int32`、`dtypes.uint32`、`dtypes.float32`、`dtypes.int64`、`dtypes.uint64`。

## 返回值说明

返回保存连续对齐搬入结果的矢量数据寄存器值，类型为`RawVReg`，其中元素的数据类型与`tensor`一致。

## 约束说明

- 当`post_update=True`时，以常量形式传入的`offset`须为正数，换算后的字节数须为32的整数倍。
- 本接口需在VF作用域内调用。
- 地址对齐：每次读取的起始地址须按32字节对齐。
- 读取范围：从读取起始地址到源UB Buffer末尾，须至少有256字节可读空间。空间不足时，读取范围会超出源Buffer边界。
- UB容量上限为256KB，用户可用容量随编译选项与编程场景变化（默认预留6KB SIMD VF栈 + 2KB框架预留，可用248KB；SIMD与SIMT混合编程时再划分32KB～128KB作Data Cache，可用容量进一步减少）。UB地址偏移后不可超过实际可用容量，否则会报错。
- 如果本指令与其他指令存在UB地址重叠，需要插入同步指令[`vmem_bar`](../synchronization/vmem-bar.md)，保证多个指令串行化，防止出现异常数据。

## 调用示例

以下示例演示`vload`的调用，并在Host侧校验结果。

```python
import torch
import torch_npu

import cannbotdsl as cbd

@cbd.kernel
def _vload_kernel(src0, dst):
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
    _vload_kernel[1](src0, dst)

def main():
    src0 = torch.arange(64, dtype=torch.float32, device="npu:0")
    dst = torch.empty_like(src0)

    run(src0, dst)
    torch.npu.synchronize()

    torch.testing.assert_close(dst.cpu(), src0.cpu())
    print("vload example passed")
    print(f"first={float(dst.cpu()[0]):.4f}, last={float(dst.cpu()[-1]):.4f}")

if __name__ == "__main__":
    main()
```

预期结果：

```text
vload example passed
first=0.0000, last=63.0000
```
