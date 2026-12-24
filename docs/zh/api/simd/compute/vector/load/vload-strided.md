# vload_strided

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

从Unified Buffer（UB）中32字节对齐的起始地址非连续搬入8个`DataBlock`，并通过函数返回值返回保存搬入结果的矢量数据寄存器。每个`DataBlock`的数据量为32字节，支持配置相邻数据块之间的地址步长和本次搬入的起始读取位置。

本接口是独立的非连续DataBlock搬入入口；`vload`本身不提供该模式。

## 函数原型

```python
vload_strided(tensor: Tensor, offset: int | ScalarValue, mask: Mask, *, block_stride: int | ScalarValue, repeat_stride: int | ScalarValue = 0, post_update: bool = False) -> RawVReg
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `tensor` | 输入 | 源UB地址，实际读取地址必须按32字节对齐。 |
| `offset` | 输入 | 相对`tensor`起始地址的偏移，单位为源元素个数。普通模式作为本次搬入的地址偏移；Post Update模式用于设置首次搬入的源地址，后续连续调用从更新后的源地址继续搬入。 |
| `mask` | 输入 | 掩码寄存器，用于指示在计算过程中哪些元素参与计算。该接口以`DataBlock`为数据搬运单元。<br>&bull; 当`DataBlock`中的任意一个元素被`mask`筛选成有效元素时，该`DataBlock`中所有数据都会搬入至矢量数据寄存器。<br>&bull; 当`DataBlock`中所有元素都被`mask`筛选成无效元素时，该`DataBlock`中的数据不会搬入到矢量数据寄存器，对应位置的元素设置为0，即使UB越界也不会报错。 |
| `post_update` | 输入 | 是否采用Post Update模式，默认值为`False`。`True`时从当前源地址非连续搬入8个`DataBlock`，搬入完成后，源地址指针增加$\mathrm{repeat\_stride}\times32$字节。 |
| `block_stride` | 输入 | 源操作数相邻`DataBlock`之间起始地址的步长，单位为32字节。 |
| `repeat_stride` | 输入 | 可选，单位为32字节。普通模式下，实际起始读取地址为`tensor`起始地址加上$\mathrm{offset}\times\operatorname{sizeof}(\mathrm{dtype})+\mathrm{repeat\_stride}\times32$字节；Post Update模式下，为每次搬入完成后源地址指针的更新步长，首次起始读取地址不叠加该步长。默认值为`0`。 |

**支持的元素数据类型：**

dtype支持的数据类型为`dtypes.int4x2`、`dtypes.int8`、`dtypes.uint8`、`dtypes.fp4x2_e2m1`、`dtypes.fp4x2_e1m2`、`dtypes.hifloat8`、`dtypes.float8_e8m0`、`dtypes.float8_e5m2`、`dtypes.float8_e4m3fn`、`dtypes.int16`、`dtypes.uint16`、`dtypes.float16`、`dtypes.bfloat16`、`dtypes.int32`、`dtypes.uint32`、`dtypes.float32`、`dtypes.int64`。

`block_stride`和`repeat_stride`均为0至65535的DataBlock计数。普通模式首块地址为$\mathrm{tensor}+\mathrm{offset}\times\operatorname{sizeof}(\mathrm{dtype})+\mathrm{repeat\_stride}\times32\,\mathrm{B}$；Post Update模式首次首块地址为$\mathrm{tensor}+\mathrm{offset}\times\operatorname{sizeof}(\mathrm{dtype})$，每次按照`block_stride`指定的块间隔搬入8个DataBlock，搬入完成后，源地址指针增加$\mathrm{repeat\_stride}\times32$字节。连续调用时，下一次从更新后的源地址继续搬入；`repeat_stride=0`时不更新源地址指针。

## 返回值说明

返回保存非连续对齐搬入结果的矢量数据寄存器值，类型为`RawVReg`，其中元素的数据类型与`tensor`一致。

## 约束说明

- `mask`按搬入数据类型对应的元素位置解释。建议按相同元素位宽创建掩码，使用其他位宽的掩码时，调用者须自行保证选中的元素正确。搬运有效性仍按32B DataBlock整块规则判断，步长单位不改变掩码的取位规则。

### 通用约束

- 本接口需在VF作用域内调用。
- 实际读取地址必须按32字节对齐，且有效`DataBlock`的读取范围必须在UB地址空间内且不越界，否则会报错。
- 当一个`DataBlock`中的元素全部被`mask`设置为无效时，该`DataBlock`即使越界也不会报错。
- UB容量上限为256KB，用户可用容量随编译选项与编程场景变化（默认预留6KB SIMD VF栈 + 2KB框架预留，可用248KB；SIMD与SIMT混合编程时再划分32KB～128KB作Data Cache，可用容量进一步减少）。UB地址偏移后不可超过实际可用容量，否则会报错。
- 如果本指令与其他指令存在UB地址重叠，需要插入同步指令[vmem_bar](../synchronization/vmem-bar.md)，保证多个指令串行化，防止出现异常数据。

### 矢量数据寄存器非连续对齐搬入模式

- 当dtype为`dtypes.int64`时，掩码以连续8个bit为一组，仅每组最低位的bit有效，用于控制对应的一个b64元素。

## 调用示例

以下示例演示`vload_strided`的调用，并在Host侧校验结果。

```python
import torch
import torch_npu

import cannbotdsl as cbd

@cbd.kernel
def _vload_strided_kernel(src0, dst):
    buf = cbd.Buffer(cbd.MemLoc.UB, src0.dtype, cbd.make_layout((144,)))
    out = cbd.Buffer(cbd.MemLoc.UB, dst.dtype, cbd.make_layout((64,)))

    cbd.mem_copy(buf, src0)

    in0 = buf
    res = out
    with cbd.vf(mode="simd"):
        mask = cbd.reg.create_mask()
        r = cbd.reg.vload_strided(in0, 8, mask, block_stride=2, repeat_stride=1)
        cbd.reg.vstore(res, 0, r, mask)

    cbd.mem_copy(dst, out)

@cbd.host
def run(src0, dst):
    _vload_strided_kernel[1](src0, dst)

def main():
    src0 = torch.arange(144, dtype=torch.float32, device="npu:0")
    dst = torch.empty((64,), dtype=torch.float32, device="npu:0")

    run(src0, dst)
    torch.npu.synchronize()

    # 每个DataBlock为8个元素，offset=8与repeat_stride=1合计偏移2个DataBlock，即取第2、4、…、16个DataBlock
    torch.testing.assert_close(dst.cpu(), src0.cpu().view(18, 8)[2:18:2].reshape(-1))
    print("vload_strided example passed")
    print(f"first={float(dst.cpu()[0]):.4f}, last={float(dst.cpu()[-1]):.4f}")

if __name__ == "__main__":
    main()
```

预期结果：

```text
vload_strided example passed
first=16.0000, last=135.0000
```
