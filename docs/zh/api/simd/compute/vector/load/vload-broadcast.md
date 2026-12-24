# vload_broadcast

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

从Unified Buffer（UB）读取单个元素、8个源元素或一个完整32B DataBlock，按`mode`指定方式广播到矢量寄存器。通过`post_update`控制读取后的地址更新。不同广播方式的读取量和数据排列见[mode枚举与模式选择](#mode枚举与模式选择)，地址对齐要求见[约束说明](#约束说明)。

- **对齐搬入模式**：`post_update=False`，从相对`tensor`起始地址偏移`offset`个源元素的位置读取数据并广播，不自动更新源地址。
- **立即数偏移搬入模式**：`post_update=True`，从当前源地址读取数据并广播，读取完成后按`offset`更新源地址。

![vload broadcast示意图](../../../../figures/vload_broadcast.svg)

## 函数原型

```python
vload_broadcast(tensor: Tensor, offset: int | ScalarValue = 0, *, mode: BrcMode | str | None = None, width: str | None = None, post_update: bool = False) -> RawVReg
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `tensor` | 输入 | 源UB地址，实际读取地址必须按dtype对齐。 |
| `offset` | 输入 | 可选，整型数值，默认`0`。`post_update=False`时表示相对`tensor`起始地址的读取偏移，单位为源元素个数；`post_update=True`时表示每次读取后的地址更新步长。全lane广播显式指定`width`时，步长按所选位宽计数；其他情况按源元素个数计数。 |
| `mode` | 输入 | 可选，支持`None`、`brc`、`elem2datablock`、`datablock`和`block`，也接受对应的`BrcMode`枚举。`elem2datablock`仅接受16/32位源；`block`接受8/16/32位源并保留源dtype。 |
| `width` | 输入 | 可选，仅全lane广播使用`b8`或`b16`，要求源为32位整数；返回`uint32`寄存器。`block`不接受`width`。 |
| `post_update` | 输入 | 可选，是否在读取后自动更新源地址，默认`False`。为`False`时，不自动更新；为`True`时，从当前源地址读取，读取完成后按`offset`更新源地址。 |

### mode枚举与模式选择

`mode`接受下表中的取值或对应的`BrcMode`枚举。

| mode取值 | BrcMode枚举 | 数据排列 | ASC对应能力 |
| --- | --- | --- | --- |
| `None` / `"brc"` | `BrcMode.FULL` | 单个源元素重复到整个矢量数据寄存器 | `asc_loadalign_brc` / `asc_loadalign_brc_elem` |
| `"elem2datablock"` | `BrcMode.ELEM2DATABLOCK` | 读取8个源元素，每个元素分别重复填满一个32字节DataBlock | `asc_loadalign_brc_elem2datablock` |
| `"datablock"` | `BrcMode.DATABLOCK` | 读取8个源元素，每个元素分别重复填满一个32字节DataBlock | `asc_loadalign_brc_elem2datablock` |
| `"block"` | `BrcMode.BLOCK` | 读取一个完整32字节DataBlock，将整个块重复8次 | `asc_loadalign_brc_datablock` |

### Post Update地址与步长要求

`post_update=True`时，`offset`作为地址更新步长，不能省略或以常量形式传入`0`。

当`post_update=True`时，以常量形式传入的`offset`须为正数，并满足下表“说明”列的字节步长要求。

| 模式 | 当前及更新后的实际读取地址 | 说明 |
| --- | --- | --- |
| 全lane广播 | 按源元素类型对齐；显式指定`width`时按所选位宽对齐 | 按源dtype或显式`width`换算后的字节步长须为32的整数倍 |
| 整块广播（`block`） | 按32字节对齐 | 按源dtype换算后的字节步长须为32的整数倍 |
| 16位源的元素到块广播 | 按16字节对齐 | 按源dtype换算后的字节步长须为16的整数倍 |
| 32位源的元素到块广播 | 按32字节对齐 | 按源dtype换算后的字节步长须为32的整数倍 |

**支持的元素数据类型：**

dtype支持的数据类型为`dtypes.int4x2`、`dtypes.int8`、`dtypes.uint8`、`dtypes.fp4x2_e2m1`、`dtypes.fp4x2_e1m2`、`dtypes.hifloat8`、`dtypes.float8_e8m0`、`dtypes.float8_e5m2`、`dtypes.float8_e4m3fn`、`dtypes.int16`、`dtypes.uint16`、`dtypes.float16`、`dtypes.bfloat16`、`dtypes.int32`、`dtypes.uint32`、`dtypes.float32`。

## 返回值说明

返回保存广播搬入结果的矢量数据寄存器值，类型为`RawVReg`。返回元素类型按`mode`区分：

- `None`、`"brc"`或`BrcMode.FULL`：`width=None`时元素类型与`tensor`一致，`width="b8"`或`"b16"`时为`dtypes.uint32`。
- `"elem2datablock"`、`"datablock"`、`BrcMode.ELEM2DATABLOCK`或`BrcMode.DATABLOCK`：16位源元素对应`dtypes.uint16`，32位源元素对应`dtypes.uint32`。
- `"block"`或`BrcMode.BLOCK`：元素类型与`tensor`一致。例如，`dtypes.float32`源返回`dtypes.float32`寄存器，不改为`dtypes.uint32`。

## 约束说明

- 本接口需在VF作用域内调用。
- 各功能模式下的实际读取地址须满足[Post Update地址与步长要求表](#post-update地址与步长要求)中的地址对齐要求，且实际读取范围须在UB地址空间内且不越界，否则会报错。
- UB容量上限为256KB，用户可用容量随编译选项与编程场景变化（默认预留6KB SIMD VF栈 + 2KB框架预留，可用248KB；SIMD与SIMT混合编程时再划分32KB～128KB作Data Cache，可用容量进一步减少）。UB地址偏移后不可超过实际可用容量，否则会报错。
- 如果本指令与其他指令存在UB地址重叠，需要插入同步指令[vmem_bar](../synchronization/vmem-bar.md)，保证多个指令串行化，防止出现异常数据。

## 调用示例

以下示例演示`vload_broadcast`的调用，并在Host侧校验结果。

```python
import torch
import torch_npu

import cannbotdsl as cbd

@cbd.kernel
def _vload_broadcast_kernel(src0, dst):
    buf = cbd.Buffer(cbd.MemLoc.UB, src0.dtype, cbd.make_layout((64,)))
    out = cbd.Buffer(cbd.MemLoc.UB, dst.dtype, cbd.make_layout((64,)))

    cbd.mem_copy(buf, src0)

    in0 = buf
    res = out
    with cbd.vf(mode="simd"):
        mask = cbd.reg.create_mask()
        cbd.reg.vstore(res, 0, cbd.reg.vload_broadcast(in0, 0), mask)

    cbd.mem_copy(dst, out)

@cbd.host
def run(src0, dst):
    _vload_broadcast_kernel[1](src0, dst)

def main():
    src0 = torch.arange(64, dtype=torch.float32, device="npu:0")
    dst = torch.empty_like(src0)

    run(src0, dst)
    torch.npu.synchronize()

    # mode取默认值，将首个元素广播到整个矢量数据寄存器
    torch.testing.assert_close(dst.cpu(), src0.cpu()[0].expand(64))
    print("vload_broadcast example passed")
    print(f"first={float(dst.cpu()[0]):.4f}, last={float(dst.cpu()[-1]):.4f}")

if __name__ == "__main__":
    main()
```

预期结果：

```text
vload_broadcast example passed
first=0.0000, last=0.0000
```
