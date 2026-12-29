# vload_unpack

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

从Unified Buffer（UB）中32字节对齐的起始地址读取连续数据，按`unpack_mode`指定的方式解包后搬入矢量数据寄存器。`UNPACK2`读取VL/2长度的数据，在每个源元素后补1个值为0的元素；`UNPACK4`读取VL/4长度的数据，在每个源元素后补3个值为0的元素，均得到VL长度的数据。当源数据为8位或16位有符号整数时，搬入过程中高位补0，不保留符号。

本接口提供以下两种搬入模式：

- **对齐搬入模式**：`post_update=False`，从相对`tensor`起始地址偏移`offset`个源元素的位置读取数据并解包，不自动更新源地址。
- **立即数偏移搬入模式**：`post_update=True`，从当前源地址读取数据并解包，读取后将地址推进`offset`个源元素。

![vload unpack示意图](../../../../figures/vload_unpack.svg)

## 函数原型

```python
vload_unpack(tensor: Tensor, offset: int | ScalarValue = 0, *, unpack_mode: UnpackMode | str, post_update: bool = False) -> RawVReg
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `tensor` | 输入 | 源UB地址，实际读取地址必须按32字节对齐。 |
| `offset` | 输入 | 可选，整型数值，单位为源元素个数，默认`0`。`post_update=False`时表示相对`tensor`起始地址的读取偏移；`post_update=True`时表示每次读取后的地址更新步长。 |
| `unpack_mode` | 输入 | 解包搬入模式，类型为`UnpackMode`或对应的字符串，必选。源位宽必须与模式匹配，具体取值和补零方式见[UnpackMode枚举与模式选择](#unpackmode枚举与模式选择)。 |
| `post_update` | 输入 | 可选，是否在读取后自动更新源地址，默认`False`。为`False`时，不自动更新；为`True`时，从当前源地址读取，读取完成后按`offset`更新源地址。 |

### UnpackMode枚举与模式选择

| UnpackMode枚举 | 对应字符串 | 源元素位宽 | 解包方式 |
| --- | --- | --- | --- |
| `UnpackMode.UNPACK2` | `"unpack2"` | 8位、16位或32位 | 每个源元素后补1个值为0的元素 |
| `UnpackMode.UNPACK4` | `"unpack4"` | 8位 | 每个源元素后补3个值为0的元素 |
| `UnpackMode.B8_TO_B16` | `"b8_to_b16"` | 8位 | 每个源元素后补1个值为0的元素，与8位源的`UNPACK2`一致 |
| `UnpackMode.B16_TO_B32` | `"b16_to_b32"` | 16位 | 每个源元素后补1个值为0的元素，与16位源的`UNPACK2`一致 |
| `UnpackMode.B32_TO_B64` | `"b32_to_b64"` | 32位 | 每个源元素后补1个值为0的元素，与32位源的`UNPACK2`一致，不进行64位数值转换 |
| `UnpackMode.B8_TO_B32` | `"b8_to_b32"` | 8位 | 每个源元素后补3个值为0的元素，与8位源的`UNPACK4`一致 |

**支持的元素数据类型：**

dtype支持的数据类型为`dtypes.int4x2`、`dtypes.int8`、`dtypes.uint8`、`dtypes.fp4x2_e2m1`、`dtypes.fp4x2_e1m2`、`dtypes.hifloat8`、`dtypes.float8_e8m0`、`dtypes.float8_e5m2`、`dtypes.float8_e4m3fn`、`dtypes.int16`、`dtypes.uint16`、`dtypes.float16`、`dtypes.bfloat16`、`dtypes.int32`、`dtypes.uint32`、`dtypes.float32`。32位源的UNPACK2保持原dtype，在每个源元素后补1个值为0的元素。

## 返回值说明

返回保存解包搬入结果的矢量数据寄存器值，类型为`RawVReg`。元素类型由源元素类型和`unpack_mode`决定：

- `UNPACK2`用于16位源元素时，整型源元素的返回类型为`dtypes.int32`，浮点源元素保持原元素类型。
- `UNPACK2`用于8位源元素时，返回元素类型为`dtypes.uint16`。
- `UNPACK4`用于8位源元素时，返回元素类型为`dtypes.uint32`。
- `UNPACK2`用于32位源元素时，返回元素类型与源元素类型一致；`B32_TO_B64`不表示将源元素转换为64位数值。

这些规则描述返回对象的元素类型；寄存器中补零后的数据排列仍按功能说明解释，不等同于普通数值类型转换。

## 约束说明

- 当`post_update=True`时，`offset`须能用`int32`表示。
- 当`post_update=True`时，以常量形式传入的`offset`须为正数，换算后的字节数须为32的整数倍。
- 本接口需在VF作用域内调用。
- 各功能模式下的实际读取地址必须按32字节对齐，且实际读取范围必须在UB地址空间内且不越界，否则会报错。
- UB容量上限为256KB，用户可用容量随编译选项与编程场景变化（默认预留6KB SIMD VF栈 + 2KB框架预留，可用248KB；SIMD与SIMT混合编程时再划分32KB～128KB作Data Cache，可用容量进一步减少）。UB地址偏移后不可超过实际可用容量，否则会报错。
- 如果本指令与其他指令存在UB地址重叠，需要插入同步指令[vmem_bar](../synchronization/vmem-bar.md)，保证多个指令串行化，防止出现异常数据。

## 调用示例

以下示例演示`vload_unpack`的调用，并在Host侧校验结果。

```python
import torch
import torch_npu

import cannbotdsl as cbd

@cbd.kernel
def _vload_unpack_kernel(src0, dst):
    buf = cbd.Buffer(cbd.MemLoc.UB, src0.dtype, cbd.make_layout((64,)))
    out = cbd.Buffer(cbd.MemLoc.UB, dst.dtype, cbd.make_layout((64,)))

    cbd.mem_copy(buf, src0)

    in0 = buf
    res = out
    with cbd.vf(mode="simd"):
        mask = cbd.reg.create_mask()
        r = cbd.reg.vload_unpack(in0, 0, unpack_mode=cbd.reg.UnpackMode.UNPACK2)
        cbd.reg.vstore(res, 0, r, mask)

    cbd.mem_copy(dst, out)

@cbd.host
def run(src0, dst):
    _vload_unpack_kernel[1](src0, dst)

def main():
    src0 = torch.arange(64, dtype=torch.int32).to(torch.int16).npu()
    dst = torch.empty((64,), dtype=torch.int32, device="npu:0")

    run(src0, dst)
    torch.npu.synchronize()

    assert bool((dst.cpu() == src0.cpu().to(torch.int32)).all()), f"unpack mismatch: head={dst.cpu()[:4].tolist()}, tail={dst.cpu()[-4:].tolist()}"
    print("vload_unpack example passed")
    print(f"first={int(dst.cpu()[0])}, last={int(dst.cpu()[-1])}")

if __name__ == "__main__":
    main()
```

预期结果：

```text
vload_unpack example passed
first=0, last=63
```
