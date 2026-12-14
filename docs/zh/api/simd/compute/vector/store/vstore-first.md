# vstore_first

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

将矢量数据寄存器中的首个元素搬出到Unified Buffer（UB），单次搬出量为一个元素。本接口不支持设置掩码，固定搬出矢量数据寄存器中第一个元素到目的地址处，目的地址需按$\operatorname{sizeof}(\mathrm{dtype})$对齐，搬运过程中数据格式与内容保持不变。

本接口提供以下两种搬出模式：

- **对齐搬出模式**：`post_update=False`，将寄存器首个元素写入相对`tensor`起始地址偏移`offset`个目的元素的位置，不自动更新目的地址。
- **立即数偏移搬出模式**：`post_update=True`，在当前目的地址写入首个元素，写入后将地址推进`offset`个目的元素。

以**b16位宽单点搬出**过程为例，示意图如下：

![reg store onept示意图](../../../../figures/reg_store_onept.svg)

## 函数原型

```python
vstore_first(tensor: Tensor, offset: int | ScalarValue, value: RawVReg, *, post_update: bool = False) -> None
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `tensor` | 输出 | 目的操作数的起始地址，起始地址需dtype对齐。 |
| `offset` | 输入 | 类型为`dtypes.int32`，单位为目的元素个数。`post_update=False`时表示相对`tensor`起始地址的写入偏移；`post_update=True`时表示每次写入后的地址更新步长。 |
| `value` | 输入 | 源操作数（矢量数据寄存器）。仅首个元素参与搬出，其余元素被忽略。 |
| `post_update` | 输入 | 可选，是否在写入后自动更新目的地址，默认`False`。为`False`时，不自动更新；为`True`时，在当前目的地址写入，写入完成后按`offset`更新目的地址。 |

**支持的元素数据类型：**

`dtype`支持的数据类型为`dtypes.int4x2`、`dtypes.int8`、`dtypes.uint8`、`dtypes.fp4x2_e2m1`、`dtypes.fp4x2_e1m2`、`dtypes.hifloat8`、`dtypes.float8_e8m0`、`dtypes.float8_e5m2`、`dtypes.float8_e4m3fn`、`dtypes.int16`、`dtypes.uint16`、`dtypes.float16`、`dtypes.bfloat16`、`dtypes.int32`、`dtypes.uint32`、`dtypes.float32`。

## 返回值说明

无返回值。结果写入`tensor`。

## 约束说明

- 当`post_update=True`时，以常量形式传入的`offset`须为正数，换算后的字节数须为32的整数倍。

### 通用约束

- 本接口需在VF作用域内调用。
- 源操作数为矢量数据寄存器，目的操作数为UB地址，UB地址空间外的地址不可作为`tensor`传入。
- UB容量上限：UB总容量256KB，用户可用容量随编译选项与编程场景变化（默认预留6KB SIMD VF栈+2KB框架预留，可用248KB；SIMD与SIMT混合编程时再划分32KB~128KB作Data Cache，可用容量进一步减少）。`tensor`偏移后不可超过实际可用容量。
- 同一 VF 内，若两条指令访问的 UB 区域重叠且存在读写依赖，寄存器依赖又无法保证执行顺序，应使用 [vmem_bar](../synchronization/vmem-bar.md) 进行同步。

### 指令约束

- `post_update=False`时，`tensor`加`offset`后的地址需按元素类型对齐且落在UB有效范围内；`post_update=True`时，每次当前游标指向的写入位置都需满足相同要求。本接口不接受地址寄存器类型的`offset`。

## 调用示例

### 将首个元素搬出到 GM

下面将输入的首个元素写入 UB，再搬出到 GM，并在 Host 侧校验结果。

```python
import torch
import torch_npu

import cannbotdsl as cbd

@cbd.kernel
def _vstore_first_kernel(src0, dst):
    buf = cbd.Buffer(cbd.MemLoc.UB, src0.dtype, cbd.make_layout((64,)))
    out = cbd.Buffer(cbd.MemLoc.UB, dst.dtype, cbd.make_layout((1,)))

    cbd.mem_copy(buf, src0)

    in0 = buf
    res = out
    with cbd.vf(mode="simd"):
        cbd.reg.vstore_first(res, 0, cbd.reg.vload(in0, 0))

    cbd.mem_copy(dst, out)

@cbd.host
def run(src0, dst):
    _vstore_first_kernel[1](src0, dst)

def main():
    src0 = torch.arange(1, 65, dtype=torch.float32, device="npu:0")
    dst = torch.empty((1,), dtype=torch.float32, device="npu:0")

    run(src0, dst)
    torch.npu.synchronize()

    torch.testing.assert_close(dst.cpu(), src0.cpu()[:1])
    print("vstore_first example passed")
    print(f"value={float(dst.cpu()[0]):.4f}")

if __name__ == "__main__":
    main()
```

预期结果：

```text
vstore_first example passed
value=1.0000
```

### Scalar 读取 UB 中的元素

矢量函数（VF）将数值 7 写入 `ub[0]`，随后 Scalar 读取 `ub[0]` 并写入 `out[0]`。两次访问使用同一个 `Buffer`，框架自动插入同步。输出 `out` 是包含一个 `uint32` 元素的 GM Tensor。

```python
import torch
import torch_npu
import cannbotdsl as cbd


@cbd.kernel
def read_ub_value(out: cbd.Tensor):
    ub = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.uint32, cbd.make_layout((64,)))
    with cbd.vf(mode="simd"):
        values = cbd.reg.vdups(7, cbd.dtypes.uint32)
        # Vector 将结果写入 UB。
        cbd.reg.vstore_first(ub, 0, values)

    # Scalar 读取同一个 UB Tensor，框架自动插入等待。
    out[0] = ub[0]


@cbd.host
def run(out):
    read_ub_value[1](out)


def main():
    out = torch.empty((1,), dtype=torch.uint32, device="npu")
    run(out)
    torch.npu.synchronize()
    assert out.cpu().item() == 7
    print("read_ub_value example passed")


if __name__ == "__main__":
    main()
```

**预期结果**

```text
read_ub_value example passed
```
