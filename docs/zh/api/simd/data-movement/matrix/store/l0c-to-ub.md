# L0C Buffer→UB {#l0c→ub}

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

<span id="搬运说明"></span>

将L0C Buffer矩阵结果送到UB，供矢量核继续处理。单目标模式写入一个AIV；双目标模式沿M轴或N轴拆分矩阵，由两个AIV分别接收。

<span id="store-feature-combinations"></span>

下图展示L0C Buffer结果搬到UB时的随路功能组合。双目标模式仅支持同类型原值搬运，不能叠加量化或ReLU。

![L0C Buffer→UB随路功能组合](../../../../figures/l0c2ub_function_combination.svg)

## 函数原型

```python
mem_copy(
    dst: Tensor | tuple[Tensor, ...] | list[Tensor],
    src: Tensor | tuple[Tensor, ...] | list[Tensor],
    options: CopyOptions | None = None,
) -> None
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `dst` | 输出 | UB目标Tensor，按接收的数据类型和排布声明。双目标模式的容量要求见[约束说明](#约束说明)。 |
| `src` | 输入 | L0C Buffer源Tensor。单目标搬出时，使用[`src.convert(dtype)`](../../../data-structures/tensor-types/tensor/convert.md)指定目的元素类型，使用`src.relu()`启用ReLU。转换时可指定缩放系数`scale`，默认值为1。双目标使用`src.partition(dim=...)`，省略`part_id`。 |
| `options` | 输入 | 可选，默认值为`None`。单目标使用`dst_subblock=0`或`1`指定AIV，默认AIV0。单目标FP32原值搬到NZ时可配置[channel_split](../store-features/feature-fp32-channel-split.md)。双目标省略`dst_subblock`，不组合量化、ReLU或显式通道拆分。矩阵乘与搬出配合使用的`unit_flag`见[UnitFlag特性说明](../../../compute/matrix/mmad-features/key-features-unit-flag.md)。配置对象由[copy_options](../../basic/copy-options.md#参数说明)创建。 |

### UB目标布局

| 布局 | 单目标搬出 | 双目标搬出 |
| --- | --- | --- |
| ND | 支持类型转换、量化和ReLU，适用组合见[场景组合表](../store-features/feature-quantization-relu.md#quantization-relu-combinations)。 | 源类型为`float32`或`int32`，两个目标均与源同类型。 |
| DN | 使用转置视图。目标起点、M方向连续长度和步长按字节计算，均须为32的倍数。见[NZ2DN](../store-features/feature-nz2dn.md)。 | 不支持。 |
| NZ | 支持转换或量化。例如，`float32`可量化为`int8`并写入C0=32的目标；4位输出使用`int4x2`，按[通道合并布局](../store-features/feature-low-bit-channel-merge.md)存放。 | 源和两个目标均须为`float32`。见[双目标模式](../store-features/feature-dual-destination.md)。 |

### 支持的数据类型

| L0C源元素类型 | 单目标UB目的元素类型 |
| --- | --- |
| `float32` | `float32`、`float16`、`bfloat16`、`int8`、`uint8`、`int4x2`、`float8_e4m3fn`、`hifloat8` |
| `int32` | `int32`、`float16`、`bfloat16`、`int8`、`uint8`、`int4x2` |

## 返回值说明

返回`None`。搬运结果写入`dst`。

## 约束说明

双目标搬出时，每个AIV的UB须独立容纳分配给它的分区，包括该分区物理布局中的间隔和补齐。

## 调用示例

<a id="l0c-ub-example"></a>

<a id="l0c→ub-搬运示例"></a>

将矩阵乘结果从L0C Buffer搬入ND UB，再写回GM，与Host参考结果比较。

```python
import cannbotdsl as cbd
import torch
import torch_npu

M = K = N = 32

@cbd.kernel
def store_kernel(a, b, out):
    l1_a = cbd.Buffer(cbd.MemLoc.L1, cbd.dtypes.float16, cbd.make_layout((M, K)))
    l1_b = cbd.Buffer(cbd.MemLoc.L1, cbd.dtypes.float16, cbd.make_layout((N, K)))
    l0a = cbd.Buffer(cbd.MemLoc.L0A, cbd.dtypes.float16, cbd.make_layout((M, K)))
    l0b = cbd.Buffer(cbd.MemLoc.L0B, cbd.dtypes.float16, cbd.make_layout((N, K)))
    l0c = cbd.Buffer(cbd.MemLoc.L0C, cbd.dtypes.float32, cbd.make_layout((M, N)))
    ub = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.float32, cbd.make_layout((M, N)))
    cbd.mem_copy(l1_a, a)
    cbd.mem_copy(l1_b, b)
    cbd.mem_copy(l0a, l1_a)
    cbd.mem_copy(l0b, l1_b)
    cbd.matmul(l0c, l0a, l0b, init=True)
    cbd.mem_copy(ub, l0c)
    if cbd.get_subblock_id() == 0:
        cbd.mem_copy(out, ub)

@cbd.host
def launch(a, b, out):
    store_kernel[1](a, b, out)

def main():
    a_cpu = (torch.arange(M * K).reshape(M, K) % 7 - 3).to(torch.float16)
    b_cpu = (torch.arange(N * K).reshape(N, K) % 5 - 2).to(torch.float16)
    a, b = a_cpu.to("npu:0"), b_cpu.to("npu:0")
    out = torch.empty((M, N), dtype=torch.float32, device="npu:0")
    launch(a, b, out)
    torch.npu.synchronize()
    reference = a_cpu.float() @ b_cpu.float().t()
    torch.testing.assert_close(out.cpu(), reference, rtol=0, atol=0)
    print("L0C->UB example passed")

if __name__ == "__main__":
    main()
```

预期结果：

```text
L0C->UB example passed
```
