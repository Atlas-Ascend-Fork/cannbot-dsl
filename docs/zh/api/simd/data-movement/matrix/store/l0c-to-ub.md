# L0C Buffer→UB {#l0c→ub}

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

<span id="搬运说明"></span>

将L0C Buffer矩阵结果送到UB，供矢量核继续处理。单目标模式写入一个AIV；双目标模式沿M轴或N轴拆分矩阵，由两个AIV分别接收。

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
| `dst` | 输出 | UB目标Tensor，按接收的数据类型和排布声明。双目标模式下，每个AIV的目标须容纳分配到的分区。 |
| `src` | 输入 | L0C Buffer源Tensor。单目标可使用`src.convert(...)`或`src.relu()`描述随路处理。双目标使用`src.partition(dim=...)`，省略`part_id`。 |
| `options` | 输入 | 可选，默认值为`None`。单目标使用`dst_subblock=0`或`1`指定AIV，默认AIV0。单目标FP32原值搬到NZ时可配置[channel_split](../store-features/feature-fp32-channel-split.md)。双目标省略`dst_subblock`，不组合量化、ReLU或显式通道拆分。矩阵乘与搬出配合使用的`unit_flag`见[UnitFlag特性说明](../../../compute/matrix/mmad-features/key-features-unit-flag.md)。配置对象由[copy_options](../../basic/copy-options.md#参数说明)创建。 |

| UB目标 | 使用条件 |
| --- | --- |
| ND | 可按目标类型组合转换、量化或ReLU，见[随路功能组合](../store-features/feature-quantization-relu.md#l0c-to-ub)。 |
| DN | 使用转置视图表达，限单目标。目标起点、M方向连续长度和步长折算为字节后须按32字节对齐，见[NZ2DN](../store-features/feature-nz2dn.md)。 |
| NZ | 单目标可按目标类型转换或量化，例如将FP32结果量化为INT8并写入C0=32的目标。低位宽单目标输出见[Int8 Channel Merge](../store-features/feature-low-bit-channel-merge.md)。双目标仅支持FP32原值搬运，见[双目标模式](../store-features/feature-dual-destination.md)。 |

## 返回值说明

返回`None`。搬运结果写入`dst`。

## 约束说明

使用[L0C Buffer到UB双目标模式](../store-features/feature-dual-destination.md)时，源、目标须同类型；每个AIV的UB须独立覆盖所接收分区的物理范围。NZ双目标须保留C0=16的FP32分形，DN目标限单目标。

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
