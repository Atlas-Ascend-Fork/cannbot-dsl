# L0C Buffer→GM {#l0c→gm}

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

<span id="搬运说明"></span>

将L0C Buffer中的矩阵计算结果写回GM，支持按行、按列或按NZ分形保存。搬出时可按目标类型进行转换、量化或激活，也可对GM已有结果执行原子更新。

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
| `dst` | 输入/输出 | GM目标Tensor。按行输出见[NZ2ND](../store-features/feature-nz2nd.md)，按列输出见[NZ2DN](../store-features/feature-nz2dn.md)，分形输出见[NZ2NZ](../store-features/feature-nz2nz.md)。原子模式下会读取目标原值。 |
| `src` | 输入 | L0C Buffer累加结果Tensor。`src.relu()`启用随路ReLU，`src.convert(dtype, scale=...)`指定转换及缩放，转换结果的元素类型须与GM目标一致。 |
| `options` | 输入 | 可选，默认值为`None`。`l2_cache_ctl`可取0、1、2、4。`atomic`选择覆盖、加法、取小或取大（`"none"`、`"add"`、`"min"`、`"max"`），不能同时传`atomic_add`。FP32原值写入NZ目标时可配置[channel_split](../store-features/feature-fp32-channel-split.md)。与矩阵乘配合的`unit_flag`见[UnitFlag特性说明](../../../compute/matrix/mmad-features/key-features-unit-flag.md)。配置对象由[copy_options](../../basic/copy-options.md#参数说明)创建。 |

## 返回值说明

返回`None`。默认将搬运结果写入`dst`；启用原子操作时，将结果与`dst`的原值按指定模式合并后写回。

## 约束说明

- **目标匹配**。GM目标的逻辑形状、元素类型和物理布局须与搬出结果匹配。
- **原子写回**。默认覆盖GM目标。启用原子操作时，目标元素类型须支持所选模式。GM目标为`uint8`时，启用原子操作仅支持`atomic="add"`。
- **随路功能组合**。类型转换与激活可搭配的方式见[L0C Buffer→GM随路功能组合](../store-features/feature-quantization-relu.md#l0c-to-gm)。

## 调用示例

以下示例将形状为(16, 48)的FP32矩阵乘结果从L0C Buffer写回行连续的GM目标，在Host侧用矩阵乘结果校验每个元素。

![NZ源矩阵按逻辑行写入ND目标](../../../../../guide/figures/matrix-l0c-gm-layout.svg)

```python
import cannbotdsl as cbd
import torch
import torch_npu

M, K, N = 16, 32, 48

@cbd.kernel
def store_kernel(a, b, out):
    l1_a = cbd.Buffer(cbd.MemLoc.L1, cbd.dtypes.float16, cbd.make_layout((M, K)))
    l1_b = cbd.Buffer(cbd.MemLoc.L1, cbd.dtypes.float16, cbd.make_layout((N, K)))
    l0a = cbd.Buffer(cbd.MemLoc.L0A, cbd.dtypes.float16, cbd.make_layout((M, K)))
    l0b = cbd.Buffer(cbd.MemLoc.L0B, cbd.dtypes.float16, cbd.make_layout((N, K)))
    l0c = cbd.Buffer(cbd.MemLoc.L0C, cbd.dtypes.float32, cbd.make_layout((M, N)))
    cbd.mem_copy(l1_a, a)
    cbd.mem_copy(l1_b, b)
    cbd.mem_copy(l0a, l1_a)
    cbd.mem_copy(l0b, l1_b)
    cbd.matmul(l0c, l0a, l0b, init=True)
    cbd.mem_copy(out, l0c)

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
    print("L0C->GM example passed")

if __name__ == "__main__":
    main()
```

预期结果：

```text
L0C->GM example passed
```
