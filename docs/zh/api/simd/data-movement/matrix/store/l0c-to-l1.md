# L0C Buffer→L1 Buffer {#l0c→l1}

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

<span id="搬运说明"></span>

将L0C Buffer累加结果写入L1 Buffer，供后续矩阵计算或搬运使用。支持按NZ分形保存，也可写入满足对齐条件的ND或DN目标。

<span id="store-feature-combinations"></span>

下图展示L0C Buffer结果写入L1 Buffer时，随路处理与目标布局的组合。

![L0C Buffer→L1 Buffer随路功能组合](../../../../figures/l0c2l1_function_combination.svg)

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
| `dst` | 输出 | L1 Buffer目标Tensor，元素类型和物理布局须与预期输出一致。使用稠密行连续目标时显式声明`data_format="nd"`，列连续输出可使用交换轴的目标视图。NZ分形宽度须与输出类型和通道配置匹配，见[NZ2NZ](../store-features/feature-nz2nz.md)。 |
| `src` | 输入 | L0C Buffer源Tensor。使用`src.convert(dtype)`指定目的元素类型，使用`src.relu()`启用ReLU。转换时可指定缩放系数`scale`，默认值为1。量化与ReLU的组合见[场景组合表](../store-features/feature-quantization-relu.md#quantization-relu-combinations)。 |
| `options` | 输入 | 可选，默认值为`None`。FP32原值写入NZ L1 Buffer时，可用[channel_split](../store-features/feature-fp32-channel-split.md)选择匹配的分形宽度；`unit_flag`用于与矩阵乘配合，详见[UnitFlag特性说明](../../../compute/matrix/mmad-features/key-features-unit-flag.md)。片上目标不使用GM原子写入或非零缓存策略。配置对象由[copy_options](../../basic/copy-options.md#参数说明)创建。 |

### 支持的数据类型

| L0C源元素类型 | L1目的元素类型 |
| --- | --- |
| `float32` | `float32`、`float16`、`bfloat16`、`int8`、`uint8`、`int4x2`、`float8_e4m3fn`、`hifloat8` |
| `int32` | `int32`、`float16`、`bfloat16`、`int8`、`uint8`、`int4x2` |

## 返回值说明

返回`None`。搬运结果写入`dst`。

## 约束说明

ND、DN目标每次只支持一个矩阵，累加器的C0行步长须为1。目标起点、连续维长度和目标步长折算为字节后均须按32字节对齐。

## 调用示例

将FP32累加结果转换为FP16并写入L1 Buffer，再读回参与矩阵乘，在Host侧校验结果。

```python
import cannbotdsl as cbd
import torch
import torch_npu

M, K, N = 16, 48, 48

@cbd.kernel
def store_kernel(a, b, eye, out):
    l1_a = cbd.Buffer(cbd.MemLoc.L1, cbd.dtypes.float16, cbd.make_layout((M, K)))
    l1_b = cbd.Buffer(cbd.MemLoc.L1, cbd.dtypes.float16, cbd.make_layout((N, K)))
    l0a = cbd.Buffer(cbd.MemLoc.L0A, cbd.dtypes.float16, cbd.make_layout((M, K)))
    l0b = cbd.Buffer(cbd.MemLoc.L0B, cbd.dtypes.float16, cbd.make_layout((N, K)))
    l0c = cbd.Buffer(cbd.MemLoc.L0C, cbd.dtypes.float32, cbd.make_layout((M, N)))
    result_l1 = cbd.Buffer(cbd.MemLoc.L1, cbd.dtypes.float16, cbd.make_layout((M, N)))
    eye_l1 = cbd.Buffer(cbd.MemLoc.L1, cbd.dtypes.float16, cbd.make_layout((N, N)))
    cbd.mem_copy(l1_a, a)
    cbd.mem_copy(l1_b, b)
    cbd.mem_copy(l0a, l1_a)
    cbd.mem_copy(l0b, l1_b)
    cbd.matmul(l0c, l0a, l0b, init=True)
    cbd.mem_copy(result_l1, l0c.convert(cbd.dtypes.float16))
    cbd.mem_copy(eye_l1, eye)
    cbd.mem_copy(l0a, result_l1)
    cbd.mem_copy(l0b, eye_l1)
    cbd.matmul(l0c, l0a, l0b, init=True)
    cbd.mem_copy(out, l0c)

@cbd.host
def launch(a, b, eye, out):
    store_kernel[1](a, b, eye, out)

def main():
    a_cpu = (torch.arange(M * K).reshape(M, K) % 7 - 3).to(torch.float16)
    b_cpu = (torch.arange(N * K).reshape(N, K) % 5 - 2).to(torch.float16)
    a, b = a_cpu.to("npu:0"), b_cpu.to("npu:0")
    out = torch.empty((M, N), dtype=torch.float32, device="npu:0")
    eye = torch.eye(N, dtype=torch.float16).to("npu:0")
    launch(a, b, eye, out)
    torch.npu.synchronize()
    reference = (a_cpu.float() @ b_cpu.float().t()).half().float()
    torch.testing.assert_close(out.cpu(), reference, rtol=0, atol=0)
    print("L0C->L1 example passed")

if __name__ == "__main__":
    main()
```

预期结果：

```text
L0C->L1 example passed
```
