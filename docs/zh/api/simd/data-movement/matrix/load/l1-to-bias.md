# L1 Buffer→BIAS {#l1→bias}

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

<span id="搬运说明"></span>

将L1 Buffer中的一维偏置向量加载到BIAS，供矩阵乘通过`bias`读取。同一输出列的各行使用同一偏置值。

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
| `dst` | 输出 | BIAS中的连续一维Tensor。浮点偏置的目标类型为`float32`，整数偏置的目标类型为`int32`。目标逻辑长度须至少等于源的有效长度。 |
| `src` | 输入 | L1 Buffer中的连续一维Tensor，源视图决定有效元素数。`float16`、`bfloat16`在搬运时转换为`float32`；`float32`、`int32`原类型搬入。 |
| `options` | 输入 | 可选，默认值为`None`。使用默认配置即可。浮点偏置扩宽由两端元素类型确定，无须配置`mx_scale`或调用`src.convert(...)`。配置对象由[copy_options](../../basic/copy-options.md#参数说明)创建。 |

## 返回值说明

返回`None`。搬运结果写入`dst`。

## 约束说明

- **地址对齐**。L1 Buffer源起始地址须按32字节对齐，BIAS目标起始地址须按64字节对齐。不能通过行间隔拼接多个偏置块。
- **搬运长度**。有效元素数向上补齐至16的整数倍，按补齐后的元素数读写。每16个`float16`或`bfloat16`源元素读取32字节，转换为`float32`后写入64字节。每16个`float32`或`int32`源元素各读取和写入64字节。
- **存储边界**。L1 Buffer源和BIAS目标的实际分配范围须覆盖补齐后的读写范围。目标偏移与本次写入字节数之和不得超过BIAS的4096字节容量。参与后续计算的填充元素须设置为该计算所需的值。

## 调用示例

以下示例将L1 Buffer中的FP16偏置加载到FP32 BIAS，执行带偏置的矩阵乘，在Host侧逐元素校验输出。

```python
import cannbotdsl as cbd
import torch
import torch_npu

M, K, N = 32, 64, 48

@cbd.kernel
def matmul_with_bias(a_t, b, bias, out):
    l1_a = cbd.Buffer(cbd.MemLoc.L1, cbd.dtypes.float16, cbd.make_layout((K, M)))
    l1_b = cbd.Buffer(cbd.MemLoc.L1, cbd.dtypes.float16, cbd.make_layout((K, N)))
    l0a = cbd.Buffer(cbd.MemLoc.L0A, cbd.dtypes.float16, cbd.make_layout((M, K)))
    l0b = cbd.Buffer(cbd.MemLoc.L0B, cbd.dtypes.float16, cbd.make_layout((N, K)))
    l0c = cbd.Buffer(cbd.MemLoc.L0C, cbd.dtypes.float32, cbd.make_layout((M, N)))
    l1_bias = cbd.Buffer(cbd.MemLoc.L1, cbd.dtypes.float16, cbd.make_layout((N,)), data_format="nd")
    bias_table = cbd.Buffer(cbd.MemLoc.BIAS, cbd.dtypes.float32, cbd.make_layout((N,)))
    cbd.mem_copy(l1_bias, bias)
    cbd.mem_copy(bias_table, l1_bias)
    cbd.mem_copy(l1_a, a_t)
    cbd.mem_copy(l1_b, b)
    cbd.mem_copy(l0a, l1_a.permute(1, 0))
    cbd.mem_copy(l0b, l1_b.permute(1, 0))
    cbd.matmul(l0c, l0a, l0b, bias=bias_table, init=True)
    cbd.mem_copy(out, l0c)

@cbd.host
def launch(a_t, b, bias, out):
    matmul_with_bias[1](a_t, b, bias, out)

def main():
    a_t_cpu = ((torch.arange(K * M).reshape(K, M) % 7) - 3).to(torch.float16)
    b_cpu = ((torch.arange(K * N).reshape(K, N) % 5) - 2).to(torch.float16)
    a_t, b = a_t_cpu.to("npu:0"), b_cpu.to("npu:0")
    out = torch.empty((M, N), dtype=torch.float32, device="npu:0")
    bias_cpu = (torch.arange(N) % 11 - 5).to(torch.float16)
    bias = bias_cpu.to("npu:0")
    launch(a_t, b, bias, out)
    torch.npu.synchronize()
    reference = a_t_cpu.float().t() @ b_cpu.float() + bias_cpu.float()
    torch.testing.assert_close(out.cpu(), reference, rtol=0, atol=0)
    print("L1->BIAS example passed")

if __name__ == "__main__":
    main()
```

预期结果：

```text
L1->BIAS example passed
```
