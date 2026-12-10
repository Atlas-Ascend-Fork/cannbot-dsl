# 随路ReLU

## 特性说明

L0C矩阵结果搬出时，使用`mem_copy(dst, src.relu())`对每个元素执行普通ReLU：负值置零，非负值保持原值。输入为`[-3, 0, 2]`时，写入结果为`[0, 0, 2]`。

## 特性约束

L0C搬出到UB的双目标模式不支持随路ReLU。普通ReLU的源视图用法见[relu](../../../data-structures/tensor-types/tensor/relu.md)，同时启用量化时见[场景组合表](./feature-quantization-relu.md#quantization-relu-combinations)。

## 使用示例

以下代码将FP32矩阵乘结果写入GM，并在写入时将负值置零。

```python
import cannbotdsl as cbd
import torch
import torch_npu


M, K, N = 16, 32, 48


@cbd.kernel
def relu_store_kernel(a, b, out_relu):
    l1a = cbd.Buffer(cbd.MemLoc.L1, cbd.dtypes.float16, cbd.make_layout((M, K)))
    l1b = cbd.Buffer(cbd.MemLoc.L1, cbd.dtypes.float16, cbd.make_layout((N, K)))
    l0a = cbd.Buffer(cbd.MemLoc.L0A, cbd.dtypes.float16, cbd.make_layout((M, K)))
    l0b = cbd.Buffer(cbd.MemLoc.L0B, cbd.dtypes.float16, cbd.make_layout((N, K)))
    acc = cbd.Buffer(cbd.MemLoc.L0C, cbd.dtypes.float32, cbd.make_layout((M, N)))
    cbd.mem_copy(l1a, a)
    cbd.mem_copy(l1b, b)
    cbd.mem_copy(l0a, l1a)
    cbd.mem_copy(l0b, l1b)
    cbd.matmul(acc, l0a, l0b, init=True)
    cbd.mem_copy(out_relu, acc.relu())


@cbd.host
def run(a, b, out_relu):
    relu_store_kernel[1](a, b, out_relu)


def main():
    a = (torch.arange(M * K).reshape(M, K) % 7 - 3).half()
    b = (torch.arange(N * K).reshape(N, K) % 5 - 2).half()
    out_relu = torch.empty((M, N), dtype=torch.float32, device="npu:0")
    run(a.to("npu:0"), b.to("npu:0"), out_relu)
    torch.npu.synchronize()

    acc = a.float() @ b.float().t()
    torch.testing.assert_close(out_relu.cpu(), acc.relu(), rtol=0, atol=0)
    print("ReLU store to GM example passed")


if __name__ == "__main__":
    main()
```

预期结果：

```text
ReLU store to GM example passed
```
