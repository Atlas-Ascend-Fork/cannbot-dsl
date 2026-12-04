# 随路ReLU

## 特性说明

在L0C Buffer结果搬出时逐元素执行ReLU。负值写为0，非负值保留。对源使用[`relu`](../../../data-structures/tensor-types/tensor/relu.md)描述此次搬运的激活操作。

$
y_{ij}=\max(x_{ij},0)
$

其中，$x_{ij}$为L0C Buffer中的累加结果，$y_{ij}$为单独执行ReLU后写入的值。

## 特性约束

适用于L0C Buffer结果搬到GM、UB或L1 Buffer的受支持组合。L0C Buffer→UB双目标模式不能组合ReLU。同时需要缩放或转换时，见[随路量化与随路ReLU场景组合](./feature-quantization-relu.md)。

`convert(..., relu_limit=...)`还会限制输出上界，`negative_scale`为负值选择单独的缩放系数。`negative_scale`不能与ReLU或`relu_limit`组合。

## 使用示例

以下示例将形状为`(16, 48)`的FP32矩阵乘结果从L0C Buffer按行写入GM，搬出时执行ReLU。L0C Buffer源按NZ存放，GM目标按ND存放，步长为`(48, 1)`。

![L0C Buffer结果执行ReLU后按行写入GM](../../../../../guide/figures/matrix-l0c-gm-relu-layout.svg)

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
