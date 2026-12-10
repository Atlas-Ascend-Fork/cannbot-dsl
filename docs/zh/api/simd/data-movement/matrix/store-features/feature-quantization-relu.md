# 随路量化与随路ReLU场景组合

## 特性说明

下表列出L0C矩阵结果搬出时，[随路量化](./feature-quantization.md)与[普通ReLU](./feature-relu.md)的常用写法。两者同时启用时，先将负输入置零，再执行量化。

<span id="quantization-relu-combinations"></span>

| 使用场景 | 传给`mem_copy`的源视图 |
| --- | --- |
| 仅执行ReLU | `src.relu()` |
| 仅执行标量量化 | `src.convert(dtype, scale=s)` |
| 仅执行逐列量化 | `src.convert(dtype, scale=table)` |
| ReLU + 标量量化 | `src.relu().convert(dtype, scale=s)` |
| ReLU + 逐列量化 | `src.relu().convert(dtype, scale=table)` |

`dtype`为目的元素类型，`s`为整张矩阵共用的缩放系数，`table`为按输出列编码的量化参数表。

## 特性约束

- 搬出到UB的双目标模式仅支持同类型原值搬运，不能叠加量化或ReLU。
- 搬出到单个NZ目标时，目标分形宽度须与输出类型匹配。各通路的要求见[L0C→GM](../store/l0c-to-gm.md)、[L0C→UB](../store/l0c-to-ub.md)和[L0C→L1](../store/l0c-to-l1.md)。

## 使用示例

以下代码先将FP32矩阵乘结果中的负值置零，再乘以`2.0`，量化为INT8并写入GM。

```python
import cannbotdsl as cbd
import torch
import torch_npu


@cbd.kernel
def store_kernel(a, b, out):
    l1_a = cbd.Buffer(cbd.MemLoc.L1, cbd.dtypes.float16, cbd.make_layout((16, 32)))
    l1_b = cbd.Buffer(cbd.MemLoc.L1, cbd.dtypes.float16, cbd.make_layout((32, 32)))
    l0a = cbd.Buffer(cbd.MemLoc.L0A, cbd.dtypes.float16, cbd.make_layout((16, 32)))
    l0b = cbd.Buffer(cbd.MemLoc.L0B, cbd.dtypes.float16, cbd.make_layout((32, 32)))
    acc = cbd.Buffer(cbd.MemLoc.L0C, cbd.dtypes.float32, cbd.make_layout((16, 32)))
    cbd.mem_copy(l1_a, a)
    cbd.mem_copy(l1_b, b)
    cbd.mem_copy(l0a, l1_a)
    cbd.mem_copy(l0b, l1_b)
    cbd.matmul(acc, l0a, l0b, init=True)
    value = acc.relu().convert(cbd.dtypes.int8, scale=2.0)
    cbd.mem_copy(out, value)


@cbd.host
def run(a, b, out):
    store_kernel[1](a, b, out)


def main():
    a = (torch.arange(16 * 32).reshape(16, 32) % 161 - 80).half() / 4
    b = torch.eye(32, dtype=torch.float16) * 4
    out = torch.full((16, 32), -1, dtype=torch.int8, device="npu:0")
    run(a.to("npu:0"), b.to("npu:0"), out)
    torch.npu.synchronize()

    matrix = a.float() @ b.float().t()
    expected = (matrix.relu() * 2.0).round().clamp(0, 127).to(torch.int8)
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)
    print("ReLU and quantization example passed")


if __name__ == "__main__":
    main()
```

预期结果：

```text
ReLU and quantization example passed
```
