# 随路量化与随路ReLU场景组合

## 特性说明

矩阵结果从L0C Buffer搬到GM、UB或L1 Buffer时，可按输出类型选用缩放、类型转换和激活。下图按目标位置列出硬件随路处理的组合。DSL的调用还须满足对应方向的目标布局、类型和单目标或双目标限制。

<a id="l0c-to-gm"></a>

### L0C Buffer→GM {#l0c→gm}

![L0C Buffer→GM硬件随路功能组合](../../../../figures/l0c2gm_function_combination.svg)

约束见[L0C Buffer→GM](../store/l0c-to-gm.md)。

<a id="l0c-to-ub"></a>

### L0C Buffer→UB {#l0c→ub}

![L0C Buffer→UB硬件随路功能组合](../../../../figures/l0c2ub_function_combination.svg)

约束见[L0C Buffer→UB](../store/l0c-to-ub.md)。

<a id="l0c-to-l1"></a>

### L0C Buffer→L1 Buffer {#l0c→l1}

![L0C Buffer→L1 Buffer硬件随路功能组合](../../../../figures/l0c2l1_function_combination.svg)

约束见[L0C Buffer→L1 Buffer](../store/l0c-to-l1.md)。

## 特性约束

使用`.relu().convert(...)`组合ReLU和带缩放的转换。目标Tensor的数据类型须与`convert`指定的类型一致。UB双目标模式不能组合ReLU或量化；NZ单目标的分形宽度须与输出类型匹配。

| 通路和目标 | DSL组合示例 | 适用条件 |
| --- | --- | --- |
| L0C Buffer→GM，ND | FP32累加结果经ReLU和标量缩放写为INT8 | GM目标声明为INT8。 |
| L0C Buffer→UB，NZ | FP32累加结果按标量系数写为INT8 | 使用单目标、C0=32的NZ布局。 |
| L0C Buffer→L1 Buffer，NZ | FP32累加结果转换为FP16，供下一次矩阵计算使用 | L1 Buffer目标声明为FP16 NZ。 |
| L0C Buffer→UB，双目标 | 同类型原值搬运 | 不能同时启用量化或ReLU。 |

## 使用示例

以下脚本生成同时含正值和负值的FP32 L0C Buffer结果，在一次`mem_copy`中执行ReLU和标量量化，写入INT8 GM目标。Host逐元素校验ReLU、缩放、舍入和饱和后的结果。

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
