# simt.mul

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

计算两个输入的乘积。`float16`、`bfloat16`的计算结果遵循`CAST_RINT`模式舍入。

在实数定义域内，数学关系为：

$$
r=\mathrm{lhs}\cdot \mathrm{rhs}
$$

## 函数原型

```python
simt.mul(lhs: ScalarValue | int | float, rhs: ScalarValue | int | float) -> ScalarValue
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| lhs | 输入 | 左乘数，float16、bfloat16或float32标量。 |
| rhs | 输入 | 右乘数，float16、bfloat16或float32标量；数据类型与`lhs`相同。 |

## 返回值说明

返回计算结果，数据类型与`lhs`相同，不修改输入。

| 输入情况 | 返回值 |
| --- | --- |
| 零与无穷值相乘 | `NaN` |
| 非零值与无穷值相乘（无`NaN`输入） | 无穷值 |
| 零与有限值相乘 | 零 |
| 任一输入为`NaN` | `NaN` |

非`NaN`结果的符号由两个输入的符号决定：同号为正，异号为负。

## 约束说明

无

## 调用示例

使用一组固定输入调用`simt.mul`，校验并打印结果。

```python
import torch
import torch_npu
import cannbotdsl as cbd


@cbd.kernel
def example_kernel(src, dst):
    with cbd.vf(mode='simt'):
        lhs = src[0]
        rhs = src[1]
        result = cbd.simt.mul(lhs, rhs)
        dst[0] = result


@cbd.host
def run(src, dst):
    example_kernel[cbd.dim3(1), cbd.dim3(1)](src, dst)


def main():
    src = torch.tensor([2, 3], dtype=torch.float32, device='npu')
    dst = torch.empty((1,), dtype=torch.float32, device='npu')
    run(src, dst)
    torch.npu.synchronize()
    expected = torch.tensor([6], dtype=torch.float32)
    torch.testing.assert_close(dst.cpu(), expected, rtol=1e-05, atol=1e-06)
    print(dst.cpu().tolist())


if __name__ == "__main__":
    main()
```

预期结果：

```text
[6.0]
```
