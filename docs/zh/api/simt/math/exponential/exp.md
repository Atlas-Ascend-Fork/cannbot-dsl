# simt.exp

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

计算以自然常数e为底、输入为指数的幂。

在实数定义域内，数学关系为：

$$
r=e^{x}
$$

## 函数原型

```python
simt.exp(x: ScalarValue | int | float) -> ScalarValue
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| x | 输入 | 输入值，float16、bfloat16或float32标量。 |

## 返回值说明

返回计算结果，数据类型与`x`相同，不修改输入。

| 输入情况 | 返回值 |
| --- | --- |
| `±0` | `1` |
| `+inf` | `+inf` |
| `-inf` | `+0` |
| `NaN` | `NaN` |
| 结果超过返回类型的表示范围 | 溢出为`+inf` |

## 约束说明

无

## 调用示例

使用一组固定输入调用`simt.exp`，校验并打印结果。

```python
import torch
import torch_npu
import cannbotdsl as cbd


@cbd.kernel
def example_kernel(src, dst):
    with cbd.vf(mode='simt'):
        x = src[0]
        result = cbd.simt.exp(x)
        dst[0] = result


@cbd.host
def run(src, dst):
    example_kernel[cbd.dim3(1), cbd.dim3(1)](src, dst)


def main():
    src = torch.tensor([1], dtype=torch.float32, device='npu')
    dst = torch.empty((1,), dtype=torch.float32, device='npu')
    run(src, dst)
    torch.npu.synchronize()
    expected = torch.tensor([2.718281828459045], dtype=torch.float32)
    torch.testing.assert_close(dst.cpu(), expected, rtol=1e-05, atol=1e-06)
    print(dst.cpu().tolist())


if __name__ == "__main__":
    main()
```

预期结果：

```text
[2.7182817459106445]
```
