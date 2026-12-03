# simt.fmax

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

返回两个输入中的较大值。

当输入均为有限数时，结果满足：

$$
r=\max(\mathrm{lhs},\mathrm{rhs})
$$

## 函数原型

```python
simt.fmax(lhs: ScalarValue | int | float, rhs: ScalarValue | int | float) -> float16 | bfloat16 | float32
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| lhs | 输入 | 左输入值，`float16`、`bfloat16`或`float32`标量。 |
| rhs | 输入 | 右输入值，`float16`、`bfloat16`或`float32`标量；数据类型与`lhs`相同。 |

## 返回值说明

返回计算结果，数据类型与输入相同，不修改输入。

| 输入情况 | 返回值 |
| --- | --- |
| 仅一个输入为`NaN` | 另一个输入 |
| 两个输入均为`NaN` | `NaN` |

## 约束说明

无

## 调用示例

使用一组固定输入调用`simt.fmax`，校验并打印结果。

```python
import torch
import torch_npu
import cannbotdsl as cbd


@cbd.kernel
def example_kernel(src, dst):
    with cbd.vf(mode='simt'):
        lhs = src[0]
        rhs = src[1]
        result = cbd.simt.fmax(lhs, rhs)
        dst[0] = result


@cbd.host
def run(src, dst):
    example_kernel[cbd.dim3(1), cbd.dim3(1)](src, dst)


def main():
    src = torch.tensor([2, 3], dtype=torch.float16, device='npu')
    dst = torch.empty((1,), dtype=torch.float16, device='npu')
    run(src, dst)
    torch.npu.synchronize()
    expected = torch.tensor([3], dtype=torch.float16)
    torch.testing.assert_close(dst.cpu(), expected, rtol=1e-05, atol=1e-06)
    print(dst.cpu().tolist())


if __name__ == "__main__":
    main()
```

预期结果：

```text
[3.0]
```
