# floor_div_safe

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

在AI CPU核函数中执行整数除法，允许指定除数为0时的返回值。

## 函数原型

```python
floor_div_safe(
    lhs: int | ScalarValue,
    rhs: int | ScalarValue,
    default: int | ScalarValue,
) -> int | ScalarValue
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `lhs` | 输入 | 整数被除数。 |
| `rhs` | 输入 | 整数除数。 |
| `default` | 输入 | 除数为0时返回的整数。 |

## 返回值说明

当`rhs`非零时返回`lhs // rhs`，为0时返回`default`。

## 约束说明

`floor_div_safe`是AI CPU核函数的内建函数，直接使用函数名调用。

## 调用示例

被除数为10。除数为4时返回2，除数为0时返回指定的默认值0。

```python
import numpy as np
import cannbotdsl as cbd
import cannbotdsl.aicpu


class Args:
    out: cbd.aicpu.gm_out(cbd.dtypes.int64)
    n: cbd.dtypes.int64
    divisor: cbd.dtypes.int64


@cbd.aicpu.aicpu_kernel
def example_floor_div_safe(args: Args):
    args.out[0] = floor_div_safe(args.n, args.divisor, 0)
    return 0


out = np.empty(1, dtype=np.int64)
status = example_floor_div_safe.run_host(out=out, n=10, divisor=4)
assert status == 0
assert out.tolist() == [2]
status = example_floor_div_safe.run_host(out=out, n=10, divisor=0)
assert status == 0
assert out.tolist() == [0]
```
