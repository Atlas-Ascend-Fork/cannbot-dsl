# ceil_div

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

在AI CPU核函数中计算两个整数相除后向上取整的结果。

## 函数原型

```python
ceil_div(lhs: int | ScalarValue, rhs: int | ScalarValue) -> int | ScalarValue
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `lhs` | 输入 | 整数被除数。 |
| `rhs` | 输入 | 整数除数。 |

## 返回值说明

返回向上取整的整数商。

## 约束说明

`ceil_div`是AI CPU核函数的内建函数。除数`rhs`不能为0。

## 调用示例

每块最多处理4个元素，处理10个元素共需3块。

```python
import numpy as np
import cannbotdsl as cbd
import cannbotdsl.aicpu


class Args:
    out: cbd.aicpu.gm_out(cbd.dtypes.int64)
    n: cbd.dtypes.int64


@cbd.aicpu.aicpu_kernel
def example_ceil_div(args: Args):
    args.out[0] = ceil_div(args.n, 4)
    return 0


out = np.empty(1, dtype=np.int64)
status = example_ceil_div.run_host(out=out, n=10)
assert status == 0
assert out.tolist() == [3]
```
