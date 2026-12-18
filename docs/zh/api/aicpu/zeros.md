# zeros

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

在AI CPU核函数中创建局部数组，所有元素初始化为0。

## 函数原型

```python
zeros(element: DType | CScalarType, length: int | ScalarValue) -> object
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `element` | 输入 | 数组元素类型，支持`int32`、`uint32`、`int64`和`uint64`，例如`cbd.dtypes.int64`。 |
| `length` | 输入 | 数组长度，须为非负整数。 |

## 返回值说明

返回容量和有效长度均为`length`的数组。

## 约束说明

`zeros`是AI CPU核函数的内建函数。创建后可直接按下标访问，下标须大于等于0且小于`length`。

## 调用示例

创建长度为2的数组，只修改第一个元素，第二个元素仍为0。

```python
import numpy as np
import cannbotdsl as cbd
import cannbotdsl.aicpu


class Args:
    out: cbd.aicpu.gm_out(cbd.dtypes.int64)
    n: cbd.dtypes.int64


@cbd.aicpu.aicpu_kernel
def example_zeros(args: Args):
    values = zeros(cbd.dtypes.int64, 2)
    values[0] = args.n
    args.out[0] = values[0]
    args.out[1] = values[1]
    return 0


out = np.empty(2, dtype=np.int64)
status = example_zeros.run_host(out=out, n=4)
assert status == 0
assert out.tolist() == [4, 0]
```
