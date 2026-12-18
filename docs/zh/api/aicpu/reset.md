# reset

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

调用`arr.reset(value, length)`将AI CPU局部数组的前`length`个元素设为`value`，并将有效长度改为`length`。数组容量保持不变。

## 函数原型

```python
reset(self, value: int | ScalarValue, length: int | ScalarValue) -> None
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `value` | 输入 | 填充值，须与数组元素类型匹配。 |
| `length` | 输入 | 重置后的有效元素个数。 |

## 返回值说明

无返回值。

## 约束说明

`length`须大于等于0且不超过数组容量。重置后，`len(arr)`返回`length`，按下标访问的范围仍由数组容量决定。

## 调用示例

先保存第一个元素的值，再用同一数组保存新值。

```python
import numpy as np
import cannbotdsl as cbd
import cannbotdsl.aicpu


class Args:
    out: cbd.aicpu.gm_out(cbd.dtypes.int64)
    n: cbd.dtypes.int64


@cbd.aicpu.aicpu_kernel
def example_reset(args: Args):
    values = zeros(cbd.dtypes.int64, 2)
    values[0] = args.n
    args.out[0] = values[0]
    # 容量仍为 2，重置后只有第一个元素有效。
    values.reset(7, 1)
    args.out[1] = values[0]
    return 0


out = np.empty(2, dtype=np.int64)
status = example_reset.run_host(out=out, n=4)
assert status == 0
assert out.tolist() == [4, 7]
```
