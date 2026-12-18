# append

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

调用`arr.append(value)`在AI CPU局部数组的有效元素末尾追加一个元素，有效长度增加1。

## 函数原型

```python
append(self, value: int | ScalarValue) -> None
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `value` | 输入 | 追加的元素值，须与数组元素类型匹配。 |

## 返回值说明

无返回值。

## 约束说明

数组不会自动扩容。追加前，有效长度须小于数组容量。

## 调用示例

向[array](./array.md)创建的数组依次追加两个元素，计算两者之和。

```python
import numpy as np
import cannbotdsl as cbd
import cannbotdsl.aicpu


class Args:
    out: cbd.aicpu.gm_out(cbd.dtypes.int64)
    n: cbd.dtypes.int64


@cbd.aicpu.aicpu_kernel
def example_append(args: Args):
    values = array(cbd.dtypes.int64, 2)
    values.append(args.n)
    values.append(args.n + 1)
    args.out[0] = values[0] + values[1]
    return 0


out = np.empty(1, dtype=np.int64)
status = example_append.run_host(out=out, n=4)
assert status == 0
assert out.tolist() == [9]
```
