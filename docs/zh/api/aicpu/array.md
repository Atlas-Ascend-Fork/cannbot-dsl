# array

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

在AI CPU核函数中创建指定容量的局部数组。省略`capacity`时，用于声明局部类中的数组字段。

## 函数原型

```python
array(element: DType | CScalarType, capacity: int | ScalarValue | None = None) -> object
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `element` | 输入 | 数组元素类型，支持`int32`、`uint32`、`int64`和`uint64`，例如`cbd.dtypes.int64`。 |
| `capacity` | 输入 | 数组最多可存放的元素个数，须为非负整数。省略时仅声明字段类型。 |

## 返回值说明

| 使用场景 | 写法 | 返回值 |
| --- | --- | --- |
| 创建局部数组 | `values = array(cbd.dtypes.int64, 2)` | 容量为2、初始有效长度为0的数组对象。 |
| 声明局部类的数组字段 | `values: array(cbd.dtypes.int64)` | 数组字段的类型声明。此时不分配存储空间。 |

## 约束说明

- 下标按数组容量检查，须满足`0 <= i < capacity`。按下标写入不会改变有效长度。
- `len(values)`返回有效长度。[append](./append.md)从有效元素的末尾追加数据，[reset](./reset.md)可重新设置有效长度。

## 调用示例

创建一个容量为2的数组，追加一个元素后读取该元素。

```python
import numpy as np
import cannbotdsl as cbd
import cannbotdsl.aicpu


class Args:
    out: cbd.aicpu.gm_out(cbd.dtypes.int64)
    n: cbd.dtypes.int64


@cbd.aicpu.aicpu_kernel
def example_array(args: Args):
    values = array(cbd.dtypes.int64, 2)
    values.append(args.n)
    args.out[0] = values[0]
    return 0


out = np.empty(1, dtype=np.int64)
status = example_array.run_host(out=out, n=4)
assert status == 0
assert out.tolist() == [4]
```
