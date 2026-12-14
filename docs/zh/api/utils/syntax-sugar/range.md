# range

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

在DSL的`for`循环中，Python内建的`range`和`cannbotdsl.range`都可用来指定循环的起点、终点和步长。需要展开设备端循环时，可使用`cannbotdsl.range`的`unroll`或`unroll_full`参数，分别请求按指定因子展开或完全展开。

计数循环、编译期展开和条件分支的使用方法见[控制流](../../../guide/programming/compilation/staging.md)。

## 函数原型

**Python内建range**

```python
range(stop, /) -> range
range(start, stop, step=1, /) -> range
```

**cannbotdsl.range**

```python
range(
    *args: int | ScalarValue,
    unroll: int | None = None,
    unroll_full: bool = False,
)
```

两种写法都接受一至三个位置参数，分别对应`(stop)`、`(start, stop)`和`(start, stop, step)`。

## 参数说明

| **参数** | **输入/输出** | **说明** |
| --- | --- | --- |
| `start` | 输入 | 可选，循环起点，默认值为`0`。设备循环支持Python整数或运行时整数。 |
| `stop` | 输入 | 必选，循环终点，循环不包含该值。设备循环支持Python整数或运行时整数。 |
| `step` | 输入 | 可选，循环步长，默认值为`1`。设备循环支持Python整数或运行时整数，且须为正值。 |
| `unroll` | 输入 | 仅适用于`cannbotdsl.range`。默认值为`None`。指定展开因子时，须传入编译期已知的正Python整数。例如，`unroll=4`请求按因子4展开。 |
| `unroll_full` | 输入 | 仅适用于`cannbotdsl.range`。接受编译期已知的Python布尔值，默认值为`False`。设置为`True`时请求完全展开。 |

## 返回值说明

- Python内建`range`在普通Python中返回可迭代的`range`对象。在DSL的`for`语句中，用它指定迭代范围。
- `cannbotdsl.range`用于在`for ... in`中声明迭代范围，调用本身不提供可独立使用的返回对象。

## 约束说明

- `cannbotdsl.range`须直接用在`@host`、`@jit`或`@kernel`及其调用范围内的`for`循环中。
- 设备循环中，`start`、`stop`和`step`的运行时整数类型须能统一。无法统一时，先显式转换为相同的整数类型。
- `unroll`和`unroll_full=True`互斥。编译器根据展开提示优化设备循环，实际展开结果取决于编译器。编译期展开循环体使用[**range_constexpr**](./range-constexpr.md)。
- 运行时循环的限制和错误示例见[**控制流使用约束**](../../../guide/programming/compilation/staging.md#使用约束)。

## 调用示例

在同一个Kernel中，先用带起点、终点和步长的Python内建`range`求和，再用`cannbotdsl.range`请求按因子展开和完全展开。

```python
import torch
import torch_npu
import cannbotdsl as cbd


@cbd.kernel
def range_kernel(out):
    total = 0
    for i in range(2, 8, 2):
        total = total + i
    out[0] = total

    total = 0
    for i in cbd.range(8, unroll=4):
        total = total + i
    out[1] = total

    total = 0
    for i in cbd.range(4, unroll_full=True):
        total = total + i
    out[2] = total


@cbd.host
def run(out):
    range_kernel[1](out)


def main():
    out = torch.zeros(3, dtype=torch.int64, device="npu")
    run(out)
    result = out.cpu().tolist()
    assert result == [12, 28, 6]
    print(result)


if __name__ == "__main__":
    main()
```

预期结果如下。

```text
[12, 28, 6]
```
