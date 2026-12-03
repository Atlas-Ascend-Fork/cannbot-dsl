# Array

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

创建固定长度的同类型标量数组，可通过`init`指定初始值。`Array`用于保存Kernel运行时使用的标量，例如跨循环迭代使用的索引、偏移和标记。

## 函数原型

```python
Array(dtype: DType, length: int, *, init: tuple[bool | int | float, ...] | list[bool | int | float] | None = None) -> Array
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `dtype` | 输入 | 必填。元素类型，支持`dtypes.bool`、`dtypes.int8`、`dtypes.uint8`、`dtypes.int16`、`dtypes.uint16`、`dtypes.int32`、`dtypes.uint32`、`dtypes.int64`、`dtypes.uint64`、`dtypes.float16`、`dtypes.bfloat16`、`dtypes.float32`、`dtypes.float64`。具体说明见[数据类型](./data-types.md)。 |
| `length` | 输入 | 必填。元素数量，须为`1`至`2**63 - 1`范围内的Python整数。 |
| `init` | 输入 | 可选。默认值为`None`，表示不初始化元素。也可传入长度等于`length`的`list`或`tuple`，每项须为符合`dtype`要求的Python常量。 |

## 返回值说明

返回可按整数下标读写的`Array`对象。

| 属性 | 类型 | 说明 |
| --- | --- | --- |
| `length` | `int` | 数组的元素数量，与构造时传入的`length`一致。 |
| `element_type` | 类型描述 | 数组元素的存储类型。 |

假设`a`是返回的数组，`a[i]` 读取下标为`i`的元素，`a[i] = value`写入该元素，`len(a)` 获取元素数量。遍历时可以用`for i in range(len(a)):` 配合`a[i]` 访问各元素。多个变量引用同一个`Array`时，共享该数组的内容。

## 约束说明

- 在Kernel或其调用的`jit`中创建和访问`Array`。VF或SIMT区域内不能创建或访问`Array`，可在区域外读取标量后传入。
- 如果需要在分支或循环外访问数组，应在进入分支或循环前创建数组。
- 未提供初始值时，每个元素须先写入再读取。
- 下标`i`可以是Python整数或运行时整数，必须满足`0 ≤ i < a.length`。运行时下标不会自动检查越界。
- 写入值可以是符合元素类型要求的Python常量，或与元素类型相同的运行时标量。运行时标量类型不同时须先转换。例如，元素类型为`dtypes.int32`时，可用`a[0] = cannbotdsl.dtypes.int32(value)` 转换后写入。

## 调用示例

创建包含四个`int64`元素的数组，将第二个元素改为`9`，把全部元素写入输出Tensor，并在Host侧校验结果。

```python
import torch
import torch_npu
import cannbotdsl as cbd


@cbd.kernel
def example_kernel(y):
    a = cbd.Array(cbd.dtypes.int64, 4, init=[1, 2, 3, 4])
    a[1] = 9
    for i in cbd.range(4):
        y[i] = a[i]


@cbd.host
def run(y):
    example_kernel[1](y)


def main():
    y = torch.empty(4, dtype=torch.int64, device="npu")
    run(y)
    torch.npu.synchronize()
    assert y.cpu().tolist() == [1, 9, 3, 4]
    print(y.cpu().tolist())


if __name__ == "__main__":
    main()
```

预期结果：

```text
[1, 9, 3, 4]
```
