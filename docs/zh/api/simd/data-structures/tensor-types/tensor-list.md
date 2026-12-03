# TensorList

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 定义

`TensorList`表示运行时传入的一组Tensor。Host调用时传入非空Tensor列表或元组，由框架创建`TensorList`对象。

## 基本用法

在Host入口和Kernel中使用`TensorList`标注列表参数。提前编译时可使用[TensorListSpec](../../../utils/compilation/specs/tensor_list_spec.md)描述元素和列表长度。

| 属性或用法 | 说明 |
| --- | --- |
| `xs.length` | 获取列表长度。 |
| `xs[i]` | 在设备代码中按非负整数下标获取Tensor。 |

例如，列表中的Tensor为长度至少为1的一维Tensor时，可以在Kernel中读取第一个Tensor的首个元素。

```python
import cannbotdsl as cbd


@cbd.kernel
def read_first(xs: cbd.TensorList, y):
    first = xs[0]
    y[0] = first[0]
```

完整的编译、调用和结果校验见[TensorListSpec调用示例](../../../utils/compilation/specs/tensor_list_spec.md#调用示例)。

## 约束说明

- 列表不能为空，各Tensor的数据类型和维数须一致，且须满足入口参数的规格。
- 不支持直接遍历或使用`len(xs)`；在Kernel内可通过`xs.length`和下标访问元素。
- 不支持负数下标，运行时下标的有效范围由调用方保证。
