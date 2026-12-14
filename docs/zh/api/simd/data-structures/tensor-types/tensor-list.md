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

## 约束说明

- 列表不能为空，各Tensor的数据类型和维数须一致，且须满足入口参数的规格。
- 不支持直接遍历或使用`len(xs)`；在Kernel内可通过`xs.length`和下标访问元素。
- 不支持负数下标，运行时下标的有效范围由调用方保证。

## 调用示例

输入列表包含两个长度为 8 的 Tensor。核函数通过 `xs[0]` 取得第一个 Tensor，将它的首个元素写入输出。复制整个 Tensor 的示例见 [TensorListSpec](../../../utils/compilation/specs/tensor_list_spec.md#调用示例)。

```python
import cannbotdsl as cbd
import torch
import torch_npu


@cbd.kernel
def read_first(xs: cbd.TensorList, y):
    first = xs[0]
    y[0] = first[0]


@cbd.host
def copy_first(xs: cbd.TensorList, y):
    read_first[1](xs, y)


def main():
    spec = cbd.TensorSpec((8,), cbd.dtypes.float16)
    list_spec = cbd.TensorListSpec(spec, length=2)
    out_spec = cbd.TensorSpec((1,), cbd.dtypes.float16)
    program = cbd.compile(copy_first, list_spec, out_spec)
    xs = [
        torch.arange(1, 9, dtype=torch.float16, device="npu"),
        torch.full((8,), 10, dtype=torch.float16, device="npu"),
    ]
    y = torch.empty((1,), dtype=torch.float16, device="npu")
    program(xs, y)
    torch.npu.synchronize()
    torch.testing.assert_close(y.cpu(), xs[0].cpu()[:1])
    print("output:", y.cpu().tolist())


if __name__ == "__main__":
    main()
```

**预期结果**

```text
output: [1.0]
```
