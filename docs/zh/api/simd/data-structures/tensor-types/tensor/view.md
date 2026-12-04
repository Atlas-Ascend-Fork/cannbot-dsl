# view

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

返回与当前Tensor共享存储的新视图，支持两种用法：

- 指定目标形状：按目标形状和连续步长访问原存储，元素类型不变。
- 指定目标元素类型：按新类型解释原有字节，元素的数值不进行转换。

创建视图不复制数据。通过视图写入数据时，会修改同一份存储。需要保持原Tensor的逻辑元素顺序和元素总数来调整形状时，使用[reshape](./reshape.md)。

## 函数原型

```python
view(self, *shape: Shape | DType, dtype: DType | None = None) -> Tensor
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| <span id="shape-可选值"></span>`shape` | 输入 | 目标形状，可逐维传入整数，或传入一个元组、列表。各维长度可为编译时确定的非负整数，或运行时非负整数。目标形状至少包含一个维度。例如，`(0, 8)` 表示0行8列，`()` 不是有效的目标形状。最多允许一个`-1`：原形状须在编译时确定且各维长度非负，其他目标维度须在编译时确定且为正整数，原元素总数须能被其他目标维度的乘积整除。 |
| <span id="dtype-可选值"></span>`dtype` | 输入 | 目标元素类型，类型为`DType`，默认`None`。也可作为单个位置参数传入，例如`t.view(dtypes.int16)`。使用此用法时，原Tensor各维长度须为正，末维步长须为1；改用更宽的类型时，末维长度和其他维度的步长均须能被目标位宽与原位宽的比值整除。目标类型更窄时，末维长度按位宽比例增加。类型定义见[数据类型](../../data-types.md)。 |

## 返回值说明

返回与原Tensor共享存储的Tensor，原对象不变。

- **shape模式**：`shape`改为目标形状，`rank`随之确定，逻辑和物理布局按目标形状的连续步长生成；`dtype`、`memloc`不变。调用者须保证按该布局访问原存储是有效的。
- **dtype模式**：`dtype`改为目标类型，末维长度和非末维步长按源/目标位宽比例调整，生成对应物理布局。目标类型与原类型相同时，返回原Tensor。

## 约束说明

- 位置参数和`dtype`关键字参数不能同时使用。
- 两种用法均只支持8、16、32、64位的非布尔标量元素类型。
- 使用目标形状时，调用方须保证按目标连续布局访问的数据位于已分配的存储内。
- 仅支持逻辑格式和物理格式均为ND的Tensor。
- 原Tensor的逻辑布局和物理布局均不能包含嵌套tuple，二者维数必须相同且大于0。
- 支持GM、UB、L1 Buffer、L0A Buffer、L0B Buffer、L0C Buffer、BIAS、SSBUF、FBUF和FBUF_ACT。各片上存储空间的完整容量见[搬运量与存储边界](../../../data-movement/constraints.md#搬运量与存储边界)。

## 调用示例

下面在UB中创建形状为`(4, 8)`的`float32` Tensor，分别调整形状和元素类型，并将视图的形状写入输出Tensor。

```python
import torch
import torch_npu
import cannbotdsl as cbd


@cbd.kernel
def example_kernel(y):
    t = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.float32, cbd.make_layout((4, 8)))
    u = t.view(8, 4)
    v = t.view((8, 4))
    w = t.view(dtype=cbd.dtypes.int16)
    y[0] = u.shape[0]
    y[1] = u.shape[1]
    y[2] = v.shape[0]
    y[3] = v.shape[1]
    y[4] = w.shape[0]
    y[5] = w.shape[1]


@cbd.host
def run(y):
    example_kernel[1](y)


def main():
    y = torch.empty(6, dtype=torch.int64, device="npu")
    run(y)
    torch.npu.synchronize()
    assert y[:2].cpu().tolist() == [8, 4]
    print("位置参数 shape:", y[:2].cpu().tolist())
    assert y[2:4].cpu().tolist() == [8, 4]
    print("元组参数 shape:", y[2:4].cpu().tolist())
    assert y[4:].cpu().tolist() == [4, 16]
    print("dtype 参数 shape:", y[4:].cpu().tolist())


if __name__ == "__main__":
    main()
```

输入：

```text
shape=(4, 8), dtype=float32
位置形状=(8, 4)，元组形状=(8, 4)，目标 dtype=int16
```

预期结果：

```text
位置参数 shape: [8, 4]
元组参数 shape: [8, 4]
dtype 参数 shape: [4, 16]
```
