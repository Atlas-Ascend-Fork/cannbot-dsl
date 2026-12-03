# pad

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

为Tensor的末尾若干维指定前后填充量，返回包含填充规则的视图。原范围内的元素保持不变，新增位置由填充模式决定。

例如，原形状为 `(2, 3)` 时：

- `pad=(0, 2)`：每行末尾增加两列。
- `pad=(0, 0, 0, 2)`：在末尾增加两行。
- `pad=(0, 2, 0, 2)`：同时增加行和列。

原来的左上角`2×3`区域保持不变；常量填充时，超出原范围的位置使用`value`指定的值。

## 函数原型

```python
pad(self, pad: tuple[int, ...] | list[int], mode: str = "constant", value: ScalarValue | int | float | None = None) -> Tensor
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `pad` | 输入 | 填充量的元组或列表，从末尾维度开始，每两个值依次表示该维前、后的填充量。 |
| `mode` | 输入 | 可选，填充模式，支持 `"constant"` 和 `"replicate"`，默认值为 `"constant"`。 |
| `value` | 输入 | 可选，常量填充的值。默认值为`None`，常量填充时使用`0`；`"replicate"` 模式使用边界值。 |

## 返回值说明

返回填充后形状的Tensor视图，`dtype`与原Tensor相同。调用`mem_copy(dst, src.pad(...))`时，将原数据和填充值写入`dst`；`pad()`本身不分配存储或写入数据。

## 约束说明

- `pad`必须包含非空的前后填充量对，不能超过Tensor维数；填充量须为非负整数。
- `"replicate"` 模式不接受非零填充值。
- 将填充视图用于搬运时，填充模式、宽度和布局须满足对应搬运方向的要求，见[搬运方向说明](../../../data-movement/overview.md#搬运方向说明)。

## 调用示例

在每行末尾填充值−7，并核对搬运后的两行数据。

```python
import torch
import torch_npu
import cannbotdsl as cbd


@cbd.kernel
def example_kernel(x, y):
    result = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.float16, cbd.make_layout((2, 16)))
    cbd.mem_copy(result, x.pad((0, 6), value=-7.0))
    cbd.mem_copy(y, result.flatten())


@cbd.host
def run(x, y):
    example_kernel[1](x, y)


def main():
    x = torch.arange(20, dtype=torch.float16, device="npu").reshape(2, 10)
    y = torch.empty(32, dtype=torch.float16, device="npu")
    run(x, y)
    torch.npu.synchronize()
    assert y.cpu().reshape(2, 16).tolist() == [[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, -7.0, -7.0, -7.0, -7.0, -7.0, -7.0], [10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0, 19.0, -7.0, -7.0, -7.0, -7.0, -7.0, -7.0]]
    print(y.cpu().reshape(2, 16).tolist())


if __name__ == "__main__":
    main()
```

输入：

```text
x=arange(20).reshape(2, 10), dtype=float16
pad=(0, 6), value=-7.0
```

预期结果：

```text
[[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, -7.0, -7.0, -7.0, -7.0, -7.0, -7.0], [10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0, 19.0, -7.0, -7.0, -7.0, -7.0, -7.0, -7.0]]
```
