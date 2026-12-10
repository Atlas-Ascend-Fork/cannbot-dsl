# unflatten

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

将当前Tensor的`dim`轴按`sizes`指定的长度拆分为多个轴，返回共享原存储的新视图。拆分后各轴长度的乘积等于原轴长度，本操作不搬运或重排实际数据。

## 函数原型

```python
unflatten(self, dim: int, sizes: Shape) -> Tensor
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `dim` | 输入 | 必填。需要拆分的逻辑轴，类型为`int`。 |
| `sizes` | 输入 | 必填。拆分后各轴的长度。 |

**`sizes`** 可以是以下类型：

- `tuple[int, ...]`：指定各维的静态正整数长度。
- `list[int]`：与tuple形式含义相同。
- `含运行时整数的 tuple 或 list`：指定运行时才能确定的正整数长度。

序列不能为空，各长度必须为正整数，乘积必须等于`self.shape[dim]`。

## 返回值说明

返回新Tensor，逻辑形状将指定轴拆分为给定长度，`rank`随新形状确定；`dtype`、`memloc`不变，并共享原存储。

返回视图的`stride`和`data_format`读取规则见[形状变换后的跨度](./reshape.md#形状变换后的跨度)。

## 约束说明

- Tensor须至少有一个轴，形状须直接列出各轴长度，如`(2, 3)`；不支持`((2, 3), 4)`这样的嵌套形状。
- `dim`必须为Python整数，范围为 $-\mathrm{self.rank}\le\mathrm{dim}<\mathrm{self.rank}$。负数轴编号从末轴向前计数，`-1`表示最后一轴。

## 调用示例

将一个维度拆为两个维度，检查结果的三维形状。

```python
import torch
import torch_npu
import cannbotdsl as cbd


@cbd.kernel
def example_kernel(y):
    t = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.float32, cbd.make_layout((4, 8)))
    u = t.unflatten(1, (2, 4))
    y[0] = u.shape[0]
    y[1] = u.shape[1]
    y[2] = u.shape[2]


@cbd.host
def run(y):
    example_kernel[1](y)


def main():
    y = torch.empty(3, dtype=torch.int64, device="npu")
    run(y)
    torch.npu.synchronize()
    assert y.cpu().tolist() == [4, 2, 4]
    print("shape:", y.cpu().tolist())


if __name__ == "__main__":
    main()
```

输入：

```text
原 shape=(4, 8), dtype=float32
t.unflatten(1, (2, 4))
```

预期结果：

```text
shape: [4, 2, 4]
```
