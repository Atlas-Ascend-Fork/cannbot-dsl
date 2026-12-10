# reshape

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

在保持当前Tensor的逻辑元素顺序和元素总数不变的前提下，返回采用参数`shape`指定形状的新视图。新视图与当前Tensor共享存储，不搬运或重排实际数据。

## 函数原型

```python
reshape(self, *shape: Shape) -> Tensor
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `shape` | 输入 | 必填。新旧逻辑元素总数必须相同，变换后的逻辑形状可以是以下类型： |

**`shape`**

- `多个 int 位置参数`：逐维提供静态非负整数长度。
- `tuple[int, ...]`：指定各维的静态非负整数长度。
- `list[int]`：与tuple形式含义相同。
- `含运行时整数值的 tuple 或 list`：指定包含动态长度的目标形状，也可将各维长度分别作为位置参数传入。

最多允许一个维度设为 `-1`，根据元素总数推导该维长度。原形状须在编译时确定且各维长度非负，其他目标维度须为编译时确定的正整数；推导结果须为非负整数。

## 返回值说明

返回新Tensor，逻辑形状改为目标形状，`rank`随新形状确定；`dtype`、`memloc`不变，并共享原存储。

### 形状变换后的跨度

`reshape`、`flatten`或`unflatten`改变形状后，ND视图满足以下任一条件时，可读取`stride`和`data_format`：

- 视图按行连续存放。除首维长度外，其余各维长度和所有维度的步长均为编译期整数常量。
- 变换前后的各维长度及原视图的各维步长均为编译期正整数，且维度拆分或合并未跨越存储间隔。判断间隔时忽略长度为`1`的维度。

其他情况可通过`physical_layout`查看物理布局。

## 约束说明

无

## 调用示例

调整二维视图的形状并读回两个维度。

```python
import torch
import torch_npu
import cannbotdsl as cbd


@cbd.kernel
def example_kernel(y):
    t = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.float32, cbd.make_layout((4, 8)))
    u = t.reshape(8, 4)
    y[0] = u.shape[0]
    y[1] = u.shape[1]


@cbd.host
def run(y):
    example_kernel[1](y)


def main():
    y = torch.empty(2, dtype=torch.int64, device="npu")
    run(y)
    torch.npu.synchronize()
    assert y.cpu().tolist() == [8, 4]
    print("shape:", y.cpu().tolist())


if __name__ == "__main__":
    main()
```

输入：

```text
原 shape=(4, 8), dtype=float32
t.reshape(8, 4)
```

预期结果：

```text
shape: [8, 4]
```
