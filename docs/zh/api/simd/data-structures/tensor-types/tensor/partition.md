# partition

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

根据参数`dim`指定的轴，为当前Tensor设置两路搬运分区规则，返回带分区标记的Tensor视图。指定`part_id`时，返回视图表示选中的分区；省略时，返回视图保留完整形状，并携带两路分区的规则。

在以下搬运路径中使用分区搬运时，对相应的Tensor调用`partition()`，并将返回视图作为该位置的搬运参数：

- **GM → UB**：对GM中的源Tensor分区，返回视图作为搬运源。
- **UB → GM**：对GM中的目标Tensor分区，返回视图作为搬运目标。
- **UB → L1 Buffer**：对L1 Buffer中的目标Tensor分区，返回视图作为搬运目标。ND目标不支持分区，详见[UB→L1 Buffer搬运约束](../../../data-movement/vector/ub-to-l1.md#约束说明)。
- **L0C Buffer → UB**：对L0C Buffer中的源Tensor调用`partition()`，省略`part_id`，返回保留完整形状、带分区标记的视图，作为搬运源。

## 函数原型

```python
partition(self, *, dim: int, part_id: int | ScalarValue = None, alignment: int = 1) -> Tensor
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `dim` | 输入 | 必填。两路搬运分区采用的逻辑轴，类型为Python整数。 |
| `part_id` | 输入 | 可选，选取的两路分区编号。默认值为`None`。 |
| `alignment` | 输入 | 可选，M轴分区的切分对齐粒度，类型为`int`。Python正整数，默认值为`1`。 |

**`dim`** 可选值：

- `0`：沿M轴分区。先将长度的一半向上取整，再向上补齐到`alignment`的整数倍，作为切分位置。第一块取前面部分，第二块取剩余部分。
- `1`：沿N轴分区。先将总长度向上补齐到32的整数倍，再除以2，作为切分位置。此时`alignment`必须为`1`。

**`part_id`** 可以是以下类型：

- `None`：默认值，不单独选择某一路；L0C Buffer → UB必须采用此值。
- `int`：静态编号，只能为0（第一路）或1（第二路）。
- `受支持的运行时整数`：动态选择0或1。

**`alignment`**

- `dim=0`：按指定粒度切分M。
- `dim=1`：只能为1，N分区使用硬件32列边界。

## 返回值说明

返回带分区信息的新Tensor。指定`part_id`时，逻辑形状中`dim`轴长度为所选分区的实际长度；省略时逻辑形状不变。保留原Tensor的`dtype`、`rank`、存储层级和物理布局；普通ND布局保留原逻辑跨度。

## 约束说明

- 对已不支持读取`stride`和`data_format`的变换视图调用本接口后，仍不支持读取这两个属性；可以通过`physical_layout`查看原数据的存储布局。读取规则见[形状变换后的跨度](./reshape.md#形状变换后的跨度)。
- 仅支持逻辑形状为非嵌套二维形状的Tensor。

## 调用示例

沿第一个维度切分视图并读取两个分区的形状。

```python
import torch
import torch_npu
import cannbotdsl as cbd


@cbd.kernel
def example_kernel(y):
    t = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.float32, cbd.make_layout((4, 8)))
    u = t.partition(dim=0, part_id=0)
    v = t.partition(dim=0, part_id=1)
    y[0] = u.shape[0]
    y[1] = u.shape[1]
    y[2] = v.shape[0]
    y[3] = v.shape[1]


@cbd.host
def run(y):
    example_kernel[1](y)


def main():
    y = torch.empty(4, dtype=torch.int64, device="npu")
    run(y)
    torch.npu.synchronize()
    assert y[:2].cpu().tolist() == [2, 8]
    print("第一分区 shape:", y[:2].cpu().tolist())
    assert y[2:].cpu().tolist() == [2, 8]
    print("第二分区 shape:", y[2:].cpu().tolist())


if __name__ == "__main__":
    main()
```

输入：

```text
shape=(4, 8), dim=0, part_id=0、1
```

预期结果：

```text
第一分区 shape: [2, 8]
第二分区 shape: [2, 8]
```
