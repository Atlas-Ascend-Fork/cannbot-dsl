# cv_valid_extent

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

查询Tensor按指定轴进行两路分区时，某一路分区的有效长度。可与相同轴和对齐设置的[Tensor.partition](../tensor/partition.md)配合使用。

## 函数原型

```python
cv_valid_extent(tensor: Tensor, *, axis: int, alignment: int = 1, part_id: int | ScalarValue) -> ScalarValue
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `tensor` | 输入 | 需要查询分区有效长度的Tensor。 |
| `axis` | 输入 | 分区轴，取值为`0`或`1`。 |
| `alignment` | 输入 | 可选，默认值为`1`。`axis=0`时指定分区对齐粒度；`axis=1`时只能为`1`，N方向采用固定的隐式对齐规则，详见约束说明。 |
| `part_id` | 输入 | 分区编号，取值为`0`或`1`，可为整数或运行时整数。 |

## 返回值说明

返回指定分区沿`axis`方向的有效元素数量。

## 约束说明

- `tensor`须为二维Tensor。
- `alignment`须为正整数；`axis=1`时只能为`1`。
- `axis=1`时，沿N方向按固定的16元素粒度确定分区跨度，与Tensor的`dtype`无关。设实际N长度为`N`，分区跨度为$16\left\lceil N/32\right\rceil$，即先将N向上对齐到32元素的整数倍，再除以2；`alignment=1`不表示按1元素粒度分割。
- 与`Tensor.partition`配合时，查询和分区须使用相同的轴与对齐粒度。

## 调用示例

以下示例查询长度为16的轴在两路分区中的有效长度。

```python
import torch
import torch_npu
import cannbotdsl as cbd


@cbd.kernel
def kernel(out):
    tile = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.float16, cbd.make_layout((16, 32)))
    out[0] = cbd.cv_valid_extent(tile, axis=0, part_id=0)
    out[1] = cbd.cv_valid_extent(tile, axis=0, part_id=1)


@cbd.host
def run(out):
    kernel[1](out)



def main():
    out = torch.zeros((2,), dtype=torch.int64, device="npu")
    run(out)
    torch.npu.synchronize()
    assert out.cpu().tolist() == [8, 8]
    print(out.cpu().tolist())


if __name__ == "__main__":
    main()
```

预期结果：

```text
[8, 8]
```
