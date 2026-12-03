# tile_count

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

根据每块大小，计算输出空间位置、输出通道和输入通道三个方向的块数，用于组织卷积循环。输出、输入通道均在单个分组内切分。

## 函数原型

```python
spec.tile_count(tile: Sequence[int]) -> tuple[int, int, int]
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| tile | 输入 | 每块大小 `(BM, BN, BC)`：BM为输出高、宽按行展开后构成空间位置，BN为输出通道数，BC为输入通道数；输入、输出通道均在当前分组内切分。<br>必填，无默认值。支持包含3个编译期整数的Tuple/List。BM、BN须为正的16的整数倍且不超过65535；BC为16或32；Kh×Kw×BC不超过32767。最大输入窗口高度乘输入宽度不得超过65535。 |

## 返回值说明

返回三个方向的块数。输出空间位置总数、每组输出通道数、每组输入通道数分别除以对应块长`BM`、`BN`、`BC`，三个商均向上取整。

## 约束说明

本方法使用的块大小须与后续 [spec.tile](./tile.md) 的块大小一致。

## 调用示例

计算覆盖整个输出空间、输出通道及输入通道分别需要多少块。

```python
import cannbotdsl as cbd


def main():
    spec = cbd.make_conv2d_spec(
        dtype=cbd.dtypes.float16,
        input_shape=(1, 16, 2, 8),
        filter_shape=(32, 16, 1, 1),
    )
    value = spec.tile_count((16, 32, 16))
    assert value == (1, 1, 1)
    print(value)


if __name__ == "__main__":
    main()
```

预期结果：

```text
(1, 1, 1)
```

可将返回的三个块数分别用作输出空间位置、输出通道和输入通道方向的循环上限，并用循环编号调用 [Conv2dSpec.tile](./tile.md) 取得当前切块。
