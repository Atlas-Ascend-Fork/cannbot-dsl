# tile

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

根据块大小和块编号，确定本次处理的输出位置、输出通道和输入通道，并推导需要加载的输入特征图区域。返回 [Conv2dTile](./conv2d-tile.md)，供后续卷积搬运接口使用；本方法不搬运数据，也不执行计算。

## 函数原型

```python
spec.tile(
    *,
    tile: Sequence[int],
    coord: Sequence[int | ScalarValue],
    batch: int | ScalarValue = 0,
    group: int | ScalarValue = 0,
) -> Conv2dTile
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| tile | 输入 | 每块大小 `(BM, BN, BC)`：BM为输出高、宽按行展开后构成空间位置，BN为输出通道数，BC为输入通道数；输入、输出通道均在当前分组内切分。<br>必填，无默认值。支持包含3个编译期整数的Tuple/List。BM、BN须为正的16的整数倍且不超过65535；BC为16或32；Kh×Kw×BC不超过32767。最大输入窗口高度乘输入宽度不得超过65535。 |
| coord | 输入 | 当前块编号 `(m_idx, n_idx, ci_idx)`，依次选择第几个输出空间位置块、输出通道块和输入通道块。编号从0开始，不是元素起始下标。例如 `(0, 0, 0)` 选择三个方向的第一块。<br>必填，无默认值。支持包含3个整数的Tuple/List；各项须大于等于0，且小于 [tile_count](./tile-count.md) 返回的对应块数。 |
| batch | 输入 | 可选，选择当前处理的输入样本，编号从0开始。<br>默认值为`0`，即第一个批次。支持整数，范围为 `[0, spec.batch_size)`。 |
| group | 输入 | 可选，选择当前处理的卷积分组，输入、输出通道均在该组内切块，组编号从0开始。<br>默认值为`0`，即第一个分组。支持整数，范围为 `[0, spec.groups)`。 |



## 返回值说明

返回 [Conv2dTile](./conv2d-tile.md)，包含当前块的起点、尾块裁剪后的有效长度、输入窗口以及用于后续搬运和矩阵计算的视图方法。

## 约束说明

同一块的特征图加载、权重加载、窗口展开和输出写回须使用相互匹配的切块信息；运行时传入的编号也须在有效范围内。

## 调用示例

创建一个卷积切块，使用该切块完成1×1卷积并校验结果。

```python
import cannbotdsl as cbd
import torch
import torch_npu


@cbd.kernel
def conv2d(x, weight, output):
    dtype = cbd.dtypes.float16
    spec = cbd.make_conv2d_spec(
        dtype=dtype, input_shape=(1, 16, 2, 8), filter_shape=(32, 16, 1, 1)
    )
    tile = spec.tile(tile=(16, 32, 16), coord=(0, 0, 0))
    fmap = cbd.make_conv2d_fmap_l1(dtype, spec, tile=(16, 16))
    weights = cbd.Buffer(cbd.MemLoc.L1, dtype, cbd.make_layout((32, 16))).permute(1, 0)
    a = cbd.Buffer(cbd.MemLoc.L0A, dtype, cbd.make_layout((16, 16)))
    b = cbd.Buffer(cbd.MemLoc.L0B, dtype, cbd.make_layout((32, 16))).permute(1, 0)
    c = cbd.Buffer(cbd.MemLoc.L0C, cbd.dtypes.float32, cbd.make_layout((16, 32)))

    cbd.conv2d_load_fmap(fmap, x, tile)
    cbd.conv2d_load_filter(weights, weight, tile)
    a_view = tile.l0a_view(a)
    b_view = tile.l0b_view(b)
    c_view = tile.l0c_view(c)
    cbd.conv2d_load_im2col(a_view, fmap, tile)
    cbd.mem_copy(b_view, tile.l1b_view(weights))
    cbd.matmul(c_view, a_view, b_view, init=True)
    cbd.conv2d_store_output(output, c_view, tile)


@cbd.host
def run(x, weight, output):
    conv2d[1](x, weight, output)


if __name__ == "__main__":
    x = ((torch.arange(256).reshape(1, 16, 2, 8) % 13 - 6) / 8).half()
    w = ((torch.arange(512).reshape(32, 16, 1, 1) % 7 - 3) / 8).half()
    y = torch.empty((1, 32, 2, 8), dtype=torch.float16, device="npu")
    run(x.npu(), w.npu(), y)
    torch.npu.synchronize()
    expected = torch.nn.functional.conv2d(x.float(), w.float()).half()
    torch.testing.assert_close(y.cpu(), expected, rtol=0, atol=0)
    print("Conv2dTile example passed")
```

预期结果：

```text
Conv2dTile example passed
```

参见 [conv2d_load_fmap调用示例](./conv2d-load-fmap.md#调用示例)。
