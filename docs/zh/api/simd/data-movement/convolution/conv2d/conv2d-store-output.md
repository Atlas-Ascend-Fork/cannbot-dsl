# conv2d_store_output

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

将`matmul`在L0C Buffer中生成的当前卷积结果块搬到GM，按NCHW顺序写入完整输出Tensor中的对应位置。搬运时完成NZ2DN排布转换，并将`float32`结果转换为目标的`float16`或`bfloat16`类型。

L0C Buffer结果矩阵的行对应输出空间位置（将输出高、宽按行展开），列对应输出通道。写回GM后，同一输出通道的空间数据按高、宽顺序存放，再排列下一个输出通道，如下图展示排布转换关系。。

![通过NZ2DN将卷积结果转换为NCHW输出](../../../../figures/conv2d_output_nc1hwc0_nchw.svg)

图中C表示输出通道，H、W表示输出特征图的高、宽；左侧为L0C Buffer中按通道分块的结果，右侧为NCHW输出。

## 函数原型

```python
conv2d_store_output(dst: Tensor, src: Tensor, tile: Conv2dTile, *, l2_cache_ctl: int = 0, unit_flag: int = 0) -> None
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| dst | 输出 | 目标GM输出 [`Tensor`](../../../data-structures/tensor-types/tensor/overview.md)。<br>必填，无默认值。类型为位于GM的`Tensor`，按NCHW排布，形状为`tile.spec.output_shape`；元素类型支持`float16`、`bfloat16`。 |
| src | 输入 | 待写回的L0C Buffer结果块。<br>必填，无默认值。类型为位于L0C Buffer的 [`Tensor`](../../../data-structures/tensor-types/tensor/overview.md)，元素类型为`float32`；使用`tile.l0c_view(...)` 获取当前块的有效视图。 |
| tile | 输入 | 根据`batch`、`group`、输出位置块编号`coord[0]` 和输出通道块编号`coord[1]`，确定结果在完整输出中的位置及有效范围。<br>必填，无默认值。类型为 [Conv2dTile](./conv2d-tile.md)，由 [spec.tile](./tile.md) 创建，须与源结果块和目标输出对应。 |
| l2_cache_ctl | 输入 | 可选，L2 Cache搬出策略。<br>默认值为`0`。支持编译期整数`0`、`1`、`2`、`4`。 |
| unit_flag | 输入 | 可选关键字参数，控制写回时对L0C Buffer单元标志位的操作。支持Python整数 `0`、`2`、`3`。<br>`0`（默认）：关闭UnitFlag。<br>`2`：等待标志位为1后读取L0C Buffer，搬出后保持为1，允许继续读取同一块结果。<br>`3`：等待标志位为1后读取L0C Buffer，搬出后复位为0，允许后续矩阵乘复用该块。 |

## 返回值说明

无返回值，结果写入dst。

## 约束说明

特征图加载、权重加载和结果写回须使用相同的卷积配置，并对应同一次分块计算。输入和权重须在加载完成后参与计算；沿输入通道分块计算时，只在第一块初始化累加结果，全部分块累加完成后再写回。

启用UnitFlag时，写入同一L0C块的 `matmul` 和写回操作须配套配置。沿输入通道多次累加时，前几次 `matmul` 使用 `unit_flag=2`，最后一次使用 `unit_flag=3` 将结果标记为可读。随后一次写回整个结果块时，`conv2d_store_output` 使用 `unit_flag=3`。详见 [UnitFlag特性说明](../../../compute/matrix/mmad-features/key-features-unit-flag.md)。

## 调用示例

下例完成一个1×1卷积计算块。输入高、宽为2、8，输入、输出通道数分别为16、32。矩阵乘完成后，`conv2d_store_output`将L0C Buffer结果写回NCHW输出。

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
    cbd.matmul(c_view, a_view, b_view, init=True, unit_flag=3)
    cbd.conv2d_store_output(output, c_view, tile, unit_flag=3)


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

输出形状为`(1, 32, 2, 8)`，各元素与CPU参考结果一致。
