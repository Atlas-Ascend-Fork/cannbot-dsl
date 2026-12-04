# conv2d_load_im2col

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

按卷积规则从L1 Buffer特征图中提取每个输出位置所需的输入窗口，将窗口内的数据展开为矩阵的一行，并把当前计算块搬入L0A Buffer，供`matmul`作为左矩阵使用。本接口只提取、重排数据，不进行乘加计算。

窗口按`spec`中的步长移动，按膨胀率取点，超出输入边界的位置补零。相邻窗口重叠时，同一输入值会出现在多行中。窗口展开原理及配图参见 [load3d功能说明](../load3d/load3d.md#功能说明)。展开矩阵描述的是逻辑关系，L0A Buffer中实际采用矩阵计算所需的分形排布。

## 函数原型

```python
conv2d_load_im2col(dst: Tensor, src: Tensor, tile: Conv2dTile) -> None
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| dst | 输出 | 目标L0A Buffer [`Tensor`](../../../data-structures/tensor-types/tensor/overview.md)。<br>必填，无默认值。底层缓冲区按 `(BM, Kh×Kw×BC)` 预留容量，元素类型须与`tile.spec.dtype`相同，支持`float16`、`bfloat16`。 |
| src | 输入 | 源L1 Buffer [`Tensor`](../../../data-structures/tensor-types/tensor/overview.md)，表示输入特征图区域。<br>必填，无默认值。类型为位于L1 Buffer的`Tensor`，数据按NC1HWC0排布，须与当前`tile`对应；元素类型须与`tile.spec.dtype`相同。 |
| tile | 输入 | 确定当前输出位置块、输入通道块及其所需输入窗口，并提供步长、填充和膨胀率等卷积配置。<br>必填，无默认值。类型为 [Conv2dTile](./conv2d-tile.md)，由 [spec.tile](./tile.md) 创建，须与源特征图加载时的切块信息及目标视图匹配。 |

## 返回值说明

无返回值，结果写入dst。

## 约束说明

特征图加载、权重加载和结果写回须使用相同的卷积配置，并对应同一次分块计算。输入和权重须在加载完成后参与计算；沿输入通道分块计算时，只在第一块初始化累加结果，全部分块累加完成后再写回。

## 调用示例

将 `(1, 16, 2, 9)` 特征图按3×2窗口、步长1、上下各补零1展开到L0A Buffer，得到16个输出位置、每个位置96个元素。为校验结果，将展开矩阵乘单位矩阵后写回GM，不执行完整卷积。

```python
import torch
import torch_npu
import cannbotdsl as cbd


@cbd.kernel
def expand(x, identity, y):
    spec = cbd.make_conv2d_spec(
        dtype=cbd.dtypes.float16,
        input_shape=(1, 16, 2, 9),
        filter_shape=(32, 16, 3, 2),
        padding=(1, 1, 0, 0),
    )
    tile = spec.tile(tile=(16, 16, 16), coord=(0, 0, 0))
    fmap = cbd.make_conv2d_fmap_l1(cbd.dtypes.float16, spec, tile=(16, 16))
    a = cbd.Buffer(cbd.MemLoc.L0A, cbd.dtypes.float16, cbd.make_layout((16, 96)))
    cbd.conv2d_load_fmap(fmap, x, tile)
    cbd.conv2d_load_im2col(tile.l0a_view(a), fmap, tile)

    # L0A 无直接写回 GM 的通路，乘单位矩阵以读回展开结果。
    b_l1 = cbd.Buffer(cbd.MemLoc.L1, cbd.dtypes.float16, cbd.make_layout((96, 96)))
    b = cbd.Buffer(cbd.MemLoc.L0B, cbd.dtypes.float16, cbd.make_layout((96, 96)))
    c = cbd.Buffer(cbd.MemLoc.L0C, cbd.dtypes.float32, cbd.make_layout((16, 96)))
    cbd.mem_copy(b_l1, identity)
    cbd.mem_copy(b, b_l1)
    cbd.matmul(c, a, b, init=True)
    cbd.mem_copy(y, c)


@cbd.host
def run(x, identity, y):
    expand[1](x, identity, y)


def main():
    x = torch.arange(288).reshape(1, 16, 2, 9).remainder(100).half()
    y = torch.empty((16, 96), dtype=torch.float32, device="npu")
    run(x.npu(), torch.eye(96, dtype=torch.float16, device="npu"), y)
    torch.npu.synchronize()
    # unfold 为通道优先；调整为卷积核高、宽、输入通道的顺序。
    expected = torch.nn.functional.unfold(x.float(), kernel_size=(3, 2), padding=(1, 0))
    expected = expected.reshape(16, 3, 2, 16).permute(3, 1, 2, 0).reshape(16, 96)
    torch.testing.assert_close(y.cpu(), expected, rtol=0, atol=0)
    print("conv2d_load_im2col example passed")


if __name__ == "__main__":
    main()
```

预期结果：

```text
conv2d_load_im2col example passed
```

展开结果与Host参考结果一致。
