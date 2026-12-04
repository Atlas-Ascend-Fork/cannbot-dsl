# 卷积搬运流程

计算一个卷积输出块时，特征图和权重沿两条路径送入矩阵计算单元。特征图从 GM 搬到 L1 Buffer，再按卷积窗口展开到 L0A Buffer，每一行对应一个输出空间位置。权重从 GM 经 L1 Buffer 搬到 L0B Buffer。两者沿卷积核位置和输入通道做乘加，结果在 L0C Buffer 累加。当前输出块所需的输入通道全部算完后，再从 L0C Buffer 写回 GM。

## Conv2d

1. **准备分块和缓冲区**。用 `make_conv2d_spec` 描述卷积。用 `spec.tile_count` 取得输出空间、输出通道和输入通道三个方向的块数，用 `spec.tile` 选定当前批次、分组和块坐标。用 `make_conv2d_fmap_l1` 为特征图分配 L1 Buffer 空间，并准备权重 L1 Buffer、L0A Buffer、L0B Buffer 和 L0C Buffer。
2. **搬入特征图和权重**。调用 `conv2d_load_fmap` 把当前块需要的 NCHW 特征图区域从 GM 搬到 L1 Buffer，按 NC1HWC0 存放；调用 `conv2d_load_im2col` 根据当前块的卷积窗口展开到 L0A Buffer。权重侧先用 `conv2d_load_filter` 将 OIHW 权重块从 GM 重排到 L1 Buffer，再用 `mem_copy` 从当前块的 L1 Buffer 权重视图搬到 L0B Buffer。
3. **计算和写回**。调用 `matmul` 将 L0A Buffer 特征图块与 L0B Buffer 权重块相乘。固定输出块，首次处理输入通道块时初始化 L0C Buffer，后续输入通道块使用 `init=False` 累加。最后调用 `conv2d_store_output`，把 L0C Buffer 结果写回 GM 中对应的 NCHW 输出区域。

| 接口 | 在流程中的作用 |
| --- | --- |
| [make_conv2d_spec](./conv2d/make-conv2d-spec.md) | 根据输入、权重及卷积参数创建分块所需的卷积描述。 |
| [spec.tile_count](./conv2d/tile-count.md)、[spec.tile](./conv2d/tile.md) | 前者计算三个方向的块数，后者根据块坐标取得当前卷积块。 |
| [spec.fmap_l1_shape](./conv2d/fmap-l1-shape.md)、[make_conv2d_fmap_l1](./conv2d/make-conv2d-fmap-l1.md) | 前者查询特征图块所需的 L1 Buffer 容量，后者按该容量分配缓冲区。 |
| [Conv2dTile](./conv2d/conv2d-tile.md) | 通过 `l0a_view`、`l1b_view`、`l0b_view` 和 `l0c_view` 取得当前块的输入、权重和累加视图。 |
| [conv2d_load_fmap](./conv2d/conv2d-load-fmap.md)、[conv2d_load_im2col](./conv2d/conv2d-load-im2col.md) | 前者搬入特征图（GM → L1 Buffer），后者根据切块信息展开窗口（L1 Buffer → L0A Buffer）。 |
| [conv2d_load_filter](./conv2d/conv2d-load-filter.md)、[mem_copy](../basic/mem-copy.md) | 前者搬入并重排权重（GM → L1 Buffer），后者完成权重的下一段搬运（L1 Buffer → L0B Buffer）。 |
| [matmul](../../compute/matrix/mmad/matmul.md) | 对当前特征图和权重块执行矩阵乘加，结果保存在 L0C Buffer。 |
| [conv2d_store_output](./conv2d/conv2d-store-output.md) | 根据输出块坐标，把累加完成的结果从 L0C Buffer 写回 GM。 |

## Load3d

需要自行指定展开矩阵的哪几行、哪几列参与计算时，可直接调用 `load3d`。它在特征图已就绪于 L1 Buffer 时开始工作。以下以特征图写入 L0A Buffer、权重写入 L0B Buffer 为例。

1. **准备输入**。根据源、目标视图用 `mem_copy` 搬入数据，确保 L1 Buffer 中的特征图已按 NC1HWC0 排列，权重也已按后续矩阵乘所需布局经 L1 Buffer 搬到 L0B Buffer。
2. **选择并展开窗口**。用 `Load3DFeatureMap` 描述 L1 Buffer 特征图及四周填充范围，给出卷积核、步长和膨胀率，再用 `Load3DWindow` 选择展开矩阵的 M、K 起点和范围。调用 `load3d` 将选中区域写入 L0A Buffer。需要重复搬运、调整目标位置或改变填充值时，再指定相应配置。
3. **计算和写回**。用 `matmul` 计算 L0A Buffer 和 L0B Buffer 中的块。若沿 K 分多次计算，首次初始化 L0C Buffer，后续累加。完成后，用 `mem_copy` 按指定的 GM 目标视图写回；若采用上一节的卷积分块和 NCHW 输出约定，也可用 `conv2d_store_output` 写回。

| 接口 | 在流程中的作用 |
| --- | --- |
| [mem_copy](../basic/mem-copy.md) | 准备 L1 Buffer 输入，搬运权重到 L0B Buffer，也可用于将 L0C Buffer 结果写回 GM。 |
| [Load3DFeatureMap](./load3d/load3d-feature-map.md) | 描述源特征图的高、宽、通道数，以及上、下、左、右各边的填充范围。 |
| [Load3DWindow](./load3d/load3d-window.md) | 在转置前的展开矩阵中选择要搬运的区域。M 对应输出空间位置，K 对应卷积核位置和输入通道。 |
| [Load3DRepeat](./load3d/load3d-repeat.md) | 配置重复搬运次数，以及源窗口的推进方向和步长。 |
| [Load3DDestination](./load3d/load3d-destination.md) | 指定目标分形块的间距及写入起点。 |
| [Load3DPadding](./load3d/load3d-padding.md) | 指定超出特征图边界时使用的填充值，可按数值或单元素的位模式给出。 |
| [load3d](./load3d/load3d.md) | 根据上述描述从 L1 Buffer 提取并展开窗口。本流程写入 L0A Buffer，接口也支持写入 L0B Buffer。 |
| [matmul](../../compute/matrix/mmad/matmul.md)、[conv2d_store_output](./conv2d/conv2d-store-output.md) | 前者执行矩阵乘加；采用卷积分块时，后者按块坐标写回结果。 |
