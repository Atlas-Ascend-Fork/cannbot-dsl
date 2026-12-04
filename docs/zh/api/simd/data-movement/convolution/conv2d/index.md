# Conv2d

| 入口 | 内容 |
| --- | --- |
| [make_conv2d_spec](./make-conv2d-spec.md) | 根据形状和卷积参数创建分块与搬运规格 |
| [tile_count](./tile-count.md) | 根据每块大小，计算输出空间位置、输出通道和输入通道三个方向的块数，用于组织卷积循环 |
| [tile](./tile.md) | 根据块大小和块编号，确定本次处理的输出位置、输出通道和输入通道，并推导需要加载的输入特征图区域 |
| [Conv2dTile](./conv2d-tile.md) | 为当前卷积块取得特征图、权重和计算结果的Tensor视图 |
| [fmap_l1_shape](./fmap-l1-shape.md) | 根据输出空间位置块大小和输入通道块大小，计算一个特征图块所需的L1 Buffer容量，供分配存储使用 |
| [make_conv2d_fmap_l1](./make-conv2d-fmap-l1.md) | 为一个输入特征图块分配L1 Buffer |
| [conv2d_load_fmap](./conv2d-load-fmap.md) | 从GM搬入当前分块的特征图，在L1 Buffer中按NC1HWC0排布 |
| [conv2d_load_filter](./conv2d-load-filter.md) | 从GM搬入当前分组的卷积权重，在L1 Buffer中按ZN排布 |
| [conv2d_load_im2col](./conv2d-load-im2col.md) | 将L1 Buffer特征图的卷积窗口展开并搬入L0A Buffer |
| [conv2d_store_output](./conv2d-store-output.md) | 将`matmul`在L0C Buffer中生成的当前卷积结果块搬到GM，按NCHW顺序写入完整输出Tensor中的对应位置 |
