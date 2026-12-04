# 卷积数据搬运

| 入口 | 内容 |
| --- | --- |
| [卷积搬运流程](./flow.md) | 计算一个卷积输出块时，特征图和权重沿两条路径送入矩阵计算单元 |
| [load3d](./load3d.md) | 将L1 Buffer特征图的卷积窗口展开并搬入L0A Buffer或L0B Buffer |
| [Load3DFeatureMap](./load3d-feature-map.md) | 配置load3d处理的单个样本特征图的高度、宽度、通道数及四周填充量 |
| [Load3DWindow](./load3d-window.md) | 选择 load3d 目标`Tensor`的写入位置和大小，起点和大小均针对转置之前的矩阵 |
| [Load3DRepeat](./load3d-repeat.md) | 控制 load3d 的重复展开和源窗口推进 |
| [Load3DDestination](./load3d-destination.md) | 显式描述 load3d 结果在目标中的存放间距和起点 |
| [Load3DPadding](./load3d-padding.md) | 为 load3d 指定特征图边界外的单元素补值 |
