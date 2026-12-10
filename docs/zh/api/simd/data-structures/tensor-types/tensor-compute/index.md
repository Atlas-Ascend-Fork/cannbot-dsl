# 张量计算

| 名称 | 说明 |
| --- | --- |
| [ceil_div](./ceil_div.md) | 将输入形状转换为以切块为单位的形状，各维度的值表示该维需要的块数，不足一个完整块的部分按一个块计数 |
| [idx2crd](./idx2crd.md) | 根据参数`shape`，将从0开始的线性索引`idx`按行主序换算为多维坐标 |
| [tile_slice](./tile-slice.md) | 在按块搬运或计算时，按tile坐标取得输入Tensor的子块视图 |
| [tile_slice_multi](./tile-slice-multi.md) | 按固定块形状、重复次数和块起点间距描述多个完整切块 |
| [cv_valid_extent](./cv-valid-extent.md) | 查询Tensor按指定轴进行两路分区时，某一路分区的有效长度 |
| [vnchwconv](./vnchwconv.md) | 在UB中按位模式重排数据块，可用于矩阵转置和卷积权重预处理 |
