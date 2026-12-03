# 归约计算

| 入口 | 内容 |
| --- | --- |
| [vpair_reduce_sum](./vpair-reduce-sum.md) | 根据`mask`将源操作数`src`中每两个相邻元素相加，得到计算结果 |
| [vreduce_max_datablock](./vreduce-max-datablock.md) | 根据`mask`对每个`DataBlock`（32B）内的元素求最大值，得到各`DataBlock`的归约结果 |
| [vreduce_max](./vreduce-max.md) | 根据`mask`对源操作数`src`进行归约最大值操作，得到归约结果 |
| [vreduce_min_datablock](./vreduce-min-datablock.md) | 根据`mask`对每个`DataBlock`（32B）内的元素求最小值，得到各`DataBlock`的归约结果 |
| [vreduce_min](./vreduce-min.md) | 根据`mask`对源操作数`src`进行归约最小值操作，得到归约结果 |
| [vreduce_sum_datablock](./vreduce-sum-datablock.md) | 根据`mask`将每个`DataBlock`（32B）中参与计算的元素相加，得到各`DataBlock`的归约结果 |
| [vreduce_sum](./vreduce-sum.md) | 根据`mask`对源操作数`src`进行归约求和操作，用于将`src`中的所有参与计算的元素求和，得到归约结果 |
