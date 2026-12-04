# 数据搬运

本目录按搬运方向和接口能力组织。

| 入口 | 内容 |
| --- | --- |
| [数据搬运总体说明](./overview.md) | 数据搬运用于在GM、UB、L1 Buffer、L0A Buffer、L0B Buffer、L0C Buffer等存储空间之间传输数据 |
| [数据搬运通用约束](./constraints.md) | 数据搬运方向、地址对齐、存储边界和同步要求 |
| [基本数据搬运](./basic/index.md) | 数据复制接口及其控制选项 |
| [矢量数据搬运](./vector/index.md) | 涉及UB的数据搬入、搬出和复制 |
| [矩阵数据搬运](./matrix/index.md) | 矩阵输入搬入、矩阵结果搬出及随路处理 |
| [卷积数据搬运](./convolution/index.md) | 卷积输入、权重和结果搬运，以及Load3d配置 |
