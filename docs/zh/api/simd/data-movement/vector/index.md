# 矢量数据搬运

| 入口 | 内容 |
| --- | --- |
| [GM→UB](./gm-to-ub.md) | 将GM源Tensor中的数据搬入UB，供矢量计算使用 |
| [UB→GM](./ub-to-gm.md) | 将UB中的有效数据写回GM |
| [UB→UB](./ub-to-ub.md) | 在UB内将源Tensor的有效数据复制到目标Tensor |
| [UB→L1 Buffer](./ub-to-l1.md) | 将UB中的数据按已有物理排布搬入L1 Buffer，供矩阵侧使用 |
| [L1 Buffer→UB](./l1-to-ub.md) | 从L1 Buffer源视图的起点连续读取一段数据，写入指定AIV的UB |
