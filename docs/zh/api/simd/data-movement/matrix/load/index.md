# 矩阵数据搬入

| 入口 | 内容 |
| --- | --- |
| [GM→L1 Buffer](./gm-to-l1.md) | 将GM中的矩阵或矩阵视图搬入L1 Buffer |
| [L1 Buffer→L0A Buffer/L0B Buffer](./l1-to-l0a-l0b.md) | 将L1 Buffer矩阵加载到L0A Buffer或L0B Buffer，作为矩阵乘的左、右操作数 |
| [L1 Buffer→BIAS](./l1-to-bias.md) | 将L1 Buffer中的一维偏置向量加载到BIAS，供矩阵乘通过`bias`读取 |
