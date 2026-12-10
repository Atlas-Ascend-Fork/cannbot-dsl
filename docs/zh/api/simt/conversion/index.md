# 类型转换

| 名称 | 说明 |
| --- | --- |
| [simt.cast](./cast.md) | 将标量`value`转换为`dtype`指定的数据类型 |
| [simt.vcast](./vcast.md) | 将双分量短向量`value`转换为`dtype`指定的数据类型 |
| [simt.bitcast](./bitcast.md) | 保留value的存储位模式，按dtype重新解释，不进行数值转换或舍入 |
| [simt.vbitcast](./vbitcast.md) | 保留value的存储位模式，按dtype重新解释，不进行数值转换或舍入 |
| [simt.make_short_vector](./make-short-vector.md) | 按输入顺序构造短向量，分量依次为x、y、z、w |
| [simt.vpack_high](./vpack-high.md) | 单输入时复制x的高分量到结果的两个分量 |
| [simt.vpack_low](./vpack-low.md) | 单输入时复制x的低分量到结果的两个分量 |
