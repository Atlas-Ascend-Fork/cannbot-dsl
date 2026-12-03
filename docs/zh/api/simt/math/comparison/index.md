# 比较与判断

比较接口的返回形式分为以下三类。选择接口时，先确认需要保留每个分量的结果，还是只需要整体判断。

| 返回形式 | 接口示例 | 两个分量的比较结果分别为真、假时 |
| --- | --- | --- |
| 逐分量数值 | `veq` | 返回短向量`(1.0, 0.0)`。 |
| 整体布尔值 | `vbeq` | 返回`False`，因为并非所有分量都满足条件。 |
| 整数位图 | `veq_mask` | 返回`65535`，表示`.x`分量比较成立、`.y`分量比较不成立；完整取值见 [veq_mask返回值说明](./veq-mask.md#返回值说明)。 |


| 入口 | 内容 |
| --- | --- |
| [simt.eq](./eq.md) | 判断标量$\mathrm{lhs}=\mathrm{rhs}$是否成立，结果为一个布尔值 |
| [simt.veq](./veq.md) | 对双分量短向量x、y的对应分量判断$x_i=y_i$ |
| [simt.veq_mask](./veq-mask.md) | 对双分量短向量x、y的对应分量判断$x_i=y_i$ |
| [simt.vequ](./vequ.md) | 对双分量短向量x、y的对应分量判断$x_i=y_i$ |
| [simt.vequ_mask](./vequ-mask.md) | 对双分量短向量x、y的对应分量判断$x_i=y_i$ |
| [simt.vbeq](./vbeq.md) | 对双分量短向量x、y的对应分量判断$x_i=y_i$ |
| [simt.ne](./ne.md) | 判断标量$\mathrm{lhs}\ne \mathrm{rhs}$是否成立，结果为一个布尔值 |
| [simt.vne](./vne.md) | 对双分量短向量x、y的对应分量判断$x_i\ne y_i$ |
| [simt.vne_mask](./vne-mask.md) | 对双分量短向量x、y的对应分量判断$x_i\ne y_i$ |
| [simt.vneu](./vneu.md) | 对双分量短向量x、y的对应分量判断$x_i\ne y_i$ |
| [simt.vneu_mask](./vneu-mask.md) | 对双分量短向量x、y的对应分量判断$x_i\ne y_i$ |
| [simt.vbne](./vbne.md) | 对双分量短向量x、y的对应分量判断$x_i\ne y_i$ |
| [simt.le](./le.md) | 判断标量$\mathrm{lhs}\le \mathrm{rhs}$是否成立，结果为一个布尔值 |
| [simt.vle](./vle.md) | 对双分量短向量x、y的对应分量判断$x_i\le y_i$ |
| [simt.vle_mask](./vle-mask.md) | 对双分量短向量x、y的对应分量判断$x_i\le y_i$ |
| [simt.vleu](./vleu.md) | 对双分量短向量x、y的对应分量判断$x_i\le y_i$ |
| [simt.vleu_mask](./vleu-mask.md) | 对双分量短向量x、y的对应分量判断$x_i\le y_i$ |
| [simt.vble](./vble.md) | 对双分量短向量x、y的对应分量判断$x_i\le y_i$ |
| [simt.ge](./ge.md) | 判断标量$\mathrm{lhs}\ge \mathrm{rhs}$是否成立，结果为一个布尔值 |
| [simt.vge](./vge.md) | 对双分量短向量x、y的对应分量判断$x_i\ge y_i$ |
| [simt.vge_mask](./vge-mask.md) | 对双分量短向量x、y的对应分量判断$x_i\ge y_i$ |
| [simt.vgeu](./vgeu.md) | 对双分量短向量x、y的对应分量判断$x_i\ge y_i$ |
| [simt.vgeu_mask](./vgeu-mask.md) | 对双分量短向量x、y的对应分量判断$x_i\ge y_i$ |
| [simt.vbge](./vbge.md) | 对双分量短向量x、y的对应分量判断$x_i\ge y_i$ |
| [simt.lt](./lt.md) | 判断标量$\mathrm{lhs}<\mathrm{rhs}$是否成立，结果为一个布尔值 |
| [simt.vlt](./vlt.md) | 对双分量短向量x、y的对应分量判断$x_i<y_i$ |
| [simt.vlt_mask](./vlt-mask.md) | 对双分量短向量x、y的对应分量判断$x_i<y_i$ |
| [simt.vltu](./vltu.md) | 对双分量短向量x、y的对应分量判断$x_i<y_i$ |
| [simt.vltu_mask](./vltu-mask.md) | 对双分量短向量x、y的对应分量判断$x_i<y_i$ |
| [simt.vblt](./vblt.md) | 对双分量短向量x、y的对应分量判断$x_i<y_i$ |
| [simt.gt](./gt.md) | 判断标量$\mathrm{lhs}>\mathrm{rhs}$是否成立，结果为一个布尔值 |
| [simt.vgt](./vgt.md) | 对双分量短向量x、y的对应分量判断$x_i>y_i$ |
| [simt.vgt_mask](./vgt-mask.md) | 对双分量短向量x、y的对应分量判断$x_i>y_i$ |
| [simt.vgtu](./vgtu.md) | 对双分量短向量x、y的对应分量判断$x_i>y_i$ |
| [simt.vgtu_mask](./vgtu-mask.md) | 对双分量短向量x、y的对应分量判断$x_i>y_i$ |
| [simt.vbgt](./vbgt.md) | 对双分量短向量x、y的对应分量判断$x_i>y_i$ |
| [simt.isfinite](./isfinite.md) | 判断标量x是否为有限数（既不是NaN，也不是正负无穷） |
| [simt.isnan](./isnan.md) | 判断标量x是否为NaN |
| [simt.visnan](./visnan.md) | 逐分量判断双分量短向量x是否为NaN |
| [simt.isinf](./isinf.md) | 判断标量x是否为正无穷或负无穷 |
