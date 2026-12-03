# RoundingMode

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

<a id="舍入模式说明"></a>

## 定义

`RoundingMode`是精度转换使用的舍入模式枚举，用于指定如何选取目标格式的可表示值。

| 枚举成员 | 舍入规则 |
| --- | --- |
| `RoundingMode.RN` | 舍入到最近的可表示值。位于中点时，选取最低有效位为0的值。 |
| `RoundingMode.RNA` | 舍入到最近的可表示值。位于中点时，选取远离零的一侧。 |
| `RoundingMode.RD` | 向负无穷方向舍入。 |
| `RoundingMode.RU` | 向正无穷方向舍入。 |
| `RoundingMode.RZ` | 向零方向舍入。 |
| `RoundingMode.RO` | 奇数舍入。结果无法精确表示时，将保留结果的最低有效位置为1。 |
| `RoundingMode.NA` | 未显式指定舍入模式，由支持该成员的接口按类型组合选择。 |
| `RoundingMode.RH` | 混合舍入，用于支持该模式的`hifloat8`转换。 |

各接口支持的模式和默认值见[`scalar.cast`](../compute/scalar/cast.md)、[`reg.vcast`](../compute/vector/conversion/vcast.md)、[`simt.cast`](../../simt/conversion/cast.md)和[`simt.vcast`](../../simt/conversion/vcast.md)。
