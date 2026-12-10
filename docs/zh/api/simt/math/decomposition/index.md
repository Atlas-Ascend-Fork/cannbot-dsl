# 浮点数操作

| 名称 | 说明 |
| --- | --- |
| [simt.modf](./modf.md) | 将`x`向零分解为小数部分`f`和整数部分`i`，返回`(f, i)` |
| [simt.frexp](./frexp.md) | 将有限非零的`x`分解为尾数`m`和二进制指数`e`，返回`(m, e)` |
| [simt.ldexp](./ldexp.md) | 按指定的二进制指数缩放`x` |
| [simt.logb](./logb.md) | 返回非零输入`x`的二进制指数 |
| [simt.ilogb](./ilogb.md) | 返回非零输入`x`的二进制指数 |
| [simt.scalbn](./scalbn.md) | 按指定的二进制指数缩放输入 |
| [simt.scalbln](./scalbln.md) | 按指定的二进制指数缩放输入 |
| [simt.nan](./nan.md) | 构造一个`float32`类型的`NaN`值 |
| [simt.copysign](./copysign.md) | 返回大小取自`lhs`、符号位取自`rhs`的数值，包含`rhs`的负零符号 |
| [simt.nextafter](./nextafter.md) | 返回从lhs沿rhs方向的下一个float32可表示数 |
