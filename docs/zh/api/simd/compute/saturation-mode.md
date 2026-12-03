# 饱和模式

饱和模式用于控制计算或类型转换的结果超出目标类型表示范围时的处理行为。对于支持单指令配置的转换，`saturate=True`表示启用饱和，超出范围的结果通常被限制在目标类型的可表示范围内。`saturate=False`表示采用非饱和模式，具体结果取决于转换类型。

## 饱和模式与非饱和模式说明

下表列出类型转换中的常见行为。溢出和特殊值的处理取决于具体接口、类型组合及舍入方式。

| 转换场景 | 非饱和模式 | 饱和模式 |
| --- | --- | --- |
| 整数转整数 | 超出范围时，截断模式保留目标位宽内的低位。 | 超出范围时，取目标类型的上限或下限。 |
| 浮点转浮点 | 有限值溢出时，可得到同符号的无穷值或有限边界值。目标格式支持相应特殊值时，可保留 `Inf` 或 `NaN`。 | 超出范围的值可限制为同符号的最大有限值。支持饱和特殊值处理的转换可将 `Inf` 限制为同符号的最大有限值，将 `NaN` 转为 `0`。 |
| 浮点转整数 | 有限值溢出时可能发生截断。`Inf`、`NaN` 的结果取决于具体转换。 | 超出范围时，取目标类型的上限或下限。`Inf` 可映射到对应边界，`NaN` 可转换为 `0`。 |

## 配置方式

- **单次调用**。对于支持单指令配置的转换，通过 `saturate` 参数设置本次转换的饱和行为。
- **全局配置**。通过 [`set_saturation_strategy`](../execution/special-registers/set-saturation-strategy.md) 选择使用全局配置，再用 [`set_saturation_flag`](../execution/special-registers/set-saturation-flag.md) 设置对应模式的开关。受该策略控制的转换以全局开关为准。

各接口支持的类型组合和生效条件见 [`reg.vcast`](./vector/conversion/vcast.md)、[`simt.cast`](../../simt/conversion/cast.md)和[`simt.vcast`](../../simt/conversion/vcast.md)。
