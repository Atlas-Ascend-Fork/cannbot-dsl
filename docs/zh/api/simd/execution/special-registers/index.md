# 特殊寄存器访问

本节介绍CTRL控制寄存器的读写、饱和开关和策略的配置，以及squeeze状态的读取。

## 接口

| 接口 | 说明 |
| --- | --- |
| [get_ctrl](./get-ctrl.md) | 读取CTRL控制寄存器。 |
| [set_ctrl](./set-ctrl.md) | 设置CTRL控制寄存器。 |
| [get_saturation_flag](./get-saturation-flag.md) | 按模式读取饱和开关。 |
| [set_saturation_flag](./set-saturation-flag.md) | 按模式设置饱和开关。 |
| [get_saturation_strategy](./get-saturation-strategy.md) | 读取饱和控制策略。 |
| [set_saturation_strategy](./set-saturation-strategy.md) | 选择单指令或全局饱和策略。 |
| [get_squeeze_status](./get-squeeze-status.md) | 获取squeeze有效数据长度。 |
