# 类型转换

| 名称 | 说明 |
| --- | --- |
| [vcast](./vcast.md) | 将源操作数矢量数据寄存器中的元素转换为`dtype`指定的数据类型，并支持多种舍入模式与饱和模式 |
| [vceil](./vceil.md) | 将`src`中的浮点数元素按照CEIL（向正无穷方向舍入）舍入模式舍入到整数值，结果仍保持原浮点数据类型 |
| [vfloor](./vfloor.md) | 将`src`中的浮点数元素按照FLOOR（向负无穷方向舍入）舍入模式舍入到整数值，结果仍保持原浮点数据类型 |
| [vreinterpret_lanes](./vreinterpret-lanes.md) | 将寄存器的256字节载荷按不同lane宽度重新解释（如b32 → 256个b8 lane），纯编译期重标注，不改变任何比特 |
| [vreinterpret](./vreinterpret.md) | 将寄存器按等宽dtype重新解释比特模式，不改变任何比特 |
| [vrint](./vrint.md) | 将`src`中的浮点数元素按照RINT（四舍六入五成双）舍入模式舍入到整数值，结果仍保持原浮点数据类型 |
| [vround](./vround.md) | 将`src`中的浮点数元素按照ROUND（四舍五入）舍入模式舍入到整数值，结果仍保持原浮点数据类型 |
| [vtrunc](./vtrunc.md) | 将`src`中的浮点数元素按照TRUNC（向零方向截断）截断到整数值，结果仍保持原浮点数据类型 |
