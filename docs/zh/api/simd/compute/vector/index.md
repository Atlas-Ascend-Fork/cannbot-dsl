# Reg矢量计算

| 名称 | 说明 |
| --- | --- |
| [概述](./overview.md) | 矢量寄存器、掩码和Reg矢量计算接口的基本用法 |
| [关键特性说明](./key-features.md) | Reg矢量运算与数据搬运的关键能力 |
| [Reg数据搬入](./load/index.md) | 将数据从UB加载到矢量寄存器 |
| [Reg聚合搬入](./ub-gather/index.md) | 按索引从UB聚合加载数据 |
| [Reg数据搬出](./store/index.md) | 将矢量寄存器中的数据写回UB |
| [Reg离散搬出](./scatter/index.md) | 按索引将矢量寄存器中的数据离散写回UB |
| [基础算术](./arithmetic/index.md) | 加减乘除、最值和其他基础数值运算 |
| [逻辑计算](./logic/index.md) | 按位逻辑与移位运算 |
| [归约计算](./reduce/index.md) | 对一组元素计算和、最值或其他汇总结果 |
| [聚合操作](./gather/index.md) | 按索引从矢量寄存器选取元素 |
| [广播操作](./broadcast/index.md) | 将指定值复制到多个矢量元素位置 |
| [复合计算](./fused/index.md) | 融合乘加、乘减和组合运算 |
| [比较计算](./compare/index.md) | 逐元素比较并生成结果或掩码 |
| [排布变换](./permute-select/index.md) | 提供重排、交织、选择、排序和归并操作。 |
| [索引操作](./indexing/index.md) | 生成矢量元素索引 |
| [直方图](./histogram/index.md) | 统计元素分布 |
| [掩码操作](./mask/index.md) | 创建、更新和处理矢量掩码 |
| [类型转换](./conversion/index.md) | 转换数据类型和数值精度 |
| [同步控制](./synchronization/index.md) | 协调设备上的操作顺序和数据依赖 |
