# 概述

本目录汇总CANNBot-DSL中已废弃的接口及调用方式。下表标明废弃项，并列出替代接口或迁移方式。具体废弃范围、适用产品及迁移约束请参见对应的接口文档。

## API列表

**表1** 废弃接口

| 接口名称 | 接口描述 |
| --- | --- |
| [matmul（普通模式）（废弃）](./matmul.md) | 普通模式仍兼容旧版整数写法。新代码请使用[matmul（普通模式）](../simd/compute/matrix/mmad/matmul.md#参数说明)中的枚举写法。 |
| [matmul（MX模式）（废弃）](./matmul-mx.md) | MX模式仍兼容旧版整数写法。新代码请使用[matmul（MX模式）](../simd/compute/matrix/mmad/matmul-mx.md#参数说明)中的枚举写法。 |
| [copy_options（废弃）](./copy-options.md) | 搬运配置仍兼容旧版整数写法。新代码请使用[copy_options](../simd/data-movement/basic/copy-options.md#参数说明)中的枚举写法。 |
