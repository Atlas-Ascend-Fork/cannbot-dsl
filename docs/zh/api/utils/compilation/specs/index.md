# 参数与数据描述

为 [aot.compile](../opkit/compile.md) 描述 Host 参数时，按参数类型选择 Tensor、Tensor 列表或结构体规格。使用 `Dim` 声明可变的长度或步长，并用结构体定义或函数参数注解补充类型信息。

| 名称 | 说明 |
| --- | --- |
| [TensorSpec](./tensor_spec.md) | 描述单个 Tensor 参数的形状、数据类型、步长和存储格式。 |
| [TensorListSpec](./tensor_list_spec.md) | 描述 Tensor 列表的长度和元素规格。 |
| [Dim](./dim.md) | 表达 Tensor 的动态维度、动态步长或 Tensor 列表的动态长度及其约束。 |
| [StructSpec](./struct_spec.md) | 使用 `StructSchema` 描述提前编译时的结构体参数。 |
| [StructSchema](./struct_schema.md) | 定义结构体的名称、字段和字段类型，可用于构造 `StructSpec` 或定义 [@datastruct](../../decorators/datastruct.md) 类型。 |
| [Constexpr](./constexpr.md) | 将参数注解为编译期常量。调用时传入该参数的实际值。 |
