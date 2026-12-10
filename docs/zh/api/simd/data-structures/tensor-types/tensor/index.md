# Tensor

| 名称 | 说明 |
| --- | --- |
| [概述](./overview.md) | Tensor属性、存储位置及使用约束 |
| [make_layout](./make_layout.md) | 根据`shape`指定的形状和`stride`指定的跨度创建Layout对象 |
| [make_tensor](./make_tensor.md) | 将指针和布局绑定为Tensor |
| [from_tensor](./from_tensor.md) | 返回与源Tensor共享存储的新视图，可指定目标元素类型、逻辑布局、物理布局和字节偏移 |
| [view](./view.md) | 返回与当前Tensor共享存储的新视图，支持两种用法 |
| [reshape](./reshape.md) | 在保持当前Tensor的逻辑元素顺序和元素总数不变的前提下，返回采用参数`shape`指定形状的新视图 |
| [cat](./cat.md) | 沿指定轴构造张量拼接表达式 |
| [flatten](./flatten.md) | 将当前Tensor中从`start_dim`到`end_dim`的逻辑轴合并为一个轴，新轴长度等于这些轴长度的乘积 |
| [unflatten](./unflatten.md) | 将当前Tensor的`dim`轴按`sizes`指定的长度拆分为多个轴，返回共享原存储的新视图 |
| [permute](./permute.md) | 按照参数`dims`指定的顺序重新排列Tensor的逻辑轴，返回新的Tensor视图 |
| [expand](./expand.md) | 根据指定的目标形状广播当前Tensor，返回新的Tensor视图 |
| [pad](./pad.md) | 为Tensor的末尾若干维指定前后填充量，返回包含填充规则的视图 |
| [ptr](./ptr.md) | 获取Tensor指定元素的指针，可传递给需要元素指针的标量访存或SIMT原子操作接口 |
| [partition](./partition.md) | 根据参数`dim`指定的轴，为当前Tensor设置两路搬运分区规则，返回带分区标记的Tensor视图 |
| [relu](./relu.md) | 为L0C Buffer中的Tensor指定ReLU操作，返回描述该操作的Tensor视图 |
| [convert](./convert.md) | 在L0C Buffer结果搬出时执行类型转换、缩放和可选激活，用法为`mem_copy(dst, src.convert(...))` |
| [storage_bits](./storage-bits.md) | 包装单元素存储编码，不执行数值转换 |
