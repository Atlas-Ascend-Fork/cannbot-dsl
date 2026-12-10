# 掩码操作

| 名称 | 说明 |
| --- | --- |
| [create_mask](./create-mask.md) | 根据传入的`pattern`生成对应的掩码寄存器，支持8、16、32、64位元素位宽 |
| [full_mask](./full-mask.md) | 生成在`elem_bits`所指定元素位宽下所有逻辑元素均有效的掩码寄存器（all），支持8、16、32、64位元素 |
| [mask_counter](./mask-counter.md) | 根据元素个数`logical`创建计数器，用于记录剩余待处理的元素个数 |
| [update_mask](./update-mask.md) | 根据元素个数`remaining`生成mask，并自动将`remaining`减去当前向量处理单元的元素个数 |
