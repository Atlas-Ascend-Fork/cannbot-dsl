# 逻辑计算

| 名称 | 说明 |
| --- | --- |
| [mask_and](./mask-and.md) | 根据`exec_mask`对源操作数`lhs`、`rhs`执行按位与（&）操作 |
| [mask_not](./mask-not.md) | 根据`exec_mask`对源操作数`src`执行按位取反操作 |
| [mask_or](./mask-or.md) | 根据`exec_mask`对源操作数`lhs`、`rhs`执行按位或（\|）操作 |
| [mask_xor](./mask-xor.md) | 根据`exec_mask`对两个源掩码寄存器`lhs`和`rhs`进行按位异或（^）操作 |
| [vbitwise_and](./vbitwise-and.md) | 根据`mask`对源操作数`lhs`、`rhs`执行按位与（&）操作 |
| [vbitwise_or](./vbitwise-or.md) | 根据`mask`对源操作数`lhs`、`rhs`执行按位或（\|）操作 |
| [vbitwise_xor](./vbitwise-xor.md) | 根据`mask`对源矢量数据寄存器`lhs`和`rhs`进行按位异或（^）操作 |
| [vmask](./vmask.md) | 将`src`中被`mask`筛选的有效元素复制到返回值对应位置 |
| [vnot](./vnot.md) | 根据`mask`对源操作数`src`执行按位取反操作 |
| [vshl](./vshl.md) | 根据掩码对源操作数矢量数据寄存器中的元素执行左移，左移位数由标量`shift_bits`指定，并将结果作为返回值返回 |
| [vshr](./vshr.md) | 根据掩码对源操作数矢量数据寄存器中的元素执行右移，右移位数由标量`shift_bits`指定，并将结果作为返回值返回 |
