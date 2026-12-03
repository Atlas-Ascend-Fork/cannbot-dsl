# 整数与位操作

| 入口 | 内容 |
| --- | --- |
| [simt.hadd](./hadd.md) | 计算整数半加，向下取整，并避免中间求和溢出 |
| [simt.hradd](./hradd.md) | 计算整数半加，向上取整，并避免中间求和溢出 |
| [simt.mulhi](./mulhi.md) | 返回lhs、rhs的全精度整数乘积的高半部分 |
| [simt.mul24](./mul24.md) | 仅取lhs、rhs的低24位参与乘法，返回乘积的低32位 |
| [simt.mul_cast](./mul-cast.md) | 先按lhs、rhs的整数运算类型求乘积，再转换为dtype指定的公开标量类型 |
| [simt.brev](./brev.md) | 将输入的全部位逐位反转 |
| [simt.clz](./clz.md) | 统计从最高位开始连续为0的位数 |
| [simt.ffs](./ffs.md) | 返回x从最低位起第一个置位的位置，位置从1计数 |
| [simt.popc](./popc.md) | 统计输入的全部位中值为1的位数 |
| [simt.byte_perm](./byte-perm.md) | 将x作为低4字节、y作为高4字节组成8字节序列，按selector的四个低半字节索引分别选出结果的四个字节 |
| [simt.sad](./sad.md) | 计算`x`与`y`之差的绝对值，再加上`z` |
