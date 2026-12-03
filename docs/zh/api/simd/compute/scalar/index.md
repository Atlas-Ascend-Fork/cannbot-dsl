# 标量计算

| 入口 | 内容 |
| --- | --- |
| [clear_nthbit](./clear-nthbit.md) | 对`dtypes.uint64`类型的标量`bits`执行位清除操作 |
| [clz](./clz.md) | 统计从最高位开始连续为0的位数 |
| [ffs](./ffs.md) | 在`dtypes.uint64`类型的标量`value`的二进制表示中，从最低位向最高位查找第一个为1的位，返回其位索引 |
| [ffz](./ffz.md) | 在`dtypes.uint64`类型的标量`value`的二进制表示中，从最低位向最高位查找第一个为0的位，返回其位索引 |
| [popc](./scalar-popc.md) | 统计`dtypes.uint64`类型的标量`value`的二进制表示中为1的位数 |
| [set_nthbit](./set-nthbit.md) | 对`dtypes.uint64`类型的标量`bits`执行位置位操作 |
| [sflbits](./sflbits.md) | 统计从次高位开始与符号位连续相同的位数 |
| [zero_bits_cnt](./zero-bits-cnt.md) | 统计`dtypes.uint64`类型的标量`value`的二进制表示中为0的位数 |
| [cast](./cast.md) | 按指定舍入模式将float32标量转换为int32 |
| [load_bypass](./load-bypass.md) | 从`ptr`指向的GM元素读取整型标量值并返回，读取过程绕过DCache |
| [cube_store_bypass](./cube-store-bypass.md) | 将整型标量`value`写入`ptr`指向的GM元素，写入过程绕过DCache |
| [vec_store_bypass](./vec-store-bypass.md) | 将整型标量`value`写入`ptr`指向的GM元素，写入过程绕过DCache |
