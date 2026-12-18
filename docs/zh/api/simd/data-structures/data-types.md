# dtypes

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 定义

`dtypes`用于指定Tensor、寄存器或标量的元素类型。读取Tensor的[dtype属性](./tensor-types/tensor/overview.md#属性)可获取其元素类型。各接口支持的类型见对应的参数说明。

| 数据类型 | 说明 |
| --- | --- |
| `dtypes.float16` | 16位浮点类型。 |
| `dtypes.float32` | 32位浮点类型。 |
| `dtypes.float64` | 64位浮点类型。 |
| `dtypes.bfloat16` | 16位浮点类型。 |
| `dtypes.float8_e4m3fn` | 8位浮点类型。 |
| `dtypes.float8_e5m2` | 8位浮点类型。 |
| `dtypes.float8_e8m0` | 8位浮点类型。 |
| `dtypes.hifloat8` | 8位浮点类型。 |
| `dtypes.int8` | 8位有符号整数类型。 |
| `dtypes.int16` | 16位有符号整数类型。 |
| `dtypes.int32` | 32位有符号整数类型。 |
| `dtypes.int64` | 64位有符号整数类型。 |
| `dtypes.uint8` | 8位无符号整数类型。 |
| `dtypes.uint16` | 16位无符号整数类型。 |
| `dtypes.uint32` | 32位无符号整数类型。 |
| `dtypes.uint64` | 64位无符号整数类型。 |
| `dtypes.bool` | 布尔类型，表示真或假。 |
| `dtypes.fp4x2_e2m1` | 两个e2m1格式的4位浮点元素打包在一个字节中。 |
| `dtypes.fp4x2_e1m2` | 两个e1m2格式的4位浮点元素打包在一个字节中。 |
| `dtypes.int4x2` | 两个4位有符号整数打包在一个字节中。 |

SIMT短向量类型见[短向量数据类型](../../simt/data-types.md)。

## 计算数据占用的字节数

使用`dtype.bytes_for(n)`计算`n`个元素占用的字节数，`n`为非负整数。例如，同样是64个元素，`float16`占用128字节，`fp4x2_e2m1`占用32字节。

```python
import cannbotdsl as cbd

assert cbd.dtypes.float16.bytes_for(64) == 128
assert cbd.dtypes.fp4x2_e2m1.bytes_for(64) == 32
```

计算结果只计完整字节，不含对齐或分形补齐的空间。为4位数据分配存储空间时，先将元素个数补齐到偶数。
