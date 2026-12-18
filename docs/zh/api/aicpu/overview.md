# 概述

AI CPU位于Device侧，可读写全局内存（GM），执行标量运算和条件判断。例如，AI CPU可根据GM中的实际序列长度划分任务，再由AI Core执行矢量或矩阵计算。详见[AI CPU编程基础](../../guide/programming/model/aicpu.md)。

## 声明参数类

[@aicpu_kernel](../utils/decorators/aicpu-kernel.md)修饰的核函数接收一个参数，使用普通Python类作为类型注解。参数类用字段注解声明GM输入、GM输出和按值传入的标量。

下面定义一个复制整数的核函数，在Host上用[run_host](./run-host.md)校验结果。

```python
import numpy as np
import cannbotdsl as cbd
import cannbotdsl.aicpu


class CopyArgs:
    source: cbd.aicpu.gm_in(cbd.aicpu.I64)
    output: cbd.aicpu.gm_out(cbd.aicpu.I64)
    count: cbd.aicpu.I64


@cbd.aicpu.aicpu_kernel
def copy_values(args: CopyArgs):
    for i in range(args.count):
        args.output[i] = args.source[i]
    return 0


def main():
    host_source = np.array([2, 5, 9], dtype=np.int64)
    golden = np.zeros_like(host_source)
    assert copy_values.run_host(
        source=host_source,
        output=golden,
        count=host_source.size,
    ) == 0
    np.testing.assert_array_equal(golden, host_source)
    print("AI CPU example passed")


if __name__ == "__main__":
    main()
```

**预期结果**

```text
AI CPU example passed
```

Host验证及`interface`模式的设备启动均按字段名传参。字段声明顺序决定设备参数布局，调整顺序后须重新编译。在设备上运行的示例见[编译与调用](../../guide/programming/model/aicpu-runtime.md)。

## 核函数中的常用操作

在`@cbd.aicpu.aicpu_kernel`修饰的核函数中，可以直接使用下表中的内建函数，无需单独导入或添加`cbd.`前缀。

| 用途 | 内建函数 | 说明 |
| --- | --- | --- |
| 创建数组 | [array](./array.md) | 创建指定容量的数组，初始有效长度为0。 |
| 创建全零数组 | [zeros](./zeros.md) | 创建指定长度的数组，所有元素初始化为0。 |
| 向上取整 | [ceil_div](./ceil-div.md) | 将整数除法的商向上取整。 |
| 向下取整 | [floor_div_safe](./floor-div-safe.md) | 将整数除法的商向下取整，除数为0时返回指定的默认值。 |
| 调试打印 | [dbp](./dbp.md) | 打印标签和整数值。 |

创建数组`values`后，调用`values.append(x)`在末尾追加一个元素，调用`values.reset(0, n)`将前`n`个元素置零并将有效长度设为`n`。参数要求见[append](./append.md)和[reset](./reset.md)。

## GM输入与输出

```text
gm_in(elem: DType | CScalarType) -> GmFieldType
gm_out(elem: DType | CScalarType) -> GmFieldType
```

两者均返回用于字段注解的`GmFieldType`，`elem`为下表所列的元素类型。`gm_in`声明只读字段，`gm_out`声明可读写字段。读取`gm_out`字段中的原值前，须先初始化对应元素。

GM字段按元素索引，字段声明不包含形状或长度。调用方须预先分配与声明类型匹配的缓冲区，并确保索引落在缓冲区范围内。核函数需要长度或步长时，通过标量字段传入。设备启动后，缓冲区须保持有效，直到对应stream上的任务完成。

## 标量类型

以下四种整数类型可用于声明标量字段，也可作为GM字段的元素类型。调用时，标量字段按值传入取值范围内的Python整数。

| AI CPU标量常量 | 对应的`dtypes`类型 | 取值范围 |
| --- | --- | --- |
| `I32` | `dtypes.int32` | $-2^{31}$至$2^{31}-1$ |
| `I64` | `dtypes.int64` | $-2^{63}$至$2^{63}-1$ |
| `U32` | `dtypes.uint32` | $0$至$2^{32}-1$ |
| `U64` | `dtypes.uint64` | $0$至$2^{64}-1$ |
