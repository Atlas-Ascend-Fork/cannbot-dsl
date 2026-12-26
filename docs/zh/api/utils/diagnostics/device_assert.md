# device_assert

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

在核函数执行时检查标量条件，可用于判断输入值是否越界。条件成立时继续执行，条件不成立时触发设备断言并输出`[ASSERT]`日志。检查编译期常量请使用[static_assert](./static_assert.md)。

## 函数原型

```python
device_assert(condition: bool | int | float | ScalarValue, msg: str | None = None, *args) -> None
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `condition` | 输入 | 必选，传入标量条件，如`x[0] >= 0`。`False`或数值0触发断言。不能直接传入Tensor、向量或掩码。 |
| `msg` | 输入 | 可选，断言失败时显示的字符串。省略或传入`None`时使用默认消息，此时不能传入格式化参数。需要换行时在字符串中写入`\n`。 |
| `*args` | 输入 | 可选，最多14个格式化参数，支持传入运行时变量。参数的数量、顺序和类型须与`msg`中的格式符匹配。 |

### 格式符

| 格式符 | 适用参数 |
| --- | --- |
| `%d`、`%i`、`%u`、`%x`、`%X` | 8、16、32或64位整数。`%d`和`%i`输出有符号十进制数，`%u`输出无符号十进制数，`%x`和`%X`输出十六进制数。64位DSL整数保留原位宽。 |
| `%f`、`%F` | FP16、BF16或FP32浮点数。 |
| `%s` | 字符串常量或以空字符结尾的8位字符指针。SIMD VF中使用UB指针，其他场景使用GM指针。 |
| `%p` | 带类型的指针。 |
| `%%` | 输出一个百分号，无需传入参数。 |

仅整数格式符支持`l`和`ll`长度修饰符。`index`类型使用`%ld`或`%lld`。格式符不支持标志、宽度和精度设置。

## 返回值说明

无返回值。

## 约束说明

- 仅支持在AI Core核函数（`@cbd.kernel`）或该核函数调用的`@cbd.jit`函数中使用。
- 自定义消息时，`msg`须为字符串常量，且不能包含空字符（`\0`）。
- 部分场景下，单条断言日志超过2048字节时可能无法打印，建议控制在2048字节以内。
- Python源码映射默认开启（`CANNBOTDSL_LINE_INFO=1`）。仅当生成的AscendC代码通过`#line`将断言映射到具体的Python语句时，日志才会显示Python文件名和行号。

## 调用示例

将以下代码保存为`sample_format.py`。核函数检查输入Tensor的首元素`n`是否大于`limit`。检查通过后，将`n`写入输出Tensor的首元素。

```python
import cannbotdsl as cbd


@cbd.jit
def validate(n, limit):
    cbd.device_assert(n > limit, "n=%d limit=%d\n", n, limit)


@cbd.kernel
def check_format(x: cbd.Tensor, y: cbd.Tensor, limit: cbd.ScalarValue):
    n = x[0]
    # 检查首元素，断言失败时打印实际值和下限。
    validate(n, limit)
    y[0] = n


@cbd.host
def forward(x: cbd.Tensor, y: cbd.Tensor, limit: cbd.ScalarValue):
    check_format[1](x, y, limit)


def main():
    import torch
    import torch_npu

    n = 8
    limit = 7
    spec = cbd.TensorSpec((64,), cbd.dtypes.int32)
    with cbd.compile(forward, spec, spec, cbd.dtypes.int32) as program:
        x = torch.tensor([n] + [1] * 63, dtype=torch.int32).npu()
        y = torch.zeros_like(x)
        program(x, y, limit)
        torch.npu.synchronize()
        torch.testing.assert_close(y.cpu()[0], x.cpu()[0])
    print("device_assert passed")


if __name__ == "__main__":
    main()
```

### 预期结果

`n`为8、`limit`为7时，断言通过。终端显示以下校验结果。

```text
device_assert passed
```

将`n`改为3后重新运行，断言失败。由于设备异步执行，程序可能在`torch.npu.synchronize()`处报错。此时请勿使用本次调用的输出。以下日志省略了核函数签名。

```text
[AIV Block 0/1] [ASSERT] sample_format.py:6: ...: Assertion '(cmp4)' failed. n=3 limit=7
```

`sample_format.py:6`指向以下Python语句。日志末尾的`n=3 limit=7`说明首元素为3，未满足`n > limit`。

```text
6 |     cbd.device_assert(n > limit, "n=%d limit=%d\n", n, limit)
```

多个核触发同一条断言时，可能看到多条日志。可查看日志开头的核类型和Block编号，例如`AIV Block 0/1`。
