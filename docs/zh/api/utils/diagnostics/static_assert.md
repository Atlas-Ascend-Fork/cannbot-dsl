# static_assert

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

在编译核函数时检查输入Tensor的固定形状或其他编译期常量是否满足要求。条件不成立时，编译停止并报告失败消息和可用的源码位置。检查运行时输入值请使用[device_assert](./device_assert.md)。

## 函数原型

```python
static_assert(condition: bool | int | float, msg: str | None = None) -> None
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `condition` | 输入 | 必选，布尔值、整数或浮点数。`False`或数值0表示条件不成立。 |
| `msg` | 输入 | 可选，断言失败时显示的字符串。默认为`None`，使用默认消息。 |

## 返回值说明

无返回值。

## 约束说明

- 仅支持在AI Core核函数（`@cbd.kernel`）或该核函数调用的`@cbd.jit`函数中使用。
- `condition`的值必须在编译时确定。例如，输入Tensor的列数固定时，可用`x.shape[1] == 64`检查列数是否为64。
- 自定义消息时，`msg`须为字符串常量，且不能包含空字符（`\0`）。
- 编译时被优化掉的分支和空循环中的断言不会触发检查。

## 调用示例

以下示例在编译时检查输入Tensor是否为4行64列，检查通过后由4个block分别复制每行的首元素。

```python
import torch
import torch_npu
import cannbotdsl as cbd


@cbd.kernel
def copy_first(x: cbd.Tensor, y: cbd.Tensor):
    # 每个block处理一行，编译时检查行数和列数。
    cbd.static_assert(x.shape[0] == 4, "expected 4 rows")
    cbd.static_assert(x.shape[1] == 64, "expected 64 columns")
    row = cbd.get_block_idx()
    y[row, 0] = x[row, 0]


@cbd.host
def run(x: cbd.Tensor, y: cbd.Tensor):
    copy_first[4](x, y)


def main():
    shape = (4, 64)
    spec = cbd.TensorSpec(shape, cbd.dtypes.float32)
    with cbd.compile(run, spec, spec) as program:
        x = torch.arange(256, dtype=torch.float32).reshape(shape).npu()
        y = torch.zeros_like(x)
        program(x, y)
        torch.npu.synchronize()
        # 只校验核函数写入的首列。
        torch.testing.assert_close(y.cpu()[:, 0], x.cpu()[:, 0])
    print("static_assert passed")


if __name__ == "__main__":
    main()
```

### 预期结果

输入形状为`(4, 64)`时，编译通过。运行并校验输出首列后，终端显示以下内容。

```text
static_assert passed
```

将`shape`改为`(3, 32)`后，行数和列数均不满足要求。编译时会在同一个`CANNBotRuntimeError`中列出这两条诊断。下面节选了错误码和消息。

```text
EZ0037: static assertion failed: expected 4 rows
EZ0037: static assertion failed: expected 64 columns
```

可通过异常对象的`diagnostics`属性逐条读取诊断信息。若报`EZ6103`，请检查条件中是否使用了动态维度、运行时标量或从Tensor中读取的元素。
