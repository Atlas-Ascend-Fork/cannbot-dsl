# while

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

`while`在条件为真时重复执行循环体，适合迭代次数需要由循环中的计算结果决定的场景。
条件可以在编译期确定，也可以依赖Host或Kernel运行时数据。Host域的运行时循环在CPU执行，Kernel域的运行时循环在设备执行。

## 语法形式

```python
while condition:
    body
```

```python
while condition:
    body
else:
    else_body
```

## 条件说明

`condition`支持单个布尔值、整数、浮点数或比较结果，例如`x[0] > 0`、`i < n`。

需要在编译期展开循环时，使用`while cbd.const_expr(condition):`。[const_expr](./compile-time-control/const-expr.md)由CANNBot-DSL提供，调用前先通过`import cannbotdsl as cbd`导入。每次判断循环条件时，条件值都须能在编译期确定。

## `while ... else`

设备运行时`while`不支持`break`，因此这类`while ... else`等价于先执行循环，
再执行`else`语句块。编译期展开的`while`保留Python循环语义，可以使用`break`
并在发生`break`时跳过`else`。

## 约束说明

变量初始化、类型、作用域及提前退出的错误示例见[控制流约束](./control-flow.md#约束)。

- 不在编译期展开的循环体不能使用`break`、`continue`、`return`或`raise`提前结束或跳出循环。
- 动态`while`循环体内新创建的Tensor等资源不能直接在循环外使用；需要在循环外继续使用时，应在循环前创建或取得该资源。
- 只能在`@host`、`@jit`或`@kernel`修饰的上下文中使用。

## 调用示例

以下示例计算循环求和及`while ... else`的结果，并在Host侧校验。

```python
import torch
import torch_npu  # noqa: F401

import cannbotdsl as cbd


@cbd.kernel
def while_kernel(out: cbd.Tensor):
    # 累加0到3，并与包含else语句块的循环比较。
    total = 0
    i = 0
    while i < 4:
        total = total + i
        i = i + 1
    out[0] = total

    total_with_else = 0
    j = 0
    while j < 4:
        total_with_else = total_with_else + j
        j = j + 1
    else:
        total_with_else = total_with_else + 100
    out[1] = total_with_else


@cbd.host
def run(out):
    while_kernel[1](out)


def main():
    out = torch.zeros((2,), dtype=torch.int64, device="npu")
    run(out)
    torch.npu.synchronize()
    assert out.cpu().tolist() == [6, 106]
    print(out.cpu().tolist())


if __name__ == "__main__":
    main()
```

示例输入：

```text
循环范围：0、1、2、3
```

预期结果：

```text
[6, 106]
```

### Host运行时循环

Host运行时循环可以在每次迭代中打印并启动Kernel。下面将`count`编译为运行时`int64`参数；同一编译结果可以接收不同的循环次数。调用方须保证`0 <= count <= 4`，避免访问输出Tensor范围之外的元素。

```python
import torch
import torch_npu  # noqa: F401

import cannbotdsl as cbd


@cbd.kernel
def write_index(output: cbd.Tensor, index):
    output[index] = index


@cbd.host
def run(output, count):
    # 循环状态在Host运行时更新，每轮提交一次Kernel。
    index = cbd.dtypes.int64(0)
    while index < count:
        cbd.print("step=%lld ptr=%p", index, output.ptr(index))
        write_index[1](output, index)
        index = index + cbd.dtypes.int64(1)


def main():
    output = torch.full((4,), -1, dtype=torch.int64, device="npu")
    program = cbd.compile(
        run,
        cbd.TensorSpec((4,), cbd.dtypes.int64),
        cbd.dtypes.int64,
    )
    try:
        program(output, 3)
        torch.npu.synchronize()
        assert output.cpu().tolist() == [0, 1, 2, -1]
        print(output.cpu().tolist())
    finally:
        program.close()


if __name__ == "__main__":
    main()
```

预期结果：

```text
step=0 ptr=<output[0]地址>
step=1 ptr=<output[1]地址>
step=2 ptr=<output[2]地址>
[0, 1, 2, -1]
```

Host依次打印`step=0`、`step=1`、`step=2`及对应元素地址，每轮启动一次Kernel。`%p`只打印地址，不读取设备内存，也不等待Kernel完成；示例在循环提交结束后同步，再检查输出。传入`count=0`时，循环体不执行，输出保持初始值。

循环状态须在循环前初始化，并在迭代之间保持兼容类型；运行时循环仍遵守本页的提前退出和作用域约束。格式化输出规则见[print](../../diag/print.md)。
