# vec_busy_wait

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

反复检查指定条件，直到满足退出条件后继续执行。例如，另一个核将GM中的就绪标志置为1后，等待该标志的AIV可以继续执行。

## 函数原型

```python
cbd.vec_busy_wait(
    point: ScalarValue | Callable[[], ScalarValue],
    expected: int | ScalarValue | None = None,
    *,
    cmp: CmpOp = cbd.CmpOp.NE,
    pause_nops: int = 50,
) -> None
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `point` | 输入 | 要轮询的GM元素或无参数的检查函数。GM元素须直接写为`signal[0]`等下标表达式，类型为`int32`或`uint32`。检查函数须返回DSL布尔值。 |
| `expected` | 输入 | 轮询GM元素时必填，取值须在该元素类型的表示范围内。传入检查函数时省略。 |
| `cmp` | 输入 | 轮询GM元素时继续等待的条件。默认为`cbd.CmpOp.NE`。可选`EQ`、`NE`、`GE`、`GT`、`LE`、`LT`，分别表示等于、不等于、大于等于、大于、小于等于、小于。 |
| `pause_nops` | 输入 | 轮询GM元素时，相邻两次检查之间执行的空操作指令数。取编译期非负整数，默认为50。 |

| 用法 | 调用方式 | 何时结束等待 |
| --- | --- | --- |
| 轮询GM元素 | `cbd.vec_busy_wait(signal[0], 1)` | `signal[0]`等于1时。 |
| 调用检查函数 | `cbd.vec_busy_wait(check_fn)` | `check_fn()`返回真时。 |

## 返回值说明

无返回值。

## 约束说明

- 在VF区域外调用。在Mix核函数中，轮询GM元素的操作仅在AIV上执行。
- 传入检查函数时，`cmp`和`pause_nops`不生效。开发者须保证检查函数内的访存和同步顺序。

> [!CAUTION]注意
> 该接口没有超时机制。若等待其他核更新标志，须保证写入方能执行到更新标志的位置，否则等待将一直持续。

## 调用示例

本例预先将标志设为1，AIV第一次检查即可结束等待。若使用其他核写入的标志，写入方应在数据就绪后再更新标志。

```python
import torch
import torch_npu
import cannbotdsl as cbd


@cbd.kernel
def wait_kernel(signal: cbd.Tensor, out: cbd.Tensor):
    # 默认在 signal[0] 不等于 1 时继续等待。
    cbd.vec_busy_wait(signal[0], 1)
    cbd.scalar.vec_store_bypass(out.ptr(0), cbd.dtypes.int32(1))


@cbd.host
def run(signal, out):
    wait_kernel[1](signal, out)


signal = torch.ones(1, dtype=torch.int32, device="npu")
out = torch.zeros_like(signal)
run(signal, out)
assert out.item() == 1
```
