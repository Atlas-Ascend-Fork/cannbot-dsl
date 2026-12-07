# @jit

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

`@jit`用于声明可复用的DSL辅助函数。辅助函数可由Host函数、核函数或其他`@jit`函数调用，并沿用调用者的执行环境；函数体中可使用的接口取决于调用位置。

## 函数原型

```python
jit(fn: Callable | None = None) -> Callable
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `fn` | 输入 | 待内联的辅助函数或方法。默认为`None`，支持`@jit`和`@jit()`。 |

## 返回值说明

传入函数时返回可在DSL中调用的内联辅助函数；省略函数时返回装饰器。内联调用的结果由辅助函数的返回语句决定。

## 约束说明

辅助函数继承调用方的Host或设备执行域。只能从DSL入口或其他内联函数中调用；Kernel必须由Host入口直接启动。

设备端辅助函数及其嵌套调用继承所属Kernel的流水消融配置。`@jit`不接受`debug_options`，旧的局部`@cbd.debug(...)`配置已移除；需要消融时，在[@kernel](./kernel.md#配置流水消融)上设置。将旧helper配置迁到Kernel后，作用范围会扩大到整个Kernel。

## 调用示例

### 定义与调用辅助函数

在函数定义前添加`@cbd.jit`，即可在DSL函数中调用。以下示例使用辅助函数计算索引偏移，并在核函数中写回结果。

```python
import torch
import torch_npu
import cannbotdsl as cbd


@cbd.jit
def shifted_index(index, offset):
    return index + offset


@cbd.kernel
def write_index(out):
    index = cbd.get_block_idx()
    value = shifted_index(index, 7)
    cbd.scalar.vec_store_bypass(out.ptr(index), value)


@cbd.host
def run(out):
    write_index[1](out)


def main():
    out = torch.full((1,), -1, dtype=torch.int64, device="npu")
    run(out)
    torch.npu.synchronize()
    assert out.cpu().tolist() == [7]
    print("jit example passed")


if __name__ == "__main__":
    main()
```

预期结果：

```text
jit example passed
```

辅助函数可以返回计算结果。

### 在辅助函数中复用其他辅助函数

一个`@jit`函数可以调用另一个`@jit`函数。以下示例由`current_value`调用`shifted_index`，核函数调用`current_value`获取待写入的值。

```python
import torch
import torch_npu
import cannbotdsl as cbd


@cbd.jit
def shifted_index(index, offset):
    return index + offset


@cbd.jit
def current_value(index):
    return shifted_index(index, 7)


@cbd.kernel
def write_index(out):
    index = cbd.get_block_idx()
    value = current_value(index)
    cbd.scalar.vec_store_bypass(out.ptr(index), value)


@cbd.host
def run(out):
    write_index[1](out)


def main():
    out = torch.full((1,), -1, dtype=torch.int64, device="npu")
    run(out)
    torch.npu.synchronize()
    assert out.cpu().tolist() == [7]
    print("jit example passed")


if __name__ == "__main__":
    main()
```

预期结果：

```text
jit example passed
```

### 调用位置

`@jit`函数须由DSL函数调用，不支持直接从普通Python代码调用。
