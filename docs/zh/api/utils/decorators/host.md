# @host

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

`@host`用于声明Host函数，组织核函数调用，并作为Python调用入口。Host函数的返回值应为`None`，计算结果通过传入的Tensor写回。

在`@host`中，如果标量计算的结果未被使用，且计算不修改其他数据，编译器会将该计算优化消除。

## 函数原型

```python
host(fn: Callable | None = None) -> Callable
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `fn` | 输入 | 用作Host入口的Python函数或方法。默认为`None`，可写为`@host`或`@host()`。 |

## 返回值说明

传入函数时返回可从Python调用或交给编译接口的Host入口；省略函数时返回装饰器。被装饰的Host函数返回`None`。

## 约束说明

Kernel的启动语句须写在Host函数体内。Host入口不能嵌套调用，可用[@jit](./jit.md)复用辅助逻辑。

## 调用示例

### 定义与调用Host函数

在函数定义前添加`@cbd.host`，然后使用运行时参数调用该函数。以下示例通过`run`启动核函数，并读取输出检查结果。

```python
import torch
import torch_npu
import cannbotdsl as cbd


@cbd.kernel
def write_index(out):
    index = cbd.get_block_idx()
    cbd.scalar.vec_store_bypass(out.ptr(index), index)


@cbd.host
def run(out):
    write_index[1](out)


def main():
    out = torch.full((1,), -1, dtype=torch.int64, device="npu")
    run(out)
    torch.npu.synchronize()
    assert out.cpu().tolist() == [0]
    print("host example passed")


if __name__ == "__main__":
    main()
```

预期结果：

```text
host example passed
```

核函数启动语句直接写在Host函数体中。

### 提前编译Host函数

使用`cannbotdsl.compile`和参数规格，可以提前编译Host函数，再使用实际Tensor调用编译结果。

```python
import torch
import torch_npu
import cannbotdsl as cbd


@cbd.kernel
def write_index(out):
    index = cbd.get_block_idx()
    cbd.scalar.vec_store_bypass(out.ptr(index), index)


@cbd.host
def run(out):
    write_index[1](out)


def main():
    out = torch.full((1,), -1, dtype=torch.int64, device="npu")
    spec = cbd.TensorSpec((1,), cbd.dtypes.int64)
    program = cbd.compile(run, spec)
    program(out)
    torch.npu.synchronize()
    program.close()
    assert out.cpu().tolist() == [0]
    print("host example passed")


if __name__ == "__main__":
    main()
```

预期结果：

```text
host example passed
```

Tensor参数规格的写法见[TensorSpec](../compilation/specs/tensor_spec.md)。
