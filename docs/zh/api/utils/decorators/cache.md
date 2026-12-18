# @aot.compile_cache

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

`compile_cache`将一个调用编译接口的普通Python函数包装为可复用的缓存调用。在普通调用中，参数和相关编译选项相同且缓存对象尚未关闭时，返回同一个编译对象。缓存未命中时，执行被装饰的函数。

## 函数原型

```python
aot.compile_cache(fn: Callable) -> Callable
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `fn` | 输入 | 调用[aot.compile](../compilation/opkit/compile.md)并返回编译结果的普通Python函数。 |

## 返回值说明

返回可按参数复用程序的函数。对该函数调用`cache_clear()`会清空它的缓存，并关闭其中的程序对象。此前取得的这些对象不能继续调用。下一次调用该函数时会重新执行函数体，仍可命中框架的编译缓存。

## 约束说明

- `fn`必须使用普通`def`定义，不能使用`async def`、`*args`或`**kwargs`。
- 每次未命中缓存时，`fn`须调用一次[aot.compile](../compilation/opkit/compile.md)并返回该次编译得到的、尚未关闭的对象。`cannbotdsl.compile`是同一接口。
- 工厂参数可使用DSL或PyTorch数据类型、布尔值、64位有符号整数、有限浮点数或字符串。`TensorSpec`应在函数体内构造。

## 调用示例

两次用相同的长度取得编译对象，检查缓存命中，并在设备上执行一次写入。

```python
import torch
import torch_npu
import cannbotdsl as cbd


@cbd.kernel
def write_index(out):
    i = cbd.get_block_idx()
    cbd.scalar.vec_store_bypass(out.ptr(i), i)


@cbd.host
def run(out):
    write_index[1](out)


@cbd.aot.compile_cache
def program_for(length):
    return cbd.aot.compile(run, cbd.TensorSpec((length,), cbd.dtypes.int64))


def main():
    program = program_for(1)
    assert program_for(1) is program
    out = torch.full((1,), -1, dtype=torch.int64, device="npu")
    program(out)
    torch.npu.synchronize()
    assert out.cpu().tolist() == [0]
    print("output verified")

    # 全部调用结束后，如需清理此函数的缓存，可统一关闭缓存的程序。
    program_for.cache_clear()


if __name__ == "__main__":
    main()
```

预期结果：

```text
output verified
```
