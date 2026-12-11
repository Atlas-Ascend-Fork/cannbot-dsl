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
| `fn` | 输入 | 调用 [aot.compile](../compilation/opkit/compile.md) 并返回编译结果的普通Python函数。 |

## 返回值说明

返回带编译缓存功能的调用对象。

## 约束说明

- `fn`必须使用普通`def`定义，不能使用`async def`、`*args`或 `**kwargs`。
- 每次未命中缓存时，`fn`须调用一次 [aot.compile](../compilation/opkit/compile.md) 并返回该次编译得到的、尚未关闭的对象。`cannbotdsl.compile`是同一接口。
- 工厂参数可使用DSL或PyTorch数据类型、布尔值、64位有符号整数、有限浮点数或字符串。`TensorSpec`应在函数体内构造。

## 调用示例

两次用相同的长度取得编译对象，检查缓存命中，并在设备上执行一次写入。

```python
import torch
import torch_npu
import cannbotdsl as cbd
from cannbotdsl import aot


@cbd.kernel
def write_index(out):
    i = cbd.get_block_idx()
    cbd.scalar.vec_store_bypass(out.ptr(i), i)


@cbd.host
def run(out):
    write_index[1](out)


@aot.compile_cache
def program_for(length):
    return aot.compile(run, cbd.TensorSpec((length,), cbd.dtypes.int64))


def main():
    program = program_for(1)
    assert program_for(1) is program
    try:
        out = torch.full((1,), -1, dtype=torch.int64, device="npu")
        program(out)
        torch.npu.synchronize()
        assert out.cpu().tolist() == [0]
        print("output verified")
    finally:
        program.close()


if __name__ == "__main__":
    main()
```

预期结果：

```text
output verified
```
