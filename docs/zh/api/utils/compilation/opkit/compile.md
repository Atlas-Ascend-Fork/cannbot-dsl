# aot.compile

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

`cannbotdsl.compile`和`cannbotdsl.aot.compile`指向同一个函数，两种写法等价。该函数将 `@host`函数或绑定的 `@host`方法提前编译为可复用的调用对象。编译时传入参数规格，调用编译结果时再传入实际数据。

各类输入的声明方法见[参数与数据描述](../specs/index.md)。需要复用同一规格的程序时，可使用 [@aot.compile_cache](../../decorators/cache.md)。

## 函数原型

```python
aot.compile(func: Callable, /, *args, **kwargs) -> ProviderCallable
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `func` | 输入 | [@host](../../decorators/host.md) 函数或绑定的 `@host`方法。 |
| `args` | 输入 | 用于描述编译时参数规格的位置参数，例如 [TensorSpec](../specs/tensor_spec.md)。使用 [Dim](../specs/dim.md) 表示动态维度时，须将其放在相应的参数规格中。 |
| `kwargs` | 输入 | 用于描述编译时参数规格的关键字参数。 |

## 返回值说明

返回可复用的已编译调用对象。

## 约束说明

- `compile`应在普通Python调用层使用，不能在 `@host`函数体内调用。
- `func`必须是 `@host`函数或绑定的 `@host`方法。

## 调用示例

提前编译写入Block编号的Host入口，传入真实Tensor执行并检查结果。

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


def main():
    program = cbd.compile(run, cbd.TensorSpec((1,), cbd.dtypes.int64))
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
