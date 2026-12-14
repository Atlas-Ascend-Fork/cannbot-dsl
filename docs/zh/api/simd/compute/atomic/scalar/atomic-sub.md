# atomic_sub

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

对Global Memory中`ptr`指向的单个元素执行原子减操作：读取该地址中的旧值`old_value`，计算`old_value`与输入标量值`value`的差，将结果`new_value`写回该地址，并返回`old_value`。整个读取、计算和写回过程为原子操作。

计算公式如下：

$$
new\_value = old\_value - value
$$

## 函数原型

```python
atomic_sub(ptr: Pointer, value: ScalarValue | int | float) -> ScalarValue
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `ptr` | 输入/输出 | Global Memory的地址，类型为`Pointer`，需按所指元素的字节数对齐。 |
| `value` | 输入 | 减数，从目标元素的旧值中减去，数值类型须与`ptr`所指元素类型一致。 |

**支持的元素数据类型：**

`dtypes.int32`、`dtypes.uint32`、`dtypes.float32`、`dtypes.int64`、`dtypes.uint64`。

## 返回值说明

`ptr`地址中计算前的原始数据，类型为`ScalarValue`，数值类型与`ptr`所指元素类型一致。

## 约束说明

- 本接口运行在标量流水（[`PIPE.S`](../../../data-structures/pipeline.md)）上，同一标量流水内的数据依赖由指令执行顺序保证。若本接口与`PIPE.MTE2`或`PIPE.MTE3`上的数据搬运指令访问同一GM地址，且执行顺序影响结果，编译器无法自动完成多流水同步，调用方需配合使用 [vec_sync_notify](../../../execution/synchronization/vec-sync-notify.md) 与 [vec_sync_wait](../../../execution/synchronization/vec-sync-wait.md) 建立依赖。
- 本接口访问GM时绕过DCache，不维护缓存一致性。若其他核或其他通路通过缓存访问同一GM地址，调用方需使用[`dcci_single`](../../../execution/cache/dcci-single.md)清理或失效对应Cache Line，并保证相关访存操作的执行顺序和数据可见性。

## 调用示例

以下示例演示`atomic_sub`的调用，并在Host侧校验结果。

```python
import torch
import torch_npu

import cannbotdsl as cbd

@cbd.kernel
def _atomic_sub_kernel(acc):
    # 4 个 block 各自把 acc[0] 原子减 1：10 - 4 = 6
    cbd.scalar.atomic_sub(acc.ptr(0), cbd.dtypes.int32(1))

@cbd.host
def run(acc):
    _atomic_sub_kernel[4](acc)

def main():
    acc = torch.full((1,), 10, dtype=torch.int32, device="npu:0")
    run(acc)
    torch.npu.synchronize()

    assert acc.cpu().tolist() == [6], acc.cpu().tolist()
    print(f"atomic_sub example passed, acc={acc.cpu().tolist()}")

if __name__ == "__main__":
    main()
```

预期结果：

```text
atomic_sub example passed, acc=[6]
```
