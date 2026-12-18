# atomic_and

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

对Global Memory中`ptr`指向的单个元素执行原子按位与操作。读取该元素的旧值`old_value`，将$\mathrm{old\_value}\mathbin{\&}\mathrm{value}$写回该地址，并返回`old_value`。整个读取、计算和写回过程为原子操作。

## 函数原型

```python
atomic_and(ptr: Pointer, value: int | ScalarValue) -> ScalarValue
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `ptr` | 输入/输出 | Global Memory的地址，类型为`Pointer`，需按所指元素的字节数对齐。 |
| `value` | 输入 | 参与按位与运算的标量值，数值类型须与`ptr`所指元素类型一致。 |

**支持的元素数据类型：**

dtype支持的数据类型为`dtypes.int32`、`dtypes.uint32`、`dtypes.int64`、`dtypes.uint64`。

## 返回值说明

`ptr`地址中计算前的原始数据，类型为`ScalarValue`，数值类型与`ptr`所指元素类型一致。

## 约束说明

- `atomic_and`在标量流水（`PIPE.S`）上执行。若该操作与`PIPE.MTE2`或`PIPE.MTE3`上的搬运操作通过GM传递数据，需手动进行多流水同步。详见[如何选择核内同步方式](../../../execution/synchronization/intra-core/overview.md#如何选择核内同步方式)。
- Scalar原子操作会绕过DCache，需要调用[dcci_single](../../../execution/cache/dcci-single.md)接口确保GM与DCache的一致性。

## 调用示例

以下示例演示`atomic_and`的调用，并在Host侧校验结果。

```python
import torch
import torch_npu

import cannbotdsl as cbd

@cbd.kernel
def _atomic_and_kernel(acc):
    # acc[0] 初值为 -1（全 1），与 3 原子按位与后低 2 位保留
    cbd.scalar.atomic_and(acc.ptr(0), cbd.dtypes.int32(3))

@cbd.host
def run(acc):
    _atomic_and_kernel[4](acc)

def main():
    acc = torch.full((1,), -1, dtype=torch.int32, device="npu:0")
    run(acc)
    torch.npu.synchronize()

    assert acc.cpu().tolist() == [3], acc.cpu().tolist()
    print(f"atomic_and example passed, acc={acc.cpu().tolist()}")

if __name__ == "__main__":
    main()
```

预期结果：

```text
atomic_and example passed, acc=[3]
```
