# onchip_rewind

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

调用`cbd.onchip_rewind()`后，在同一核函数中声明的`Buffer`和`RingBuffer`可以复用前一阶段不再使用的片上存储空间和缓冲区编号。

该接口不会等待设备上的搬运或计算完成。复用前，开发者须确保前一阶段对这段空间的访问已全部完成。

## 函数原型

```python
cbd.onchip_rewind(reset_sync_id: bool = True) -> None
```

## 参数说明

| **参数** | **输入/输出** | **说明** |
| --- | --- | --- |
| `reset_sync_id` | 输入 | 是否允许框架复用前一阶段的同步计数器编号。可选，须为编译期确定的Python `bool`。默认为`True`。 |

假设阶段A和阶段B各需要6个同步计数器。阶段A使用了编号0～5，且相关同步操作都已完成。

- `True`允许框架在阶段B复用编号0～5。
- `False`表示继续分配新编号，本例中阶段B使用编号6～11。

两种取值都允许复用片上存储空间和缓冲区编号。

## 返回值说明

无返回值。

## 约束说明

- 通过[cbd.UB.view](../data-structures/tensor-types/space-view.md)等接口手动划分片上存储空间的核函数不能调用`cbd.onchip_rewind`。
- 后续阶段仍在使用的资源保留原有编号。
- 已有的`Buffer`、`RingBuffer`及其Tensor视图仍指向原地址，`RingBuffer`的读写位置保持不变。新缓冲区覆盖原地址后，通过原视图读到的是新数据。

## 调用示例

先把`first[0]`的值写入`y[0]`。之后不再使用`first`，调用`cbd.onchip_rewind()`后声明的`second`可以复用`first`的UB空间。

```python
import torch
import torch_npu
import cannbotdsl as cbd


@cbd.kernel
def example_kernel(y):
    first = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.int64, cbd.make_layout((4,)))
    first[0] = 11
    y[0] = first[0]
    cbd.onchip_rewind()
    second = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.int64, cbd.make_layout((4,)))
    second[0] = 22
    y[1] = second[0]


@cbd.host
def run(y):
    example_kernel[1](y)


def main():
    y = torch.empty(2, dtype=torch.int64, device="npu")
    run(y)
    torch.npu.synchronize()
    assert y.cpu().tolist() == [11, 22]
    print(y.cpu().tolist())


if __name__ == "__main__":
    main()
```

预期输出为`[11, 22]`。
