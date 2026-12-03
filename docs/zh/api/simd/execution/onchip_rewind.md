# onchip_rewind

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

在当前Kernel中按编译期声明顺序划分片上资源的分配阶段。后续自动分配的Buffer和RingBuffer可从片上存储的分配起点重新分配，并复用可用的Buffer ID。

## 函数原型

```python
onchip_rewind(reset_sync_id: bool = True) -> None
```

## 参数说明

| **参数** | **输入/输出** | **说明** |
| --- | --- | --- |
| `reset_sync_id` | 输入 | 可选，编译期确定的Python `bool`，默认值为`True`。`True`允许在该边界重新分配可复用的同步计数器ID，`False`延续当前的计数器ID分配。两种取值都重置片上地址和Buffer ID的分配起点。 |

## 返回值说明

无返回值。

## 约束说明

- 同一Kernel中存在手动指定片上地址的Tensor时，不能调用`onchip_rewind()`。例如，`UB.view(...)`直接从预定义的UB空间创建视图，属于手动地址用法。
- 设备执行顺序由调用方保证。复用同一片地址前，须完成旧资源上的搬运和计算，并结束对旧数据的访问。跨分配边界仍在使用的资源保留原有ID。
- 已有Buffer、RingBuffer及其Tensor视图继续指向原地址，RingBuffer的读写游标保持原值。新缓冲区写入重叠区域后，旧视图访问该区域会读到新数据。

## 调用示例

在同一个Kernel中，以`onchip_rewind()`为分配边界，先后创建两个UB Buffer，并将各自读回的值写入输出Tensor。

```python
import torch
import torch_npu
import cannbotdsl as cbd


@cbd.kernel
def example_kernel(y):
    first = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.int64, cbd.make_layout((4,)))
    first[0] = 11
    y[0] = first[0]
    cbd.onchip_rewind(reset_sync_id=False)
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
