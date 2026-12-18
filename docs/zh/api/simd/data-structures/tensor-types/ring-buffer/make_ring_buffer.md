# make_ring_buffer

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

将已有的片上Tensor按传入顺序组织成一个`RingBuffer`。每个Tensor对应一块缓冲区，无需重新分配存储空间。

## 函数原型

```python
make_ring_buffer(tensors: list[Tensor] | tuple[Tensor, ...]) -> RingBuffer
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `tensors` | 输入 | 必填，非空的`list[Tensor]`或`tuple[Tensor, ...]`。各Tensor须从[cbd.UB.view等接口](../space-view.md)返回的Tensor中划分，且存储层级、元素类型、形状、逻辑布局和物理布局均相同。形状和物理跨度须在编译期确定且为正整数。 |

## 返回值说明

返回`RingBuffer`对象，`depth`等于传入的Tensor数量。各缓冲区保留原Tensor的地址、元素类型和布局。

公开属性参见[RingBuffer属性](./RingBuffer.md#属性)。

## 约束说明

- 支持`MemLoc.UB`、`MemLoc.L1`、`MemLoc.L0A`、`MemLoc.L0B`、`MemLoc.L0C`、`MemLoc.BIAS`。
- 各Tensor必须尚未绑定为其他Buffer或RingBuffer。
- 每块缓冲区的起始地址须满足所在存储层级的对齐要求，存储范围不得超出该层级的容量。

## 调用示例

用已有的两块缓冲区构造`RingBuffer`，检查缓冲区数量和读回的值。

```python
import torch
import torch_npu
import cannbotdsl as cbd


@cbd.kernel
def example_kernel(y):
    root = cbd.UB.view(262144)
    a = root[0:128,].view(cbd.dtypes.int64).view(16)
    b = root[128:256,].view(cbd.dtypes.int64).view(16)
    ring = cbd.make_ring_buffer((a, b))
    w = ring.next_write()
    w[0] = 7
    r = ring.next_read()
    y[0] = ring.depth
    y[1] = r[0]


@cbd.host
def run(y):
    example_kernel[1](y)


def main():
    y = torch.empty(2, dtype=torch.int64, device="npu")
    run(y)
    torch.npu.synchronize()
    assert y[0].item() == 2
    print("depth:", y[0].item())
    assert y[1].item() == 7
    print("读取值:", y[1].item())


if __name__ == "__main__":
    main()
```

输入：

```text
UB 区域=[0, 128)、[128, 256) 字节，dtype=int64
向第一块缓冲区的首元素写入 7
```

预期结果：

```text
depth: 2
读取值: 7
```
