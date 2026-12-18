# next_write

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

返回当前待写入的缓冲区对应的Tensor，随后将写入位置移到下一块缓冲区。访问最后一块后，写入位置回到第一块。读取位置保持不变。

## 函数原型

```python
next_write(self) -> Tensor
```

## 参数说明

无

## 返回值说明

返回选中缓冲区对应的Tensor，其元素类型和布局由`RingBuffer`的声明确定。

## 约束说明

无

## 调用示例

依次向各缓冲区写入数据，再读回数据检查写入顺序。

```python
import torch
import torch_npu
import cannbotdsl as cbd


@cbd.kernel
def example_kernel(y):
    ring = cbd.RingBuffer(cbd.MemLoc.UB, cbd.dtypes.int64, cbd.make_layout((4,)), depth=2)
    w0 = ring.next_write()
    w0[0] = 11
    w1 = ring.next_write()
    w1[0] = 22
    r0 = ring.next_write()
    r1 = ring.next_write()
    r2 = ring.next_write()
    y[0] = r0[0]
    y[1] = r1[0]
    y[2] = r2[0]


@cbd.host
def run(y):
    example_kernel[1](y)


def main():
    y = torch.empty(3, dtype=torch.int64, device="npu")
    run(y)
    torch.npu.synchronize()
    assert y.cpu().tolist() == [11, 22, 11]
    print(y.cpu().tolist())


if __name__ == "__main__":
    main()
```

输入：

```text
depth=2，每块缓冲区的 shape=(4,)，dtype=int64
向两块缓冲区的首元素分别写入 11、22，再连续调用三次 next_write()
```

预期结果：

```text
[11, 22, 11]
```
