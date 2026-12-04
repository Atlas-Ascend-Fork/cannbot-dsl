# RingBuffer

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

在Kernel中分配`depth`个片上存储槽位。各槽位使用相同的元素类型和布局，单个槽位的分配容量由物理布局确定。需要绑定已有的槽位视图时，使用[make_ring_buffer](./make_ring_buffer.md)。

读写游标相互独立，每次执行声明时均从第一个槽位开始。[next_read](./next_read.md)和[next_write](./next_write.md)分别返回当前读槽位和写槽位的Tensor，再推进对应游标。游标经过`depth`个槽位后回到第一个槽位。

## 函数原型

```python
RingBuffer(
    mem_loc: MemLoc,
    dtype: DType,
    layout: Layout,
    *,
    depth: int,
    physical_layout: Layout | None = None,
    data_format: str | None = None,
) -> RingBuffer
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `mem_loc` | 输入 | 槽位所在的存储层级。必填，可选值：`MemLoc.UB`、`MemLoc.L1`、`MemLoc.L0A`、`MemLoc.L0B`、`MemLoc.L0C`、`MemLoc.BIAS`。具体说明见[存储位置](../tensor/overview.md#存储位置)。 |
| `dtype` | 输入 | 元素类型，必填。可指定的类型见[数据类型](../../data-types.md)；元素类型须为具有完整字节存储宽度的标量类型，或为支持的低位打包类型。 |
| `layout` | 输入 | 逻辑形状和坐标跨度。必填，传入 [make_layout()](../tensor/make_layout.md) 返回的`Layout`。 |
| `depth` | 输入 | 槽位数量。必填，为Python正整数。 |
| `physical_layout` | 输入 | 可选，物理存储的形状和跨度。默认值为`None`，根据逻辑布局、元素类型和格式推导；也可传入`make_layout()` 返回的`Layout`，指定预留空间或物理跨度。 |
| `data_format` | 输入 | 可选，存储格式。可选值为`None`、`"nd"`、`"nz"`。默认值为`None`：L1 Buffer、L0A Buffer、L0B Buffer、L0C Buffer使用NZ，UB、BIAS使用ND。 |

## 返回值说明

返回RingBuffer对象。所有槽位采用指定的元素类型和布局，`depth`等于参数值，读写游标均从第一个槽位开始。

### 属性

| 属性 | 类型 | 简要说明 |
| --- | --- | --- |
| `dtype` | `DType` | 单槽位默认视图的存储元素类型。 |
| `memloc` | `MemLoc` | 各槽位所在的片上存储层级。 |
| `shape` | `Shape` | 单槽位默认视图的逻辑形状。 |
| `stride` | `Stride` | 单槽位默认视图的逻辑元素跨度，单位为元素。 |
| `layout` | `Layout` | 单槽位默认视图的逻辑布局。 |
| `physical_layout` | `Layout` | 单槽位默认视图的物理布局。 |
| `data_format` | `str` | 默认视图的数据格式。 |
| `depth` | `int` | 循环槽位数量，不表示已写入或可读取的数据数量。 |

“默认视图”指创建RingBuffer时由`dtype`、`layout`、`physical_layout`和`data_format`确定的Tensor视图。

## 约束说明

- 普通构造分别分配各个槽位。使用时不能假定所有槽位的地址连续。
- 每个槽位的存储容量须在编译时确定。例如，逻辑形状为`(n,)`且`n`在执行时确定时，可用`physical_layout=make_layout((128,))`为每个槽位预留128个元素的空间；调用方须保证`n`不超过128。
- BIAS使用一维、32位元素及ND格式。
- 同一层级不能同时使用普通分配和片上存储空间。

## 调用示例

连续写入两个环形缓冲槽位，读回数据并检查回绕顺序。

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
    r0 = ring.next_read()
    r1 = ring.next_read()
    r2 = ring.next_read()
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
depth=2, 单槽 shape=(4,), dtype=int64
第 0、1 槽首元素分别写入 11、22，连续选槽三次
```

预期结果：

```text
[11, 22, 11]
```
