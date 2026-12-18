# Buffer

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

分配片上存储并返回Tensor。逻辑布局描述数据的形状和访问跨度，物理布局确定实际预留的空间。

## 函数原型

```python
Buffer(mem_loc: MemLoc, dtype: DType, layout: Layout, *, physical_layout: Layout | None = None, data_format: str | None = None) -> Tensor
```

## 参数说明

使用[make_layout](../tensor/make_layout.md)创建`Layout`对象，用于指定`layout`或`physical_layout`。

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `mem_loc` | 输入 | 存储层级。必填，可选值：`MemLoc.UB`、`MemLoc.L1`、`MemLoc.L0A`、`MemLoc.L0B`、`MemLoc.L0C`、`MemLoc.BIAS`、`MemLoc.SSBUF`、`MemLoc.FBUF`、`MemLoc.FBUF_ACT`。各层级的含义见[存储位置](../tensor/overview.md#存储位置)，完整容量见[片上存储空间容量](../../../data-movement/constraints.md#搬运量与存储边界)。 |
| `dtype` | 输入 | 元素类型，必填。可指定的类型见[数据类型](../../data-types.md)；元素类型须为具有完整字节存储宽度的标量类型，或为支持的低位打包类型。 |
| `layout` | 输入 | 必填，指定逻辑形状和坐标跨度。 |
| `physical_layout` | 输入 | 可选，物理存储的形状和跨度。默认值为`None`，根据逻辑布局、元素类型和格式推导；也可显式传入`Layout`，指定预留空间或物理跨度。 |
| `data_format` | 输入 | 可选，存储格式。可选值为`None`、`"nd"`、`"nz"`。默认值为`None`：L1 Buffer、L0A Buffer、L0B Buffer、L0C Buffer使用NZ，其余支持的层级使用ND。 |

## 返回值说明

返回新分配存储上的Tensor。`dtype`、`memloc`取自参数；逻辑形状由`layout`指定，物理形状和跨度由`physical_layout`或默认推导结果确定。

## 约束说明

- 分配的存储容量须在编译时确定。例如，逻辑形状为`(n,)`且`n`在执行时确定时，可用`physical_layout=make_layout((128,))`预留128个元素的空间；调用方须保证`n`不超过128。
- BIAS、SSBUF、FBUF只使用ND；BIAS使用一维、32位元素。

## 调用示例

创建片上缓冲区并读取其视图的形状和跨度。

```python
import torch
import torch_npu
import cannbotdsl as cbd


@cbd.kernel
def example_kernel(y):
    t = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.float32, cbd.make_layout((32,)))
    u = cbd.from_tensor(t, layout=cbd.make_layout((2, 8)), offset=32)
    y[0] = u.shape[0]
    y[1] = u.shape[1]
    y[2] = u.stride[0]
    y[3] = u.stride[1]


@cbd.host
def run(y):
    example_kernel[1](y)


def main():
    y = torch.empty(4, dtype=torch.int64, device="npu")
    run(y)
    torch.npu.synchronize()
    assert y[:2].cpu().tolist() == [2, 8]
    print("视图 shape:", y[:2].cpu().tolist())
    assert y[2:].cpu().tolist() == [8, 1]
    print("视图 stride:", y[2:].cpu().tolist())


if __name__ == "__main__":
    main()
```

输入：

```text
Buffer: mem_loc=UB, dtype=float32, layout=make_layout((32,))
新视图 layout=make_layout((2, 8)), offset=32
```

预期结果：

```text
视图 shape: [2, 8]
视图 stride: [8, 1]
```
