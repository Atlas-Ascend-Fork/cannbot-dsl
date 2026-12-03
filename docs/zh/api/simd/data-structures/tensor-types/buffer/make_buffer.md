# make_buffer

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

将从片上存储空间派生的静态Tensor绑定为可使用的片上存储资源，保留输入Tensor的元素类型、布局和地址。

## 函数原型

```python
make_buffer(tensor: Tensor) -> Tensor
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `tensor` | 输入 | 待绑定的片上Tensor。必填，须来自对应层级的[片上存储空间](../tensor/view.md#约束说明)或其视图。`tensor.shape`的各维长度和`tensor.physical_layout.stride`的各项均须为静态正整数。类型见[Tensor](../tensor/overview.md)。 |

## 返回值说明

返回与传入Tensor共享存储、元素类型及布局的Tensor。

## 约束说明

- 支持`MemLoc.UB`、`MemLoc.L1`、`MemLoc.L0A`、`MemLoc.L0B`、`MemLoc.L0C`、`MemLoc.BIAS`、`MemLoc.SSBUF`、`MemLoc.FBUF`、`MemLoc.FBUF_ACT`。
- 视图的物理访问范围必须位于对应存储空间内，并满足目标层级的地址对齐要求。

## 调用示例

从已有Tensor创建缓冲视图并读取形状。

```python
import torch
import torch_npu
import cannbotdsl as cbd


@cbd.kernel
def example_kernel(y):
    root = cbd.UB.view(262144)
    region = root[0:128,]
    t = cbd.make_buffer(region).view(cbd.dtypes.float32).view(4, 8)
    y[0] = t.shape[0]
    y[1] = t.shape[1]


@cbd.host
def run(y):
    example_kernel[1](y)


def main():
    y = torch.empty(2, dtype=torch.int64, device="npu")
    run(y)
    torch.npu.synchronize()
    assert y.cpu().tolist() == [4, 8]
    print("shape:", y.cpu().tolist())


if __name__ == "__main__":
    main()
```

输入：

```text
UB 手工区域=[0, 128) 字节，目标 dtype=float32, shape=(4, 8)
```

预期结果：

```text
shape: [4, 8]
```
