# Gather算子快速入门（SIMT）

本文档介绍一维Gather算子的CANNBot-DSL SIMT开发流程，涵盖核函数编写、Host调用、编译运行和结果验证，适用于需要为线程分配输出元素并按索引读取输入数据的用户。

## 任务与目标

本节以一维Gather算子为例，介绍CANNBot-DSL SIMT算子的开发流程，涵盖核函数编写、Host调用、编译运行和结果验证。通过本示例，读者可以了解如何为线程分配输出元素，以及如何根据索引读取输入数据。

Gather按索引选取输入中的元素。例如，输入为`[0, 10, 20, 30, 40, 50, 60, 70]`、索引为`[6, 2, 0, 7, 2, 4]`时，输出为`[60, 20, 0, 70, 20, 40]`。同一个输入位置可以被多次选取。

> [!NOTE]说明
> 开始前，请先完成[环境准备](./environment.md)。

## 算子设计规格

| 参数 | 形状 | 数据类型 | 格式 |
| --- | --- | --- | --- |
| x（输入） | (8,) | float32 | 连续ND |
| indices（索引） | (6,) | int32 | 连续ND |
| y（输出） | (6,) | float32 | 连续ND |

计算公式：

$$
y[i] = x[\mathrm{indices}[i]],\quad 0 \le i < 6.
$$

> [!CAUTION]注意
> 索引值须满足`0 ≤ indices[i] < 8`，对应本例输入Tensor的有效元素范围。

## 算子设计

1. **设备端核函数**

   - 核函数定义：使用[@kernel](../../api/utils/decorators/kernel.md)声明核函数，在`vf(mode="simt")`区域中编写每个线程执行的操作。
   - 数据划分：使用[simt.block_idx()](../../api/simt/thread/block-idx.md)、[simt.thread_dim()](../../api/simt/thread/thread-dim.md)和[simt.thread_idx()](../../api/simt/thread/thread-idx.md)获取线程块编号、每块线程数和块内线程编号，计算当前线程负责的输出位置。
   - 数据读取：使用`indices[offset]`读取索引，再通过`x[selected]`选取输入元素。
   - 结果写回：使用`y[offset] = x[selected]`将选取的元素写入输出。

2. **Host侧调用**

   使用[@host](../../api/utils/decorators/host.md)声明启动入口，通过`gather_kernel[dim3(1), dim3(32)](x, indices, y)`启动核函数。两个[dim3](../programming/model/simt-programming.md#配置多维线程)分别指定一个线程块和每块32个线程，`x`、`indices`和`y`是输入、索引及输出Tensor。

3. **结果验证**

   在`main()`中准备输入和索引，调用`gather(x, indices)`，再将返回值与按索引取得的预期结果比较。

## 导入CANNBot-DSL模块

导入核函数、SIMT计算区域、线程索引及启动接口。PyTorch和`torch_npu`用于准备数据和验证结果。

```python
import torch
import torch_npu  # noqa: F401

import cannbotdsl as cbd
```

## 实现步骤

### 分配线程任务

线程块（Block）是一组共同执行核函数的线程（Thread）。本例启动一个线程块，包含32个线程。使用以下表达式计算输出位置：

```python
offset = cbd.simt.block_idx()[0] * cbd.simt.thread_dim()[0] + cbd.simt.thread_idx()[0]
```

`simt.block_idx()[0]`是x方向的线程块编号，`simt.thread_dim()[0]`是每块在x方向的线程数，`simt.thread_idx()[0]`是块内x方向的线程编号。本例的块编号为0，线程编号为0～31，因此`offset`为0～31。

输出只有6个元素，使用`if offset < 6:`让编号0～5的线程读取索引并写入结果。

### 实现核函数

输入、索引和输出存放在全局内存（Global Memory，GM）中。各线程通过Tensor的下标操作`[]`直接读取索引和输入数据，并将选取的元素写入输出。

```python
@cbd.kernel
def gather_kernel(x, indices, y):
    with cbd.vf(mode="simt"):
        offset = cbd.simt.block_idx()[0] * cbd.simt.thread_dim()[0] + cbd.simt.thread_idx()[0]
        if offset < 6:
            selected = indices[offset]
            y[offset] = x[selected]
```

> [!NOTE]说明
> 以编号为0的线程为例，`indices[0]`为6，因此读取`x[6]`并写入`y[0]`。每个有效线程写入不同的输出位置。
>
> SIMT也可以使用UB（Unified Buffer，统一缓冲区）中的共享内存，在同一线程块内交换和复用数据。相关用法见[内存层级与数据访问](../programming/model/simt-memory.md)。

### 定义Host启动入口

`gather`按索引的形状分配输出`y`，再调用Host入口`run`。`dim3(1)`和`dim3(32)`分别指定一个线程块和每块32个线程。

```python
@cbd.host
def run(x, indices, y):
    gather_kernel[cbd.dim3(1), cbd.dim3(32)](x, indices, y)


def gather(x, indices):
    y = torch.empty(indices.shape, dtype=x.dtype, device=x.device)
    run(x, indices, y)
    return y
```

## 结果验证

准备长度为8的输入和6个索引，调用`gather(x, indices)`。将返回的6个元素读回CPU，与预期值比较。

```python
def main():
    x = torch.arange(8, dtype=torch.float32, device="npu:0") * 10
    indices = torch.tensor([6, 2, 0, 7, 2, 4], dtype=torch.int32, device="npu:0")
    y = gather(x, indices)

    result = y.cpu()
    expected = torch.tensor([60, 20, 0, 70, 20, 40], dtype=torch.float32)
    torch.testing.assert_close(result, expected, rtol=0, atol=0)
    print("SIMT Gather example passed")
    print(result.tolist())


if __name__ == "__main__":
    main()
```

## 完整代码

保存为`gather_simt.py`。

<!-- runnable-example:start -->

```python
import torch
import torch_npu  # noqa: F401

import cannbotdsl as cbd


@cbd.kernel
def gather_kernel(x, indices, y):
    with cbd.vf(mode="simt"):
        offset = cbd.simt.block_idx()[0] * cbd.simt.thread_dim()[0] + cbd.simt.thread_idx()[0]
        if offset < 6:
            selected = indices[offset]
            y[offset] = x[selected]


@cbd.host
def run(x, indices, y):
    gather_kernel[cbd.dim3(1), cbd.dim3(32)](x, indices, y)


def gather(x, indices):
    y = torch.empty(indices.shape, dtype=x.dtype, device=x.device)
    run(x, indices, y)
    return y


def main():
    x = torch.arange(8, dtype=torch.float32, device="npu:0") * 10
    indices = torch.tensor([6, 2, 0, 7, 2, 4], dtype=torch.int32, device="npu:0")
    y = gather(x, indices)

    result = y.cpu()
    expected = torch.tensor([60, 20, 0, 70, 20, 40], dtype=torch.float32)
    torch.testing.assert_close(result, expected, rtol=0, atol=0)
    print("SIMT Gather example passed")
    print(result.tolist())


if __name__ == "__main__":
    main()
```

<!-- runnable-example:end -->

## 编译与执行

完成[环境准备](./environment.md)后，在代码文件所在目录执行：

```bash
python gather_simt.py
```

校验通过后输出：

```text
SIMT Gather example passed
[60.0, 20.0, 0.0, 70.0, 20.0, 40.0]
```
