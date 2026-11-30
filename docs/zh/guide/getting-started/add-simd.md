# 矢量加法快速入门（SIMD）

## 任务与目标

本节以Add算子为例，介绍CANNBot-DSL SIMD算子的开发流程，涵盖设备端核函数（Kernel）的编写、Host侧调用、编译运行和结果验证。通过本示例，您可以了解如何组织一个完整的算子程序，以及如何使用数据搬运和矢量计算接口实现逐元素加法。

本示例将两个长度为64、数据类型为float32的一维输入逐元素相加，使用一个核完成计算。下面先介绍算子功能与设计，再分步实现核函数和Host调用，最后给出完整代码与运行方法。

::: info 说明
开始前，请先参考[环境准备](./environment.md)配置开发环境。
:::

## 算子设计规格

| 参数 | 形状 | 数据类型 | 格式 |
| --- | --- | --- | --- |
| src0（输入） | (64,) | float32 | 连续ND |
| src1（输入） | (64,) | float32 | 连续ND |
| dst（输出） | (64,) | float32 | 连续ND |

计算公式：

$$
\mathrm{dst}[i]=\mathrm{src0}[i]+\mathrm{src1}[i],\quad 0\le i<64.
$$

## 算子设计

<ol class="guide-steps">
<li>

**设备端核函数**

- 核函数定义：通过[@kernel](../../api/language/kernel.md)声明设备上执行的核函数。
- 缓冲区分配：使用[Buffer](../../api/data-structures/storage/buffer/overview.md)在UB（Unified Buffer，统一缓冲区）中为两个输入和一个输出分别分配缓冲区，使用[make_layout](../../api/data-structures/tensor/make_layout.md)指定形状。
- 数据搬入：使用[mem_copy](../../api/data-movement/mem-copy.md)将输入数据从GM（Global Memory，全局内存）搬入UB。
- 数据计算：在`vf(mode="simd")`区域中，使用[update_mask](../../api/compute/vector/reg_mask/update-mask.md)设置参与计算的元素，通过[vload](../../api/compute/vector/load/vload.md)读取数据、[vadd](../../api/compute/vector/reg_arith/vadd.md)逐元素相加、[vstore](../../api/compute/vector/store/vstore.md)将结果写回UB。
- 数据搬出：使用[mem_copy](../../api/data-movement/mem-copy.md)将相加结果从UB写回GM中的输出Tensor。

</li>
<li>

**Host侧调用**

通过[@host](../../api/language/host.md)声明启动入口，使用`_reg_add_kernel[1](src0, src1, dst)`启动一个逻辑Block，并传入两个输入和一个输出。[方括号中的`1`](../../api/language/launch.md)表示启动的Block数量。

</li>
<li>

**结果验证**

在 `main()` 中准备两个输入，调用 `add(src0, src1)`，再将返回值与逐元素相加的预期结果比较。

</li>
</ol>

<figure class="guide-diagram guide-diagram--asc" tabindex="0" aria-label="Host函数启动核函数，核函数搬入输入、完成加法并写回输出">

![Host函数启动设备上的矢量加法任务，核函数完成输入搬运、计算和结果写回。](../programming/model/figures/add-execution.svg)

<figcaption>矢量加法的程序执行流程</figcaption>
</figure>

## 导入CANNBot-DSL模块

导入PyTorch和torch_npu，用于构造NPU Tensor和验证结果；导入CANNBot-DSL的存储、搬运、寄存器计算及启动接口。

```python
import torch
import torch_npu  # noqa: F401

from cannbotdsl import Buffer, MemLoc, host, kernel, make_layout, mem_copy, vf
from cannbotdsl.ops.reg import update_mask, vadd, vload, vstore
```

## 实现步骤

### 定义片上缓冲区

UB是Vector Core（矢量计算核，简称Vector核）内用于暂存数据的片上存储。本例在UB中为两个输入和一个输出分别分配缓冲区，每块保存64个float32元素。

使用`Buffer`分配缓冲区，返回用于访问该缓冲区的Tensor。

```python
src0_ub = Buffer(MemLoc.UB, src0.dtype, make_layout((64,)))
src1_ub = Buffer(MemLoc.UB, src1.dtype, make_layout((64,)))
dst_ub = Buffer(MemLoc.UB, dst.dtype, make_layout((64,)))
```

以第一行为例，三个参数的含义如下。

| 参数 | 含义 |
| --- | --- |
| `MemLoc.UB` | 在UB中分配缓冲区 |
| `src0.dtype` | 使用与输入`src0`相同的元素类型，本例为float32 |
| `make_layout((64,))` | 指定缓冲区的形状为`(64,)`，即一维、64个元素 |

### 实现核函数

通过`@kernel`定义核函数。输入和输出保存在GM中。以下代码先将输入搬入UB，在矢量寄存器中完成相加，再将结果搬回GM。GM、UB与寄存器之间的关系见[抽象硬件架构](../programming/model/abstract-hardware-architecture.md)。

```python
@kernel
def _reg_add_kernel(src0, src1, dst):
    # 分配三块 UB 缓冲区，并取得用于访问它们的 Tensor
    src0_ub = Buffer(MemLoc.UB, src0.dtype, make_layout((64,)))
    src1_ub = Buffer(MemLoc.UB, src1.dtype, make_layout((64,)))
    dst_ub = Buffer(MemLoc.UB, dst.dtype, make_layout((64,)))

    # 将两个输入从 GM 搬入 UB
    mem_copy(src0_ub, src0)
    mem_copy(src1_ub, src1)

    with vf(mode="simd"):
        # 让全部 64 个 float32 元素参与计算；float32 的位宽为 32 bit
        mask, _ = update_mask(64, elem_bits=32)
        # 从两个 UB 缓冲区的起始位置加载数据，逐元素相加
        result = vadd(vload(src0_ub), vload(src1_ub), mask=mask)
        # 从输出缓冲区的第 0 个元素开始，写入相加结果
        vstore(dst_ub, 0, result, mask)

    # 将计算结果从 UB 搬回 GM
    mem_copy(dst, dst_ub)
```

`src0_ub`和`src1_ub`保存搬入UB的输入，`dst_ub`保存相加结果。

`vf(mode="simd")`内执行矢量寄存器计算。`vload`从UB读取数据，`vadd`将对应位置的元素相加，`vstore`将结果写回UB。

::: info 说明
`mask`是掩码，用于指定参与计算和写回的元素。`update_mask(64, elem_bits=32)`中的`64`是待处理元素个数，`32`表示每个元素占32位，与float32对应。本例让全部64个元素参与计算。第二个返回值是剩余元素个数，本例一次完成计算，使用`_`忽略该值。
:::

在Ascend 950PR&950DT系列产品上，一个矢量寄存器为256字节，可容纳64个float32元素，因此本例一次处理64个元素。`vload`省略偏移参数时从缓冲区起始位置读取；`vstore(dst_ub, 0, result, mask)`中的`0`也是元素偏移，表示从输出缓冲区的第一个元素开始写入。

### 定义Host启动入口

`add` 分配输出 `dst`，再调用 Host 入口 `run`。核函数启动配置 `[1]` 表示使用一个 Block。

```python
@host
def run(src0, src1, dst):
    _reg_add_kernel[1](src0, src1, dst)


def add(src0, src1):
    dst = torch.empty_like(src0)
    run(src0, src1, dst)
    return dst
```

## 结果验证

构造两个长度为 64 的输入，调用 `add(src0, src1)`，将返回的 Tensor 读回 CPU 与预期结果比较。

```python
def main():
    src0 = torch.arange(64, dtype=torch.float32, device="npu:0")
    src1 = torch.arange(64, dtype=torch.float32, device="npu:0") + 1.0
    dst = add(src0, src1)

    result = dst.cpu()
    torch.testing.assert_close(result, src0.cpu() + src1.cpu())
    print("reg compute example passed")
    print(f"first={float(result[0]):.4f}, last={float(result[-1]):.4f}")


if __name__ == "__main__":
    main()
```

输入分别为 `0, 1, ..., 63` 和 `1, 2, ..., 64`，预期输出为 `1, 3, ..., 127`。

## 完整代码

文件名：`add_simd.py`。

<!-- runnable-example:start -->
```python
import torch
import torch_npu  # noqa: F401  # 向 PyTorch 注册 Ascend NPU 后端

from cannbotdsl import Buffer, MemLoc, host, kernel, make_layout, mem_copy, vf
from cannbotdsl.ops.reg import update_mask, vadd, vload, vstore


@kernel
def _reg_add_kernel(src0, src1, dst):
    # 分配三块 UB 缓冲区，并取得用于访问它们的 Tensor
    src0_ub = Buffer(MemLoc.UB, src0.dtype, make_layout((64,)))
    src1_ub = Buffer(MemLoc.UB, src1.dtype, make_layout((64,)))
    dst_ub = Buffer(MemLoc.UB, dst.dtype, make_layout((64,)))

    # 将两个输入从 GM 搬入 UB
    mem_copy(src0_ub, src0)
    mem_copy(src1_ub, src1)

    with vf(mode="simd"):
        # 让全部 64 个 float32 元素参与计算；float32 的位宽为 32 bit
        mask, _ = update_mask(64, elem_bits=32)
        # 从两个 UB 缓冲区的起始位置加载数据，逐元素相加
        result = vadd(vload(src0_ub), vload(src1_ub), mask=mask)
        # 从输出缓冲区的第 0 个元素开始，写入相加结果
        vstore(dst_ub, 0, result, mask)

    # 将计算结果从 UB 搬回 GM
    mem_copy(dst, dst_ub)


@host
def run(src0, src1, dst):
    _reg_add_kernel[1](src0, src1, dst)


def add(src0, src1):
    dst = torch.empty_like(src0)
    run(src0, src1, dst)
    return dst


def main():
    src0 = torch.arange(64, dtype=torch.float32, device="npu:0")
    src1 = torch.arange(64, dtype=torch.float32, device="npu:0") + 1.0
    dst = add(src0, src1)

    result = dst.cpu()
    torch.testing.assert_close(result, src0.cpu() + src1.cpu())
    print("reg compute example passed")
    print(f"first={float(result[0]):.4f}, last={float(result[-1]):.4f}")


if __name__ == "__main__":
    main()
```
<!-- runnable-example:end -->

## 编译与执行

完成[环境准备](./environment.md)后，在代码文件所在目录执行：

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
python add_simd.py
```

运行成功后输出：

```text
reg compute example passed
first=1.0000, last=127.0000
```
