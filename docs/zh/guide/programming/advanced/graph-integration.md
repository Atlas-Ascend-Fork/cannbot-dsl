# 算子入图

本例将快速入门中的矢量加法注册为 PyTorch 自定义算子 `guide_ops::add`，再用 `torch.compile` 编译调用它的模型。两个输入都是长度为 64 的一维 `float32` NPU Tensor，输出是对应元素之和。

![构图时使用 register_fake 注册的函数推导输出规格，执行时由 NPU 实现调用加法核函数。](../../figures/graph-operator.svg)

## 注册算子

`@torch.library.custom_op` 将 `add_npu` 注册为加法算子的 NPU 实现。模型传入真实 Tensor 时，`add_npu` 调用 Python 接口 `add` 分配输出，再通过 Host 入口 `run` 启动加法核函数。

`@add_npu.register_fake` 给同一个算子注册构图时的输出推导函数 `add_fake`。加法输出与 `x` 的 shape、类型和设备相同，构图时用 `torch.empty_like(x)` 就能描述输出，无需计算元素之和。

> [!NOTE]输出规格
> FakeTensor 实现应描述设备实现实际返回的结果。例如，Attention 输出投影将每个 Token 投影到 5120 维，输出类型为 BF16，因此使用 `x.new_empty((x.shape[0], 5120), dtype=torch.bfloat16)` 描述输出。[Attention 输出投影中的图模式调用](../../practice/attention-output-projection.md#注册算子与图模式调用)

## 编译并执行模型

模型通过 `torch.ops.guide_ops.add(x, y)` 调用已注册的算子。下面的文件包含核函数、Host 入口、PyTorch 注册和模型调用。在已配置 CANNBot-DSL、PyTorch、torch_npu 和 TorchAir 的 NPU 环境中，将下方代码保存为 `graph_add.py` 后运行：

```bash
python3 graph_add.py
```

示例将 0 到 63 分别加 1，并将图模式输出与 `x + y` 逐元素比较。校验通过后程序正常退出。

```python
import torch
import torch_npu  # noqa: F401  # 向 PyTorch 注册 Ascend NPU 后端
import torchair  # noqa: F401  # 注册 npugraph_ex 图编译后端


@cbd.kernel
def _reg_add_kernel(src0, src1, dst):
    # 分配三块 UB 缓冲区，并取得用于访问它们的 Tensor
    src0_ub = cbd.Buffer(cbd.MemLoc.UB, src0.dtype, cbd.make_layout((64,)))
    src1_ub = cbd.Buffer(cbd.MemLoc.UB, src1.dtype, cbd.make_layout((64,)))
    dst_ub = cbd.Buffer(cbd.MemLoc.UB, dst.dtype, cbd.make_layout((64,)))

    # 将两个输入从 GM 搬入 UB
    cbd.mem_copy(src0_ub, src0)
    cbd.mem_copy(src1_ub, src1)

    with cbd.vf(mode="simd"):
        # 让全部 64 个 float32 元素参与计算；float32 的位宽为 32 bit
        mask, _ = cbd.reg.update_mask(64, elem_bits=32)
        # 从两个 UB 缓冲区的起始位置加载数据，逐元素相加
        result = cbd.reg.vadd(cbd.reg.vload(src0_ub), cbd.reg.vload(src1_ub), mask=mask)
        # 从输出缓冲区的第 0 个元素开始，写入相加结果
        cbd.reg.vstore(dst_ub, 0, result, mask)

    # 将计算结果从 UB 搬回 GM
    cbd.mem_copy(dst, dst_ub)


@cbd.host
def run(src0, src1, dst):
    _reg_add_kernel[1](src0, src1, dst)


def add(src0, src1):
    dst = torch.empty_like(src0)
    run(src0, src1, dst)
    return dst


@torch.library.custom_op("guide_ops::add", mutates_args=(), device_types="npu")
def add_npu(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return add(x, y)


@add_npu.register_fake
def add_fake(x, y):
    return torch.empty_like(x)


def model(x, y):
    return torch.ops.guide_ops.add(x, y)


def main():
    compiled_model = torch.compile(model, backend="npugraph_ex", fullgraph=True)
    x = torch.arange(64, dtype=torch.float32, device="npu")
    y = torch.ones_like(x)
    result = compiled_model(x, y)
    torch.testing.assert_close(result.cpu(), (x + y).cpu())


if __name__ == "__main__":
    main()
```

此例在图中执行一个加法节点。需要将图中相邻的计算任务融合执行时，可进一步配置[SuperKernel与EarlyStart](./superkernel.md)。
