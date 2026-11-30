# 算子入图

<script setup>
import { withBase } from 'vitepress'
</script>

本例将快速入门中的矢量加法注册为 PyTorch 自定义算子 `guide_ops::add`，再用 `torch.compile` 编译调用它的模型。两个输入都是长度为 64 的一维 `float32` NPU Tensor，输出是对应元素之和。

<figure class="guide-diagram guide-diagram--asc">

![构图时使用 register_fake 注册的函数推导输出规格，执行时由 NPU 实现调用加法核函数。](../../figures/graph-operator.svg)

<figcaption>同一个算子在构图和执行时使用的实现</figcaption>
</figure>

## 注册算子

`@torch.library.custom_op` 将 `add_npu` 注册为加法算子的 NPU 实现。模型传入真实 Tensor 时，`add_npu` 调用 Python 接口 `add` 分配输出，再通过 Host 入口 `run` 启动加法核函数。

`@add_npu.register_fake` 给同一个算子注册构图时的输出推导函数 `add_fake`。加法输出与 `x` 的 shape、类型和设备相同，构图时用 `torch.empty_like(x)` 就能描述输出，无需计算元素之和。

::: info 输出规格
FakeTensor 实现应描述设备实现实际返回的结果。例如，Attention 输出投影将每个 Token 投影到 5120 维，输出类型为 BF16，因此使用 `x.new_empty((x.shape[0], 5120), dtype=torch.bfloat16)` 描述输出。[Attention 输出投影中的图模式调用](../../practice/attention-output-projection.md#注册算子与图模式调用)
:::

## 编译并执行模型

模型通过 `torch.ops.guide_ops.add(x, y)` 调用已注册的算子。下面的文件包含核函数、Host 入口、PyTorch 注册和模型调用。在已配置 CANNBot-DSL、PyTorch、torch_npu 和 TorchAir 的 NPU 环境中，<a :href="withBase('/examples/graph_add.py')" download="graph_add.py">下载完整示例 graph_add.py</a> 后运行：

```bash
python3 graph_add.py
```

示例将 0 到 63 分别加 1，并将图模式输出与 `x + y` 逐元素比较。校验通过后程序正常退出。

<<< ../../../../project/public/examples/graph_add.py

此例在图中执行一个加法节点。需要将图中相邻的计算任务融合执行时，可进一步配置[SuperKernel与EarlyStart](./superkernel.md)。
