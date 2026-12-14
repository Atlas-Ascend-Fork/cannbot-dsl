# CANNBot-DSL概述与学习路径

## CANNBot-DSL简介

CANNBot-DSL 是一门基于 Python 的领域专用语言（DSL），用于开发和优化昇腾 NPU 算子。开发者可以指定如何划分计算任务、将哪些数据保留在片上，以及何时搬运和计算。

## 学习路径

### 快速入门

先了解 CPU 和 NPU 如何协作，再选择矢量加法或 Gather 样例，在 NPU 上运行算子并验证结果。

| 步骤 | 学习内容 |
| --- | --- |
| **准备环境** | [安装 CANNBot-DSL 并验证环境](./getting-started/environment.md) |
| **了解执行过程** | [异构系统与编程模型](./getting-started/heterogeneous-system-and-programming-model.md) |
| **体验 SIMD 编程** | [使用矢量指令实现加法](./getting-started/add-simd.md) |
| **体验 SIMT 编程** | [使用多线程实现 Gather](./getting-started/gather-simt.md) |
| **调用算子** | [从 Python 调用算子](./programming/compilation/compilation-model.md#从python调用算子)、[封装 Python 接口](./programming/compilation/torch-interop.md) |
| **验证与调试** | [功能调试与精度验证](./programming/debugging/debugging.md)、[编译与异常诊断](./programming/debugging/exception-diagnostics/README.md) |

### 进阶编程

学习如何在多个核之间分配任务，在核内分块搬运数据，并根据计算特点选择 SIMD 或 SIMT 编程方式。

| 主题 | 学习内容 |
| --- | --- |
| **编程基础** | [异构系统](./programming/model/hardware-model.md)、[程序组织与执行](./programming/model/model-overview.md)、[控制流](./programming/compilation/staging.md) |
| **数据组织与存储管理** | [Tensor 与缓冲区](./programming/model/data-organization/tensor-and-buffers.md)、[Tensor 切片与数据搬运](./programming/model/data-organization/tile-and-copy.md)、[缓冲区自动同步](./programming/model/memory-model.md) |
| **多核并行与数据分块** | [核间任务分配](./programming/model/tiling.md)、[核内分块与存储容量](./programming/model/tiling-capacity.md)、[Tiling 参数计算与传递](./programming/model/tiling-parameters.md) |
| **AI Core SIMD 编程** | [抽象硬件架构](./programming/model/abstract-hardware-architecture.md)、[矢量计算](./programming/model/vector/README.md)、[矩阵计算](./programming/model/matrix/README.md) |
| **AI Core SIMT 编程** | [线程架构与核函数](./programming/model/simt-programming.md)、[内存层级与数据访问](./programming/model/simt-memory.md)、[线程协作与同步](./programming/model/simt-cooperation.md) |
| **编译与运行** | [参数规格与形状](./programming/compilation/jit-arguments.md)、[在线编译与调用](./programming/compilation/jit-compilation.md)、[离线编译与部署](./programming/compilation/aot-packaging.md)、[编译结果复用](./programming/compilation/compilation-cache.md) |

### 高级编程

学习多核协作与算子融合的方法，了解如何将算子接入计算图，并根据性能分析结果优化算子。

| 主题 | 学习内容 |
| --- | --- |
| **存储与同步** | [使用 RingBuffer 复用缓冲区](./programming/model/data-organization/ring-buffer.md)、[片上存储复用与流水](./programming/advanced/onchip-memory.md)、[核间同步与数据共享](./programming/advanced/synchronization.md) |
| **混合计算** | [Cube 与 Vector 混合计算](./programming/model/cube-and-mix.md)、[SIMD 与 SIMT 混合编程](./programming/advanced/simd-simt-mixing.md) |
| **AI CPU 编程** | [AI CPU 编程基础](./programming/model/aicpu.md)、[编译与调用](./programming/model/aicpu-runtime.md) |
| **算子融合与入图** | [融合算子设计](./programming/advanced/fusion-design.md)、[算子入图](./programming/advanced/graph-integration.md)、[SuperKernel 与 EarlyStart](./programming/advanced/superkernel.md) |
| **性能分析与优化** | [性能测量与分析](./programming/debugging/performance-measurement.md)、[性能调优](./programming/debugging/performance.md)、[避免 UB 的 bank 冲突](./programming/advanced/ub-bank-conflict.md) |
| **算子实践** | [Attention 输出投影融合算子](./practice/attention-output-projection.md) |
