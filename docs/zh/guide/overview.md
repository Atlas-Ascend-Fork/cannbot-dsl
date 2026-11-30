# CANNBot-DSL概述与学习路径

## CANNBot-DSL简介

CANNBot-DSL是一门基于Python的领域专用语言（DSL），用于开发和优化在昇腾NPU上运行的自定义算子。开发者可以根据算子特点，显式指定数据如何分块、哪些数据保留在片上存储，以及何时搬运和计算。

## 学习路径

第一次使用CANNBot-DSL，可从快速入门开始。运行样例后，可按需要学习独立开发算子、优化性能或将算子接入计算图。

<div class="learning-path">
<section aria-labelledby="快速入门-运行第一个算子">

### 快速入门 {#快速入门-运行第一个算子}

本阶段的目标是了解CANNBot-DSL的基本开发流程，并在 NPU 上运行第一个算子。

- **环境准备**
  - [安装开发环境并检查NPU](./getting-started/environment.md)
- **编程模型概览**
  - [异构系统与编程模型](./getting-started/heterogeneous-system-and-programming-model.md)
- **动手实践**
  - [SIMD矢量加法](./getting-started/add-simd.md)
  - [SIMT Gather](./getting-started/gather-simt.md)

</section>
<section aria-labelledby="进阶编程-按计算任务选择实现">

### 进阶编程 {#进阶编程-按计算任务选择实现}

本阶段帮助您掌握常用的算子编程方法，能够独立开发和验证矢量算子、矩阵算子和简单融合算子。

- **共用基础**
  - [异构系统](./programming/model/hardware-model.md)
  - [程序组织与执行](./programming/model/model-overview.md)
  - [控制流](./programming/compilation/staging.md)
  - 数据组织与存储管理
    - [Tensor与缓冲区](./programming/model/data-organization/tensor-and-buffers.md)
    - [Tensor切片与数据搬运](./programming/model/data-organization/tile-and-copy.md)
    - [多维数据分块与搬运](./programming/model/data-organization/multidimensional-layout.md)
    - [使用RingBuffer复用缓冲区](./programming/model/data-organization/ring-buffer.md)
    - [动态形状与片上缓冲区](./programming/compilation/dynamic-shape-buffers.md)
  - [缓冲区自动同步](./programming/model/memory-model.md)
- **AI Core SIMD编程**
  - [抽象硬件架构](./programming/model/abstract-hardware-architecture.md)
  - 多核并行与数据分块
    - [核间任务分配](./programming/model/tiling.md)
    - [核内分块与存储容量](./programming/model/tiling-capacity.md)
    - [Tiling参数计算与传递](./programming/model/tiling-parameters.md)
  - 矢量计算
    - [寄存器矢量计算编程](./programming/model/vector/compute.md)
    - 矢量计算特性
      - [UB与寄存器之间的数据访问](./programming/model/vector/vector-memory.md)
      - [掩码与条件选择](./programming/model/vector/vector-predication.md)
      - [逐元素计算、归约与广播](./programming/model/vector/vector-arithmetic.md)
      - [数据类型转换](./programming/model/vector/vector-conversion.md)
      - [数据重排](./programming/model/vector/vector-reorder.md)
    - [矢量计算优化](./programming/model/vector/vector-performance.md)
  - 矩阵计算
    - [Cube矩阵计算编程](./programming/model/matrix/matrix-compute.md)
    - [片上存储与分形布局](./programming/model/matrix/matrix-memory.md)
    - [矩阵数据搬运](./programming/model/matrix/matrix-data-movement.md)
    - [矩阵乘加](./programming/model/matrix/matrix-multiply.md)
    - [矩阵计算进阶：分块与累加](./programming/model/matrix/matrix-accumulation.md)
- **AI Core SIMT编程**
  - [SIMT编程概述](./programming/model/simt-overview.md)
  - [抽象硬件架构](./programming/model/simt-architecture.md)
  - [线程架构与核函数](./programming/model/simt-programming.md)
  - [内存层级与数据访问](./programming/model/simt-memory.md)
  - [线程协作与同步](./programming/model/simt-cooperation.md)
- <span id="集成与部署"></span>**编译与运行**
  - [编译与运行概述](./programming/compilation/compilation-model.md)
  - [参数规格与形状](./programming/compilation/jit-arguments.md)
  - [在线编译与调用](./programming/compilation/jit-compilation.md)
  - [算子调用与异步执行](./programming/compilation/torch-interop.md)
  - [离线编译与部署](./programming/compilation/aot-packaging.md)
  - [编译结果复用](./programming/compilation/compilation-cache.md)
  - [编译期与运行时](./programming/compilation/type-system.md)
  - [编译过程](./programming/compilation/code-generation.md)
- **调试与性能优化**
  - [调试与性能优化概述](./programming/debugging/debugging-overview.md)
  - [功能调试与精度验证](./programming/debugging/debugging.md)
  - [编译诊断与设备异常定位](./programming/debugging/ascendc-dump.md)
  - [性能测量与分析](./programming/debugging/performance-measurement.md)
  - [性能调优](./programming/debugging/performance.md)

</section>
<section aria-labelledby="高级编程-优化性能与开发融合算子">

### 高级编程 {#高级编程-优化性能与开发融合算子}

本阶段帮助您在多个计算阶段间共享数据、组织流水，开发融合算子，并将算子接入计算图。

- **存储与同步**
  - [片上存储复用与流水](./programming/advanced/onchip-memory.md)
  - [避免 UB 的 bank 冲突](./programming/advanced/ub-bank-conflict.md)
  - [核间同步与数据共享](./programming/advanced/synchronization.md)
- **混合计算与融合算子**
  - [Cube与Vector混合计算](./programming/model/cube-and-mix.md)
  - [SIMD与SIMT混合编程](./programming/advanced/simd-simt-mixing.md)
  - [融合算子设计](./programming/advanced/fusion-design.md)
- **AI CPU编程**
  - [AI CPU编程基础](./programming/model/aicpu.md)
  - [编译与调用](./programming/model/aicpu-runtime.md)
- **算子入图与融合**
  - [算子入图](./programming/advanced/graph-integration.md)
  - [SuperKernel与EarlyStart](./programming/advanced/superkernel.md)
- **算子实践**
  - [Attention输出投影融合算子](./practice/attention-output-projection.md)

</section>
</div>
