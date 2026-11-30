<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# 异构系统与编程模型

<span id="异构系统"></span>
<span id="host与device"></span>

## 什么是异构系统？

基于昇腾处理器的异构系统，通过CPU与昇腾NPU协同工作，分别承担通用处理与高密度并行计算。

| **角色** | **组成** | **职责** |
| --- | --- | --- |
| **Host（主机）** | CPU + Host Memory | 通用计算、资源管理、任务调度、统筹协调 |
| **Device（设备）** | 昇腾NPU + Device Memory | 高密度并行计算（深度学习推理/训练、图像处理等） |

<span id="程序组成"></span>

## 昇腾应用程序的组成

基于昇腾异构系统的应用程序包含Host代码和Device代码，分别在CPU与NPU上执行。

| **代码类型** | **运行位置** | **编程语言** | **核心职责** |
| --- | --- | --- | --- |
| **Host代码** | CPU（Host侧） | Python | 管理设备内存、传递数据、启动NPU计算任务并等待任务完成 |
| **Device代码** | NPU（Device侧） | CANNBot-DSL（Python语法） | 以核函数（Kernel）的形式执行并行计算任务 |

::: info 说明
在CANNBot-DSL中，使用[@host](../../api/language/host.md)定义Host函数，使用[@kernel](../../api/language/kernel.md)定义AI Core核函数。Host函数通过`kernel[启动配置](实参)`启动核函数。
:::

<span id="hardware-model-s0"></span>
<span id="host内存与设备内存"></span>
<span id="host-memory与device-memory"></span>
<span id="任务之间的数据传递"></span>
<span id="核函数调度与执行"></span>

## Host与Device的协作流程

Host Memory与Device Memory具有独立的内存空间，数据通过运行时接口在两者之间传递。以Host准备输入并读取计算结果为例，典型流程如下。

1. **分配内存**：在Device Memory中分配输入、输出及工作空间。
2. **数据搬入**：将输入数据从Host Memory拷贝到Device Memory。
3. **启动NPU计算任务**：Host传入参数和启动配置，启动Device侧的核函数。
4. **同步等待**：Host读取结果前，等待相关设备任务完成。
5. **数据搬出**：将所需结果从Device Memory拷贝回Host Memory。

<figure class="guide-diagram guide-diagram--asc" tabindex="0" aria-label="分配内存、数据搬入、启动NPU计算任务、同步等待和数据搬出">

![Host分配设备内存并搬入输入数据，启动NPU核函数，等待任务完成后搬出计算结果。](../figures/host-device-workflow.svg)

<figcaption>Host与Device协作完成计算的典型流程</figcaption>
</figure>

::: info 说明
Host与Device异步执行，Host读取设备结果前需要确保相关任务已完成。具体等待方式由所用运行时接口决定。连续设备任务的中间结果可以保留在Device Memory中；同一[执行流](../programming/compilation/torch-interop.md#执行流)内按任务顺序使用结果，跨流协作需要建立执行依赖。
:::

<span id="ai-core的计算与存储"></span>

## AI Core：NPU的核心计算单元

AI Core是昇腾NPU的计算核心。NPU可通过多个计算核并行处理不同的数据块。AI Core使用的主要计算与存储资源包括：

- **标量处理单元**：执行地址计算、分支与循环控制。
- **矢量处理单元**：执行逐元素运算、归约等矢量计算，支持SIMD和SIMT编程方式。
- **矩阵运算单元**：执行矩阵乘加，使用SIMD编程方式。
- **Device侧本地存储（Local Memory）**：暂存计算所需的数据，例如UB（Unified Buffer，统一缓冲区），用于数据复用并减少对设备全局内存（Global Memory，GM）的访问。

GM用于保存核函数的输入、输出和工作空间。数据搬运单元负责GM与片上存储、不同片上存储之间的数据传输。

::: info 说明
Ascend 950PR&950DT系列产品支持SIMD与SIMT。具体计算单元、存储资源及数据路径，分别见[SIMD抽象硬件架构](../programming/model/abstract-hardware-architecture.md)和[SIMT抽象硬件架构](../programming/model/simt-architecture.md)。
:::

<span id="simd与simt编程模型"></span>

## SIMD与SIMT并行模型

SIMD（Single Instruction, Multiple Data，单指令多数据）与SIMT（Single Instruction, Multiple Threads，单指令多线程）是两种并行执行模型。

| **模型** | **全称** | **核心思想** | **适用场景** |
| --- | --- | --- | --- |
| **SIMD** | 单指令多数据 | 同一条指令对多个数据执行相同操作 | 规整、高密度计算，例如矩阵乘法、归约与逐元素运算 |
| **SIMT** | 单指令多线程 | 多个线程执行同一程序，各线程处理自己的数据 | 离散数据访问、复杂分支与稀疏计算 |

以逐元素加法为例，SIMD使用一条矢量加法指令处理一组元素；SIMT中，各线程分别计算其负责的元素。下图以4个元素示意两种表达方式。

<figure class="guide-diagram guide-diagram--asc" tabindex="0" aria-label="同一逐元素加法的SIMD与SIMT表达方式">

![SIMD通过一条矢量加法指令处理一组元素，SIMT的各线程分别计算对应元素。](../figures/simd-simt-comparison.svg)

<figcaption>同一逐元素加法的SIMD与SIMT表达方式</figcaption>
</figure>

<span id="核函数编程的基本步骤"></span>

<span id="simd核函数-kernel-编程基本步骤"></span>

### SIMD核函数（Kernel）编程基本步骤（遵循SPMD模型）

> **SIMD的SPMD模型（Single Program, Multiple Data）**：以逻辑Block为并行执行单元，通过[**get_block_idx()**](../../api/execution/device/get-block-idx.md)获取Block索引。每个Block执行同一份算子核函数（Kernel）代码，基于Block索引划分各Block的数据处理范围，便于进行多核负载均衡与并行调度。

1. **Tiling（分块）**：为各逻辑Block划分负责的数据块，并确定核内每次计算的数据范围。
2. **数据搬入**：使用[mem_copy](../../api/data-movement/mem-copy.md)将输入从GM搬入相应的片上存储。
3. **数据计算**：矢量计算使用[vload](../../api/compute/vector/load/vload.md)加载数据，调用矢量计算接口后通过[vstore](../../api/compute/vector/store/vstore.md)写回；矩阵计算使用[matmul](../../api/compute/matrix/matmul.md)完成矩阵乘加。
4. **数据搬出**：使用`mem_copy`将片上存储中的结果写回GM。

::: info 说明
DSL框架根据框架管理的Buffer、RingBuffer对应Tensor的读写关系，自动生成[搬运与计算之间的同步](../programming/model/memory-model.md#搬运与计算的依赖)。
:::

<span id="simt核函数-kernel-编程基本步骤"></span>

### SIMT核函数（Kernel）编程基本步骤（遵循SPMD模型）

> **SIMT的SPMD模型（Single Program, Multiple Data）**：每个线程运行同一份程序，通过线程块索引和线程索引确定各线程处理的数据。

1. **Tiling（分块）**：使用[dim3](../../api/simt/launch.md#dim3配置)配置线程块和线程数量，通过[simt.block_idx()](../../api/simt/thread/block-idx.md)、[simt.thread_dim()](../../api/simt/thread/thread-dim.md)和[simt.thread_idx()](../../api/simt/thread/thread-idx.md)计算当前线程处理的数据位置。
2. **数据搬入**：通过Tensor下标直接读取GM中的元素，由相应的线程访问指令加载数据。
3. **数据计算**：使用标量表达式、分支和循环完成当前线程的计算。线程间交换数据时，按[线程协作](../programming/model/simt-cooperation.md)组织同步。
4. **数据搬出**：通过Tensor下标将结果写回GM中的输出位置。

完整示例分别见[矢量加法快速入门（SIMD）](./add-simd.md)和[Gather算子快速入门（SIMT）](./gather-simt.md)。

<span id="选择编程方式"></span>

## 编程模型选型指南

SIMD适合高密度的矢量与矩阵计算；SIMT为离散数据访问和复杂控制逻辑提供逐线程的表达方式。两者可以在同一算子中配合使用。

| **编程模型** | **支持范围** | **适用场景** | **芯片支持** |
| --- | --- | --- | --- |
| **SIMD** | 矢量、矩阵与融合计算 | 规整、高密度任务，例如矩阵乘法、归约与逐元素变换 | Ascend 950PR&950DT系列产品 |
| **SIMT** | 矢量计算 | 离散数据访问、复杂分支与稀疏计算 | Ascend 950PR&950DT系列产品 |
| **SIMD+SIMT混合** | 矢量、矩阵与融合计算 | 用SIMT处理索引或分支逻辑，用SIMD处理批量计算 | Ascend 950PR&950DT系列产品 |

::: info 说明
**快速选型建议：**

- 开发常规高性能算子（如矩阵乘、逐元素算子）时，建议使用SIMD编程模型。
- 对于涉及离散数据或复杂分支逻辑的算子，可以尝试使用SIMT编程模型。
:::

## 小结

昇腾异构计算的核心逻辑可概括为：**Host（CPU）调度 + Device（NPU）执行**

- **Host**侧：统筹资源、调度任务。
- **Device**侧：核心是**AI Core**，支持以**SIMD为主、SIMT为辅**的新同构编程模型。

可通过[SIMD矢量加法](./add-simd.md)或[SIMT Gather](./gather-simt.md)继续学习核函数实现、Host调用及编译运行。

<span id="code-generation-s7"></span>
