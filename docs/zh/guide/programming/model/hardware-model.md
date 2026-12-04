# 异构系统

昇腾异构系统由CPU和昇腾NPU协同工作。CPU及其内存分别称为Host（主机）和Host Memory；昇腾NPU及其内存分别称为Device（设备）和Device Memory。Host负责资源管理和任务调度，Device负责执行计算。

基于CANNBot-DSL的算子程序包含Host代码和Device代码。Host代码运行在CPU上，负责准备数据、管理Device Memory和启动计算；Device代码采用CANNBot-DSL编写，以[核函数（Kernel）](../../../api/utils/decorators/kernel.md)的形式在NPU上执行。编写算子时，Host函数和核函数均采用Python语法，核函数经编译后由Host代码调用执行。

AI Core是昇腾NPU的计算核心。多个AI Core可以并行执行同一份核函数，各核根据自己的编号处理不同的数据。CANNBot-DSL以SIMD（Single Instruction, Multiple Data，单指令多数据）为主要编程方式，通过矢量或矩阵指令处理多个数据。在Ascend 950PR&950DT系列产品上，还可以使用SIMT（Single Instruction, Multiple Threads，单指令多线程）作为补充，以线程为单位描述数据访问和计算。

Host Memory与Device Memory具有独立的内存空间，两者之间的数据传输和核函数启动通过运行时接口完成。以Host准备输入并读取结果为例，Host先将输入数据传输到Device Memory，再启动核函数执行计算；相关任务完成后，将所需结果拷贝回Host Memory。下图展示Host将核函数任务提交到Device，并由任务调度器分发到多个AI Core执行的过程。

![CPU上的Host进程提交核函数任务，NPU上的任务调度器将任务分发给多个AI Core执行。](../../figures/kernel-task-dispatch.svg)

> [!NOTE]说明
> 执行流（Stream）用于组织设备任务的执行顺序。异步调用、结果等待及设备任务之间的数据依赖，见[算子调用与异步执行](../compilation/torch-interop.md#执行流与结果读取)。
