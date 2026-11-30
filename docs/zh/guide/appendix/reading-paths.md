<span id="README-s0"></span>
<span id="overview-s0"></span>
<span id="overview-s2"></span>
<span id="按开发任务阅读"></span>
<span id="overview-s5"></span>
<span id="查阅术语和接口"></span>
<span id="overview-s6"></span>

# 分主题阅读指南

完成快速入门后，可根据当前开发任务查找相关内容。下表为按需查阅入口，基础学习顺序见概述页。

| 当前任务 | 相关内容 |
| --- | --- |
| 选择编译与运行方式 | [编译与运行概述](../programming/compilation/compilation-model.md)、[在线编译与调用](../programming/compilation/jit-compilation.md)、[离线编译与部署](../programming/compilation/aot-packaging.md) |
| 区分编译期值与运行时值 | [编译期与运行时](../programming/compilation/type-system.md)、[控制流](../programming/compilation/staging.md) |
| 支持动态输入 | [参数规格与形状](../programming/compilation/jit-arguments.md)、[动态形状与片上缓冲区](../programming/compilation/dynamic-shape-buffers.md) |
| 安排预取和缓冲区轮转 | [片上存储复用与流水](../programming/advanced/onchip-memory.md) |
| 组织矩阵与矢量阶段 | [Cube与Vector混合计算](../programming/model/cube-and-mix.md)、[Attention输出投影实践](../practice/attention-output-projection.md) |
| 减少编译和任务开销 | [编译结果复用](../programming/compilation/compilation-cache.md)、[SuperKernel与EarlyStart](../programming/advanced/superkernel.md) |
| 定位编译或计算问题 | [编译诊断与设备异常定位](../programming/debugging/ascendc-dump.md)、[功能调试与精度验证](../programming/debugging/debugging.md) |
| 测量并优化性能 | [性能测量与分析](../programming/debugging/performance-measurement.md)、[性能调优](../programming/debugging/performance.md) |
| 调用与部署算子 | [算子调用与异步执行](../programming/compilation/torch-interop.md)、[离线编译与部署](../programming/compilation/aot-packaging.md) |
| 将算子接入计算图 | [算子入图](../programming/advanced/graph-integration.md)、[SuperKernel与EarlyStart](../programming/advanced/superkernel.md) |

接口原型和参数范围查阅[CANNBot-DSL API](../../api/index.md)，术语查阅[术语表](./glossary.md)。
