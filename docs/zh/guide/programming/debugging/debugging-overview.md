# 调试与性能优化概述

开发AI Core算子时，可以根据遇到的问题选择检查方法。编译或设备执行失败时，先定位出错的代码；算子能运行但结果有误时，沿数据搬运和计算过程检查中间值。验证结果正确后，再采集设备耗时并分析瓶颈。

## 按功能查找文档

| 章节 | 适用场景 |
| --- | --- |
| [功能调试](./functional-debugging/README.md) | 核对输出和中间结果，查看生成的Ascend C源码、调用前的输入Tensor和分块结果。 |
| [编译与异常诊断](./exception-diagnostics/README.md) | 检查编译错误和设备异常，读取诊断报告与异常Tensor文件。 |
| [性能分析与调优](./performance-tuning/README.md) | 采集设备耗时，分析AI Core和AI CPU任务，比较流水消融及优化方案。 |

## 按问题选择方法

| 遇到的问题 | 可以查看什么 | 使用方法 |
| --- | --- | --- |
| 编译失败 | 根据编译器报告的错误消息和DSL源码位置，检查参数和缓冲区声明 | [错误码参考](../../appendix/error_codes/error-code-reference.md) |
| 想核对DSL算子生成的指令 | 打开对应编译变体的`kernel.asc`，查看数据搬运、计算和同步操作 | [查看生成源码](./ascendc-dump.md#查看源码) |
| 设备报告AI Core Error | 默认保存基础异常信息。编译时开启`CANNBOTDSL_AIC_ERROR_DEBUG=1`，在产物中保留设备行号、Ascend C源码及可用的Python来源映射，供报告展示代码位置和上下文 | [定位AI Core Error](./aic-error-debug.md#python源码定位) |
| 想知道反汇编中的指令或异常PC对应哪次Python调用 | 在同次构建的设备二进制中查询指令地址，查看Python行列及内联调用链 | [使用llvm-symbolizer定位设备指令对应的Python源码](./exception-diagnostics/llvm-symbolizer.md) |
| 输出与参考结果不一致 | 用`cbd.print`查看核号、索引等标量，用`dump_tensor`检查搬入的数据，用`dump_reg`检查SIMD寄存器中的计算结果 | [检查核函数中的中间结果](./debugging.md#检查核函数中的中间结果) |
| 只有特定输入出错 | 导出本次调用的输入Tensor并保存Tiling记录，核对实际输入、启动核数和可解析的分块范围 | [输入Tensor导出](./input-tensor-dump.md)与[Tiling结果采集](./tiling-dump.md) |
| 想比较两种实现的执行时间 | 使用CANN性能工具采集目标核函数的设备任务耗时，在相同输入下比较多次测量结果 | [读取设备任务耗时](./performance-measurement.md#读取设备任务耗时) |
| 核函数耗时较长，需要确定优化方向 | 从性能报告中查看各核的工作量、搬运与计算的等待区间，再调整任务分配或缓冲区的使用方式 | [分析性能报告](./performance-measurement.md#根据性能报告选择优化方向) · [双缓冲调优结果](./performance.md#计算等待下一块输入) |

> [!NOTE]说明
> CANNBot-DSL向CANN上报核函数及Tensor参数信息。设备性能数据由CANN工具采集；调优单个核函数时，主要比较设备任务耗时。
