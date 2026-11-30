# 调试与性能优化概述

开发 AI Core 算子时，可以根据遇到的问题选择检查方法。编译或设备执行失败时，先定位出错的代码；算子能运行但结果有误时，沿数据搬运和计算过程检查中间值。验证结果正确后，再采集设备耗时并分析瓶颈。

| 遇到的问题 | 可以查看什么 | 使用方法 |
| --- | --- | --- |
| 编译失败，或需要核对生成的代码 | 从编译报错指出的 DSL 语句检查参数和缓冲区声明。已生成 Ascend C 源码时，可导出 `kernel.asc` 查看搬运、计算和同步操作 | [定位编译失败](./ascendc-dump.md#定位编译失败) |
| 设备报告 AI Core Error | 查看异常核与指令位置。编译时开启 `CANNBOTDSL_AIC_ERROR_DEBUG=1` 后，报告可显示有明确映射的 Python DSL 语句及行号 | [定位 AI Core Error](./ascendc-dump.md#定位-ai-core-error) |
| 输出与参考结果不一致 | 用 `cbd.print` 查看核号、索引等标量，用 `dump_tensor` 检查搬入的数据，用 `dump_reg` 检查 SIMD 寄存器中的计算结果 | [检查核函数中的中间结果](./debugging.md#检查核函数中的中间结果) |
| 只有特定输入出错 | 保存本次调用的输入 Tensor 快照和 Tiling 记录，核对实际输入、启动核数和可解析的分块范围 | [查看本次输入与分块](./ascendc-dump.md#查看本次输入与分块) |
| 想比较两种实现的执行时间 | 使用 CANN 性能工具采集目标核函数的设备任务耗时，在相同输入下比较多次测量结果 | [读取设备任务耗时](./performance-measurement.md#读取设备任务耗时) |
| 核函数耗时较长，需要确定优化方向 | 从性能报告中查看各核的工作量、搬运与计算的等待区间，再调整任务分配或缓冲区的使用方式 | [分析性能报告](./performance-measurement.md#根据性能报告选择优化方向) · [双缓冲调优结果](./performance.md#buffer-pipeline-comparison) |

::: info 说明
CANNBot-DSL 向 CANN 上报核函数及 Tensor 参数信息。设备性能数据由 CANN 工具采集；调优单个核函数时，主要比较设备任务耗时。
:::
