# 概述

本章节介绍算子开发中的日志打印、断言检查、数据转储、执行打点和性能分析接口。按需要观察的信息选择接口；编程流程与排障方法见[调试与性能优化概述](../../../guide/programming/debugging/debugging-overview.md)。

## 使用场景

- 记录参数、分支和错误原因：使用分级日志。
- 查看标量或字符串：使用`print`。
- 使用`static_assert`检查编译时已知的输入形状等条件，使用`device_assert`检查核函数执行时读取的标量值。
- 查看Tensor或矢量寄存器：分别使用`dump_tensor`和`dump_reg`。
- 在流水图中定位Kernel内部阶段：使用`profile.trace_start`和`profile.trace_end`标记起点和终点。
- 在流水图中标记Kernel内部关键时间点：使用`profile.mark`插入单点打点。
- 比较同一核执行到两处代码时的周期计数：使用`print_time_stamp`。
- 设置性能报告中的核函数名称、任务类型和参数信息：通过核函数装饰器的`profile`参数传入`ProfileSpec`。

## API索引

| 接口 | 说明 |
| --- | --- |
| [print](./print.md) | 按上下文分派Python、Host、Kernel格式化打印，并兼容原有采集模式。 |
| [static_assert](./static_assert.md) | 编译时检查常量条件，汇总不满足条件的断言。 |
| [device_assert](./device_assert.md) | 核函数执行时检查标量条件，条件不成立时输出断言日志。 |
| [log通用日志接口](./log/log.md) | 分级诊断日志、ACLNN错误上报和输出配置。 |
| [log错误码接口](./log/error_message.md) | 38种统一格式错误日志。 |
| [dump_tensor](./dump_tensor.md) | 将GM或支持的片上存储区间写入CANN调试流。 |
| [dump_reg](./dump_reg.md) | 打印SIMD VF中的一个矢量寄存器。 |
| [print_time_stamp](./print_time_stamp.md) | 记录设备周期和PC，并识别执行打点的核。 |
| [profile.trace_start / profile.trace_end](./profile_trace.md) | 标记命名区间的起点和终点，在流水图中定位Kernel内部阶段。 |
| [profile.mark](./profile_mark.md) | 标记单点事件，在流水图中定位Kernel内部关键执行节点。 |
| [flush_aic_error_debug](./flush-aic-error-debug.md) | 等待已捕获的AIC/AIV异常报告处理完成。 |
| [ProfileSpec](./profiling.md) | 配置性能分析中的Kernel名称、类型和参数信息。 |
