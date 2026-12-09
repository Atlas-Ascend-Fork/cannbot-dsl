# 调试与性能分析

本目录介绍调试输出接口和性能分析配置。

| 接口或配置 | 说明 |
| --- | --- |
| [print](./print.md) | 按上下文分派Python、Host、Kernel格式化打印，并兼容原有采集模式。 |
| [log通用日志接口](./log/log.md) | 分级诊断日志、ACLNN错误上报和输出配置。 |
| [log统一错误模板](./log/error_message.md) | 38种统一格式错误日志。 |
| [dump_tensor](./dump_tensor.md) | 将GM或支持的片上存储区间写入CANN调试流。 |
| [dump_reg](./dump_reg.md) | 打印SIMD VF中的一个矢量寄存器。 |
| [print_time_stamp](./print_time_stamp.md) | 记录设备周期和PC，并识别执行打点的核。 |
| [ProfileSpec](./profiling.md) | 配置核函数在性能报告中的任务名称、逻辑类型和要上报的输入输出Tensor。 |

## 使用说明

- 查看标量、字符串或地址，使用[print](./print.md)。要查看一段Tensor中的元素，使用[dump_tensor](./dump_tensor.md)；要查看SIMD VF中计算得到的矢量寄存器，使用[dump_reg](./dump_reg.md)。
- 比较同一核执行到两处代码时的周期计数，使用[print_time_stamp](./print_time_stamp.md)。通过核函数装饰器的`profile`参数传入[ProfileSpec](./profiling.md)配置对象。
- 记录分级运行日志或按错误码上报问题，见[log使用指南](./log/index.md)。
