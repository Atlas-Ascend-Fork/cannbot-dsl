# range_start

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

在Python代码中开始一个命名区间，采集区间内DSL算子编译和Host下发各阶段的耗时。将返回的区间标识传给[range_end](./range_end.md)，即可把结果保存为Chrome Trace文件。

如需自动采集整个进程中的DSL调用，可在启动Python前设置[CANNBOTDSL_JIT_TIME_PROFILING](../../../guide/appendix/env_vars/CANNBOTDSL_JIT_TIME_PROFILING.md)。

## 函数原型

```python
profiler.range_start(name: str, *, output: str | os.PathLike[str] | None = None) -> object
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `name` | 输入 | 时间线上显示的区间名称。必须是字符串，至少包含一个非空白字符。 |
| `output` | 输入 | 可选，仅支持关键字传参。指定可写的JSON文件路径，支持字符串和路径对象。默认为`None`，在当前工作目录生成文件，例如`cannbotdsl_trace_20261130103045001.json`。多次指定同一文件可追加区间，已有文件须为兼容的框架采集结果。 |

## 返回值说明

返回本次采集的区间标识。调用方保存该对象，结束时原样传给`cbd.profiler.range_end`。

## 约束说明

- 同一执行上下文中的采集区间不能嵌套。结束当前区间后，才能开始下一个区间。
- 主线程的区间不会自动采集工作线程中的调用。需要并行采集时，请在各工作线程内分别配对调用`range_start`和`range_end`。
- 开启自动采集后，若其他线程中参与自动采集的DSL调用尚未返回，`range_start`会抛出`CANNBotRuntimeError`（`EZ6201`）。切换方法见[多线程采集](../../../guide/appendix/env_vars/CANNBOTDSL_JIT_TIME_PROFILING.md#多线程采集)。

## 调用示例

以下[完整示例](./range_end.md#调用示例)用两个接口采集一次算子调用。将设备同步放在区间外，可单独观察编译和Host下发的耗时。

<!--@include: ./range_end.md#range-example-->

文件生成后，按[查看Chrome Trace](./range_end.md#查看chrome-trace)打开时间线。
