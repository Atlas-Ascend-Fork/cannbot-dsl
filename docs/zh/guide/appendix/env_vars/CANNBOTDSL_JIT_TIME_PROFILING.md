# CANNBOTDSL_JIT_TIME_PROFILING

## 功能描述

开启后，框架自动采集当前Python进程中DSL算子的编译、缓存处理和Host下发耗时，生成Chrome Trace文件。可在时间线上对比首次编译和后续调用的耗时。

## 取值说明

| 设置值 | 实际行为 |
| --- | --- |
| 未设置（默认）、`0` | 关闭自动采集。 |
| `1` | 开启自动采集。 |

## 配置示例

将[矢量加法示例](../../getting-started/add-simd.md#完整代码)保存为`add_simd.py`，在脚本所在目录执行以下命令。

```bash
CANNBOTDSL_JIT_TIME_PROFILING=1 python add_simd.py
```

进程正常退出后，在当前工作目录查找`cannbotdsl_trace_*.json`。文件名包含日期、时间和序号，例如`cannbotdsl_trace_20261130103045001.json`。

在Chrome地址栏输入`chrome://tracing`，将JSON文件拖入页面。点击时间线上的事件查看耗时和详细信息。

- `cache.process`记录缓存处理耗时。例如，`args.detail`为`lookup.hit.memory`表示命中内存缓存，`lookup.miss`表示未命中缓存。
- `host.submit`记录Host下发耗时，计时到最后一次核函数下发返回为止，不包含设备执行耗时。

## 使用约束

- 框架在导入时读取开关，请在启动Python进程前设置。
- 只需采集指定代码段时，可直接配对调用[range_start](../../../api/utils/diagnostics/range_start.md)和[range_end](../../../api/utils/diagnostics/range_end.md)。
- 同时使用两种方式时，`range_start`会先保存此前的自动采集结果。区间内的调用只记录一次，写入该区间的文件。`range_end`之后的DSL调用继续自动采集。

### 多线程采集

同一进程的所有线程共享自动采集会话。若其他线程中参与自动采集的DSL调用尚未返回，调用`range_start`会报错`EZ6201`。

- **从自动采集切换到手动区间**时，先暂停提交新任务，等待已有DSL调用返回，再调用`range_start`。使用线程池时，可逐个调用`future.result()`等待已提交的任务完成。
- **并行采集多个手动区间**时，请在启动Python前设置`CANNBOTDSL_JIT_TIME_PROFILING=0`，在每个工作线程内分别调用`range_start`和`range_end`。各线程可为`output`指定同一路径，将区间追加到同一份Trace文件。

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持
