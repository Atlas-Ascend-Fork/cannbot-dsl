# event

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

记录EVENT级别的算子日志，可用于标记关键处理步骤。

## 函数原型

```python
cbd.log.event(fmt: str, *args: object, tag: str = "") -> None
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `fmt` | 输入 | 格式字符串，例如`"count=%d"`。 |
| `args` | 输入 | 与格式字符串中的转换项逐一对应的值。 |
| `tag` | 输入 | 可选的日志标签，默认为空字符串。 |

## 返回值说明

无返回值。

## 约束说明

- 运行前将`ASCEND_GLOBAL_EVENT_ENABLE`设为`1`可单独开启EVENT日志，设为`0`时关闭。普通日志级别和输出位置见[日志输出配置](./log-overview.md#日志输出配置)。
- 可在普通Python、Host函数和核函数中使用。在DSL函数中，`fmt`和`tag`须为编译期字符串。记录事件不会等待设备任务完成。

## 调用示例

启动Python前开启EVENT日志和终端输出。

```bash
export ASCEND_GLOBAL_EVENT_ENABLE=1
export ASCEND_LOG_PRINT_TO_STDOUT=1
```

在Python中记录本次处理的元素个数。

```python
import cannbotdsl as cbd

count = 64
cbd.log.event("count=%d", count, tag="copy")
```

日志正文包含`count=64`。
