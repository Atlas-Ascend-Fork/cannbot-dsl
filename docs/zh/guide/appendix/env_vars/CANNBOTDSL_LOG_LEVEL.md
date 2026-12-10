# CANNBOTDSL_LOG_LEVEL

## 功能描述

设置框架侧 Python 日志的等级阈值，控制输出信息的详细程度。适用于调试时查看编译和缓存细节，或日常运行时仅保留警告、错误。

- **类型：** 整数。
- **默认行为：** 使用 WARNING 等级（`30`）。

## 取值说明

| 设置值 | 实际行为 |
| --- | --- |
| `10`（DEBUG） | 输出调试、信息、警告、错误和严重错误日志。 |
| `20`（INFO） | 输出信息、警告、错误和严重错误日志。 |
| `30`（WARNING，默认值） | 输出警告、错误和严重错误日志。 |
| `40`（ERROR） | 输出错误和严重错误日志。 |
| `50`（CRITICAL） | 仅输出严重错误日志。 |
| 未设置、空字符串或无法转换为整数的字符串 | 使用默认值 `30`。 |

## 配置示例

以下命令使用 Linux Bash，开启终端输出并显示 DEBUG 及以上等级的框架日志。

```bash
export CANNBOTDSL_LOG_TO_CONSOLE=1
export CANNBOTDSL_LOG_LEVEL=10
python your_script.py
```

## 使用约束

- 单独设置本变量不会开启日志输出，应结合 [`CANNBOTDSL_LOG_TO_CONSOLE`](./CANNBOTDSL_LOG_TO_CONSOLE.md) 或 [`CANNBOTDSL_LOG_TO_FILE`](./CANNBOTDSL_LOG_TO_FILE.md) 使用。两者均关闭且未启用缓存跟踪时，框架 logger 等级设置为 `51`，抑制普通框架日志。
- 开启 `CANNBOTDSL_CACHE_TRACE=1` 时，缓存模块单独启用 DEBUG 日志，输出处理器阈值也会相应降低；其他继承框架等级的模块仍使用本变量配置的等级。
- 本变量不控制算子设备侧打印或底层 CANN Runtime 日志等级。

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持
