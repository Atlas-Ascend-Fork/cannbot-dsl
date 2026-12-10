# CANNBOTDSL_LOG_TO_CONSOLE

## 功能描述

控制是否将框架侧日志输出到终端，适用于本地调试和查看编译、工具链调用、缓存等过程中的日志。

- **类型：** 布尔开关（通过字符串解析）。
- **默认行为：** 不启用终端日志输出。

## 取值说明

| 设置值 | 实际行为 |
| --- | --- |
| 未设置（默认）、`0` | 不通过此开关启用终端日志输出。 |
| `1` | 启用终端日志输出。 |

## 配置示例

以下命令使用 Linux Bash，开启终端日志并显示 DEBUG 及以上等级的框架日志。

```bash
export CANNBOTDSL_LOG_TO_CONSOLE=1
export CANNBOTDSL_LOG_LEVEL=10
python your_script.py
```

## 使用约束

- 输出等级由 [`CANNBOTDSL_LOG_LEVEL`](./CANNBOTDSL_LOG_LEVEL.md) 控制，默认只输出 WARNING 及以上等级。
- 可以与 [`CANNBOTDSL_LOG_TO_FILE`](./CANNBOTDSL_LOG_TO_FILE.md) 同时开启，同一条日志可同时输出到终端和文件。
- `CANNBOTDSL_CACHE_TRACE=1` 且未开启终端或文件输出时，框架会自动开启终端输出。此时即使本变量为 `0`，仍会输出缓存跟踪日志。
- 本变量不控制算子设备侧打印或底层 CANN Runtime 日志。

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持
