# CANNBOTDSL_LOG_TO_FILE

## 功能描述

控制是否将框架侧日志写入文件，适用于需要保留运行记录的排障场景。

- **类型：** 布尔开关（通过字符串解析）。
- **默认行为：** 不启用文件日志输出。

## 取值说明

| 设置值 | 实际行为 |
| --- | --- |
| 未设置（默认）、`0` | 关闭文件日志输出。 |
| `1` | 开启文件日志输出。 |

## 配置示例

以下命令使用 Linux Bash，将 INFO 及以上等级的框架日志追加到指定文件。

```bash
export CANNBOTDSL_LOG_TO_FILE=1
export CANNBOTDSL_LOG_FILE=/tmp/cannbotdsl.log
export CANNBOTDSL_LOG_LEVEL=20
python your_script.py
```

## 使用约束

- 文件路径由 [`CANNBOTDSL_LOG_FILE`](./CANNBOTDSL_LOG_FILE.md) 指定，默认是当前工作目录下的 `cannbotdsl.log`。
- 文件所在目录必须存在且具备写入权限，否则创建文件输出处理器可能导致框架导入失败。
- 输出等级由 [`CANNBOTDSL_LOG_LEVEL`](./CANNBOTDSL_LOG_LEVEL.md) 控制；可以与终端输出同时开启。
- 本变量不控制算子设备侧打印或底层 CANN Runtime 日志。

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持
