# CANNBOTDSL_LOG_FILE

## 功能描述

指定框架侧日志文件的路径，适用于为不同任务分别保存日志，或将日志集中保存到指定目录。仅当 [`CANNBOTDSL_LOG_TO_FILE`](./CANNBOTDSL_LOG_TO_FILE.md) 开启时读取本变量。

- **类型：** 字符串（文件路径）。
- **默认行为：** 使用当前工作目录下的 `cannbotdsl.log`。

## 取值说明

| 设置值 | 实际行为 |
| --- | --- |
| 未设置（默认） | 写入 `cannbotdsl.log`。 |
| 相对路径，例如 `logs/task.log` | 相对于日志初始化时的当前工作目录解析。 |
| 绝对路径，例如 `/tmp/cannbotdsl/task.log` | 写入指定路径。 |
| 空字符串 | 不回退到默认文件名，通常会因路径无效而报错。 |

## 配置示例

以下命令使用 Linux Bash。先创建目录，再指定日志文件。

```bash
mkdir -p /tmp/cannbotdsl
export CANNBOTDSL_LOG_TO_FILE=1
export CANNBOTDSL_LOG_FILE=/tmp/cannbotdsl/task.log
python your_script.py
```

## 使用约束

- 路径应指向可写文件，不能指向目录。
- 日志以追加方式写入，不会覆盖已有内容。
- 本变量不指定算子设备侧日志或底层 CANN Runtime 日志的保存路径。

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持
