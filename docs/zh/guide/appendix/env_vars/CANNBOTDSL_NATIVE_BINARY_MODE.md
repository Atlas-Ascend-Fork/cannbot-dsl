# CANNBOTDSL_NATIVE_BINARY_MODE

## 功能描述

与 [CANNBOTDSL_BINARY_MODE](./CANNBOTDSL_BINARY_MODE.md) 相同。

- **类型：** 字符串（枚举值）。
- **默认行为：** 先查匹配的二进制产物，未找到时允许继续查普通进程、磁盘缓存或执行编译。

## 取值说明

| 设置值 | 实际行为 |
| --- | --- |
| `prefer`（默认值） | 先匹配二进制产物。未找到时继续查普通进程、磁盘缓存，无结果时执行编译。 |
| `require` | 必须匹配到二进制产物。找不到就报错，不查普通进程、磁盘缓存，也不执行编译。 |
| `off` | 跳过匹配二进制产物。直接查普通进程、磁盘缓存，无结果时执行编译。 |

只接受精确的小写，填写表格外非法值报错。

## 配置示例

以下命令使用 Linux Bash。

```bash
export CANNBOTDSL_NATIVE_BINARY_MODE=require
```

## 使用约束

- 同时设置 `CANNBOTDSL_BINARY_MODE` 时，以 `CANNBOTDSL_BINARY_MODE` 的值为准；仅在未设置新变量时读取本变量。
- 该环境变量在后续版本中可能变更，暂不支持在生产环境中使用。建议改用 [CANNBOTDSL_BINARY_MODE](./CANNBOTDSL_BINARY_MODE.md)。

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持
