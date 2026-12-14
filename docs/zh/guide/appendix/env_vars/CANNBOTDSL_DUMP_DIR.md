# CANNBOTDSL_DUMP_DIR

## 功能描述

指定框架普通 dump 产物的保存根目录，适用于集中保存编译中间产物、比较代码生成结果，以及收集输入和 tiling 信息辅助排障。

本变量只配置保存位置，不开启 dump，需要配合相应功能开关使用。

- **类型：** 字符串（目录路径）。
- **默认行为：** 使用当前进程的工作目录下的 `.dump`。

## 取值说明

| 设置值 | 实际行为 |
| --- | --- |
| 未设置（默认） | 使用当前工作目录下的 `.dump`。 |
| 相对路径，例如 `operator-dump` | 相对于当前工作目录保存。 |
| 绝对路径，例如 `/tmp/cannbotdsl-dump` | 使用指定目录，建议采用此方式并传入明确的绝对路径。 |

## 配置示例

以下示例将三类产物放在同一根目录。按需选择开关，源码归档、输入 Tensor 和 Tiling 结果分别位于 `asc/`、`inputs/` 和 `tiling/` 子目录。

```bash
export CANNBOTDSL_DUMP_DIR="$PWD/operator-dump"
export CANNBOTDSL_DUMP_ASCENDC=1
export CANNBOTDSL_DUMP_INPUTS=1
export CANNBOTDSL_DUMP_TILING=1
```

## 使用约束

- 本变量不控制 CANN 原生 dump 或框架日志文件的位置。

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持
