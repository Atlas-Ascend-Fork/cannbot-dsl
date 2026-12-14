# CANNBOTDSL_BISHENG_PATH

## 功能描述

指定设备编译器 `bisheng` 可执行文件的路径，优先于 `CANNBOTDSL_BISHENG`。未设置有效路径时，框架继续从 `ASCEND_HOME_PATH` 和 `PATH` 查找。

- **类型：** 字符串（可执行文件路径）。
- **默认行为：** 不覆盖工具链查找路径。

## 取值说明

| 设置值 | 实际行为 |
| --- | --- |
| 未设置、空串 | 使用 `CANNBOTDSL_BISHENG`；两者都未设置时，按 SDK 路径和 `PATH` 查找。 |
| 非空路径 | 优先检查该路径；支持 `~`，相对路径基于当前工作目录解析。文件不存在或不可执行时继续从 SDK 路径和 `PATH` 查找。 |

## 配置示例

以下命令使用 Linux Bash。

```bash
export CANNBOTDSL_BISHENG_PATH=/usr/local/Ascend/ascend-toolkit/latest/bin/bisheng
```

## 使用约束

- 同时设置两个覆盖变量时，本变量优先；本变量路径无效时不会重新尝试 `CANNBOTDSL_BISHENG`。
- 该环境变量在后续版本中可能变更，暂不支持在生产环境中使用。建议通过 `ASCEND_HOME_PATH` 选择 CANN 安装环境，见[工具链与目标架构](../../programming/compilation/compiler-options.md#工具链与目标架构)。

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持
