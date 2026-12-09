# CANNBOTDSL_NPU_ARCH

## 功能描述

指定为哪种目标芯片架构生成设备代码。

- **类型：** 字符串（目标架构名称）。
- **默认行为：** 未设置或空串时，通过 CANN 运行库查询设备架构。未能查询到架构时，使用 <code style="white-space: nowrap">dav-3510</code>。

## 取值说明

| 设置值 | 实际行为 |
| --- | --- |
| 默认行为 | 通过 CANN 运行库查询设备架构；没有查询结果时使用 <code style="white-space: nowrap">dav-3510</code>。 |
| <code style="white-space: nowrap">dav-3510</code> | 为仓库支持的 Ascend 950 目标编译。兼容 `3510`、`dav_3510`、`ascend950`、`ascend950pr`、`ascend950pr-9599`、`ascend950pr_9599`。 |

填写框架不支持的目标，或包含空格等非法字符时，会在调用 bisheng 前报错，不会改用默认目标。建议使用标准名称 <code style="white-space: nowrap">dav-3510</code>，兼容名称不区分大小写。

## 配置示例

以下命令使用 Linux Bash。

```bash
export CANNBOTDSL_NPU_ARCH=dav-3510
```

## 使用约束

- OpKit 构建时，`build(target=...)` 显式指定的目标优先于本环境变量。

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持
