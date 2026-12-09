# CANNBOTDSL_REUSE_ASCENDC

## 功能描述

在编译阶段读取已有的 Ascend C 源码文件，替换本次翻译生成的源码，再交给设备编译器编译。用于修改生成的 ASC 源码后重新编译，定位算子问题。

- **类型：** 字符串（开关值）。
- **默认行为：** 不复用已有源码，使用本次翻译生成的 Ascend C 源码。

## 取值说明

| 设置值 | 实际行为 |
| --- | --- |
| `0`（默认值） | 不复用已有源码。 |
| `1` | 从 `CANNBOTDSL_DUMP_DIR/<函数名>.asc` 读取已有源码，替换本次生成的源码后继续编译。 |

未设置或设置为空串时不复用。当前实现会将 `FALSE` 视为开启；建议使用 `0` 或 `1`。`CANNBOTDSL_DUMP_DIR` 未设置时，默认在当前工作目录的 `.dump` 下查找。

## 配置示例

以下命令使用 Linux Bash。先确认目录中已有与当前编译函数同名的 `.asc` 文件。

```bash
export CANNBOTDSL_DUMP_DIR="$PWD/operator-dump"
export CANNBOTDSL_REUSE_ASCENDC=1
python operator.py
```

## 使用约束

- 不能与 `CANNBOTDSL_DUMP_ASCENDC=1` 同时启用；缺少对应 `.asc` 文件时会报错。
- 复用源码需通过当前编译请求的 Host ABI 和入口校验。开启 Early-Start 时，仅允许复用与本次生成结果一致的源码；如需手动修改 ASC 源码进行调试，需关闭 Early-Start。
- 启用后仍执行前端构建、中间表示变换和 Ascend C 翻译，仅在设备编译前替换源码；调试编译会绕过普通编译缓存。

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持
