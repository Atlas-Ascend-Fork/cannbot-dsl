# CANNBOTDSL_AUTO_BUFFER_SYNC

## 功能描述

控制默认编译流水线中的 Buffer 自动同步。开启时，框架根据同核 Buffer 的跨流水读写补充资源锁和必要的同步依赖。

- **类型：** 字符串（开关值）。
- **默认行为：** 开启 Buffer 自动同步。

## 取值说明

| 设置值 | 实际行为 |
| --- | --- |
| `1`（默认值） | 开启 Buffer 自动同步。 |
| `0` | 关闭 Buffer 自动同步。 |

未设置时开启，设置为空串时关闭。当前实现还兼容其他字符串取值，且区分大小写；建议使用 `0` 或 `1`。

## 配置示例

以下命令使用 Linux Bash。

```bash
export CANNBOTDSL_AUTO_BUFFER_SYNC=0
```

## 使用约束

- 使用 `next_write` 或 `next_read` 显式选择 Buffer 槽位时不能关闭自动同步，否则编译报错。
- 本变量控制默认编译流水线；使用自定义 `CANNBOTDSL_CANNBOTIR_PIPELINE` 时需自行配置对应 Pass。
- 该环境变量在后续版本中可能变更，暂不支持在生产环境中使用。建议保持默认的[缓冲区自动同步](../../programming/model/memory-model.md)。

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持
