# CANNBOTDSL_CACHE_FORMAT_TAG

## 功能描述

为编译缓存键增加用户自定义标记，用于使已有缓存条目不再匹配；不会删除已有缓存文件。

- **类型：** 字符串。
- **默认行为：** 未设置时使用空标记。

## 取值说明

| 设置值 | 实际行为 |
| --- | --- |
| 未设置、空串 | 不增加额外的用户标记。 |
| 任意非空字符串 | 将原始字符串加入编译缓存键；不同标记会使用不同的缓存条目。 |

标记区分大小写，空白字符也会参与缓存键计算。

## 配置示例

以下命令使用 Linux Bash。

```bash
export CANNBOTDSL_CACHE_FORMAT_TAG=debug-v2
```

## 使用约束

- 修改标记只影响后续计算的缓存键，不清理原有缓存条目。
- 该环境变量在后续版本中可能变更，暂不支持在生产环境中使用。需要隔离磁盘缓存时，建议通过 [CANNBOTDSL_CACHE_DIR](./CANNBOTDSL_CACHE_DIR.md) 指定新目录。需要清理已存在的缓存时，见[清理缓存](../../programming/compilation/compilation-cache.md#清理缓存)。

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持
