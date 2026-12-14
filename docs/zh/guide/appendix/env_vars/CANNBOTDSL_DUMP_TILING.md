# CANNBOTDSL_DUMP_TILING

## 功能描述

控制 Tiling 信息的采集。编译时开启会将分块描述保存到算子库中。运行时开启会在核函数提交前写入 JSON 和同名 TXT 摘要，供查看本次调用的分块、分核和启动参数。

## 取值说明

| 设置值 | 实际行为 |
| --- | --- |
| 未设置（默认）、`0` | 编译时省略分块描述，运行时关闭 Tiling 结果导出。 |
| `1` | 编译时保存分块描述，运行时采集每次提交的 Tiling 结果。 |

## 配置示例

以下示例在同一进程编译并运行算子。若分别构建和部署算子包，在构建环境和运行环境中都设置 `CANNBOTDSL_DUMP_TILING=1`。

```bash
export CANNBOTDSL_DUMP_TILING=1
export CANNBOTDSL_DUMP_DIR="$PWD/operator-dump"
python tiling_demo.py
```

`tiling_demo.py` 的完整示例和结果字段见 [Tiling 结果采集](../../programming/debugging/tiling-dump.md)。结果保存在 [CANNBOTDSL_DUMP_DIR](CANNBOTDSL_DUMP_DIR.md) 指定目录的 `tiling/` 下，默认位置为 `.dump/tiling/`。

## 使用约束

运行时配置在创建或加载可调用程序时读取。若已有产物缺少分块描述但支持采集，仍可查看实际启动参数。要查看完整分块计划，需开启该开关重新编译。

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持
