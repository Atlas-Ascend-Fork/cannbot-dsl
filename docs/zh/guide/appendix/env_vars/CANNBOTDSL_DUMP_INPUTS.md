# CANNBOTDSL_DUMP_INPUTS

## 功能描述

控制执行前的输入 Tensor 导出。每次调用将传入的 Tensor 保存为 `.pt` 文件，并在同目录的 `metadata.json` 中记录 shape、dtype 和 format。

## 取值说明

| 设置值 | 实际行为 |
| --- | --- |
| 未设置（默认）、`0` | 关闭输入 Tensor 导出。 |
| `1` | 在算子执行前保存本次调用的 Tensor。 |

## 配置示例

在创建或加载可调用程序前设置。已有算子包可直接在加载时开启。

```bash
export CANNBOTDSL_DUMP_INPUTS=1
export CANNBOTDSL_DUMP_DIR="$PWD/operator-dump"
python run_operator.py
```

将 `run_operator.py` 替换为运行算子的脚本。结果保存在 [CANNBOTDSL_DUMP_DIR](CANNBOTDSL_DUMP_DIR.md) 指定目录的 `inputs/` 下，默认位置为 `.dump/inputs/`。

## 使用约束

修改设置后需重新创建或加载可调用程序。设备到 CPU 的复制会增加调用耗时。Graph 捕获时的行为及文件读取方法见[输入 Tensor 导出](../../programming/debugging/input-tensor-dump.md)。

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持
