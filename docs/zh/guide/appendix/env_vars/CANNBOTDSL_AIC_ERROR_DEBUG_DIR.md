# CANNBOTDSL_AIC_ERROR_DEBUG_DIR

## 功能描述

指定保存 AIC/AIV 异常诊断信息的根目录，异常后在根目录下创建 `process-<PID>-<唯一后缀>/`，保存异常事件、寄存器、现场快照、JSON/LOG 报告，以及异常涉及的二进制和可用源码。

- **类型：** 字符串（目录路径）。
- **默认行为：** 使用当前工作目录下的 `.dump/aic_error`。

## 取值说明

| 设置值 | 实际行为 |
| --- | --- |
| 未设置（默认） | 使用 `.dump/aic_error`。 |
| 相对路径，例如 `aic-reports` | 相对于读取配置时的当前工作目录解析。 |
| 绝对路径，例如 `/tmp/cannbotdsl-aic-reports` | 使用指定目录，建议采用此方式并传入明确的绝对路径。 |

## 配置示例

以下命令使用 Linux Bash，指定运行期间的异常报告根目录。

```bash
export CANNBOTDSL_AIC_ERROR_DEBUG_DIR="$PWD/aic-reports"
```

需要增加异常源码定位信息时，还应在编译前设置 [`CANNBOTDSL_AIC_ERROR_DEBUG=1`](CANNBOTDSL_AIC_ERROR_DEBUG.md)，然后重新编译算子。

## 使用约束

- 目录只在收到异常后创建。
- 指定目录不可用时，异常现场保存逻辑会尝试进程专属的系统临时目录，实际路径应结合落盘记录确认。两处均不可写时，无法保证报告完整。
- 本变量不指定 CANN 标准异常 Tensor 文件的保存目录，后者由 CANN 的异常 dump 配置管理。

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持
