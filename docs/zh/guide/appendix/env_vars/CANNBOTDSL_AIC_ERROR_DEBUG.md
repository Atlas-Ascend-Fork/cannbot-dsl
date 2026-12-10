# CANNBOTDSL_AIC_ERROR_DEBUG

## 功能描述

控制编译产物是否包含 AIC/AIV 异常源码定位所需的调试信息，适用于设备异常后根据 PC 定位生成的 AscendC 代码，并关联原始 Python DSL 语句。

- **类型：** 整数。
- **默认行为：** 生成轻量产物。

## 取值说明

| 设置值 | 实际行为 |
| --- | --- |
| 未设置（默认）、`0` | 不启用编译调试信息。仍保留诊断 ID、kernel 名称和参数布局，异常后仍可保存二进制、参数和寄存器。 |
| `1` | 启用行号信息及源码嵌入，为异常报告提供源码定位依据。 |

## 配置示例

以下命令使用 Linux Bash，在构建算子包或在线编译前设置。

```bash
export CANNBOTDSL_AIC_ERROR_DEBUG=1
export CANNBOTDSL_AIC_ERROR_DEBUG_DIR="$PWD/aic-reports"
python your_compile_or_jit_script.py
```

## 使用约束

- 必须在编译前设置，运行时开启不能为已有产物补充行号或源码信息，需要重新编译。
- 该选项参与 JIT 内存缓存、磁盘缓存和 AOT 产物的匹配，开启和关闭时使用不同配置的产物。
- 异常报告根目录由 [`CANNBOTDSL_AIC_ERROR_DEBUG_DIR`](CANNBOTDSL_AIC_ERROR_DEBUG_DIR.md) 指定，默认 `.dump/aic_error`。
- 源码定位依赖匹配的设备二进制、有效映射及 CANN 符号化工具。
- 开启后会增加产物及内存中保留的源码信息，不采集运行时 Python 调用栈。

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持
