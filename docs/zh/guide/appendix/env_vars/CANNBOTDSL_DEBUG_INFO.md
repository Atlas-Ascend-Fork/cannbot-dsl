# CANNBOTDSL_DEBUG_INFO

## 功能描述

控制是否在设备二进制中补充Python调试信息（DWARF）。当同一辅助函数被多个位置调用时，可用`llvm-symbolizer`从设备指令地址还原Python函数名、行列和编译期内联调用链，区分具体调用位置。

- **类型**：整数。
- **默认行为**：关闭。未设置或设置为空串时按`0`处理。

## 取值说明

| 设置值 | 实际行为 |
| --- | --- |
| `0`（默认值） | 不补充Python内联调用链。若单独开启[CANNBOTDSL_AIC_ERROR_DEBUG](CANNBOTDSL_AIC_ERROR_DEBUG.md)，仍可使用基础设备行表。 |
| `1` | 编译时请求设备行表。对能确定完整、唯一来源的指令补充Python位置和内联调用链，并保留原生位置。 |

## 配置示例

在Linux Bash中执行以下命令，将`run_operator.py`替换为自己的脚本。

```bash
export CANNBOTDSL_DEBUG_INFO=1
python run_operator.py
```

正常编译后即可从保存的程序中提取设备二进制，通过反汇编地址查询Python调用位置。无需触发AIC/AIV异常或开启`CANNBOTDSL_AIC_ERROR_DEBUG`。具体步骤参见[使用llvm-symbolizer定位设备指令对应的Python源码](../../programming/debugging/exception-diagnostics/llvm-symbolizer.md)。

## 使用约束

- 开启后可能增加编译时间和产物大小。

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持
