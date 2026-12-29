# CANNBOTDSL_LINE_INFO

## 功能描述

控制编译器生成Ascend C源码时是否写入`#line`指令。排查Bisheng编译错误时，默认可直接从报错位置找到Python文件和行号。需要核对生成的指令时，可关闭此开关并查看[Ascend C源码归档](../../programming/debugging/ascendc-dump.md)。

- **类型**：整数。
- **默认行为**：开启。未设置或设置为空串时按`1`处理。

## 取值说明

| 设置值 | 实际行为 |
| --- | --- |
| `1`（默认值） | 对有唯一Python来源的语句写入`#line`，无来源的区域使用生成的asc文件名和物理行号。 |
| `0` | 不写入`#line`。 |

## 配置示例

在Linux Bash中执行以下命令，将`run_operator.py`替换为自己的编译脚本。

```bash
export CANNBOTDSL_LINE_INFO=1
python run_operator.py
```

如需查看同一问题在生成代码中的位置，可在新进程中关闭映射并重新编译。

```bash
export CANNBOTDSL_LINE_INFO=0
export CANNBOTDSL_DUMP_ASCENDC=1
export CANNBOTDSL_DUMP_DIR="$PWD/asc-dump"
python run_operator.py
```

按本次报错的行号查看对应变体的`kernel.asc`。两次编译的物理行号可能不同。

## 使用约束

- 通过[CANNBOTDSL_REUSE_ASCENDC](CANNBOTDSL_REUSE_ASCENDC.md)复用的已有文件不会自动增删行号指令。

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持
