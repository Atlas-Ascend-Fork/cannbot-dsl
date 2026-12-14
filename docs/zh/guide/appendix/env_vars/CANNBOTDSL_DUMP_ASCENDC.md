# CANNBOTDSL_DUMP_ASCENDC

## 功能描述

在编译算子时保存生成的源码，可按算子和输入规格查看对应的 Ascend C 代码。

| 产物 | 保存内容与位置 |
| --- | --- |
| Ascend C 源码 | `<dump-dir>/<入口函数名>.asc` 保存最近一次生成的源码。`asc/<算子>/<变体>/kernel.asc` 按算子和变体归档，配套生成 `metadata.json`。 |
| 独立 Host 源码 | 源码导出流程生成独立 Host 源码时，在对应变体目录保存 `host.cpp`。 |
| AICPU 源码 | AICPU 编译路径保存 `<符号名>.aicpu.cpp`。 |

`<dump-dir>` 由 [`CANNBOTDSL_DUMP_DIR`](CANNBOTDSL_DUMP_DIR.md) 指定，默认是当前工作目录下的 `.dump`。

- **类型：** 布尔开关（通过字符串解析）。
- **默认行为：** 关闭源码归档。

## 取值说明

| 设置值 | 实际行为 |
| --- | --- |
| 未设置（默认）、`0` | 关闭。 |
| `1` | 开启。 |

## 配置示例

在构建算子包或在线编译前开启源码归档。

```bash
export CANNBOTDSL_DUMP_ASCENDC=1
export CANNBOTDSL_DUMP_DIR="$PWD/operator-dump"
python your_compile_or_jit_script.py
```

## 使用约束

- 加载已有二进制不会补充生成源码，需要完整源码时，应在构建阶段开启后重新编译。
- 归档本次生成的源码后，若已有匹配的二进制缓存，可跳过毕昇编译和链接。
- 根目录的 `<入口函数名>.asc` 可能被同名入口或后续变体覆盖，保存多个变体时应使用 `asc/` 归档。

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持
