# CANNBOTDSL_DUMP_ASCENDC

## 功能描述

控制普通源码归档、执行前输入 Tensor 快照和 tiling 信息采集，适用于检查代码生成、比较不同 shape/dtype 的编译结果，以及保存输入和启动参数辅助复现问题。

| 产物 | 保存内容与位置 |
| --- | --- |
| AscendC 源码 | &bull;`<dump-dir>/<入口函数名>.asc` 保存最近一次源码。<br>&bull; `asc/<算子>/<变体>/kernel.asc` 按算子和变体归档，配套 `metadata.json`。 |
| 独立 Host 源码 | 源码导出流程生成独立 Host 源码时，在对应变体目录保存 `host.cpp`。 |
| AICPU 源码 | AICPU 编译路径保存 `<符号名>.aicpu.cpp`。 |
| 输入 Tensor | 调用前在 `inputs/` 下保存 `.pt` 和元数据。 |
| Tiling 信息 | 在 `tiling/` 下保存 JSON 和同名 TXT 摘要，记录分块、尾块、分核、缓冲规划、参数和启动配置等信息。 |

`<dump-dir>` 由 [`CANNBOTDSL_DUMP_DIR`](CANNBOTDSL_DUMP_DIR.md) 指定，默认是当前工作目录下的 `.dump`。

- **类型：** 布尔开关（通过字符串解析）。
- **默认行为：** 关闭普通源码归档、输入快照和 tiling 采集。

## 取值说明

| 设置值 | 实际行为 |
| --- | --- |
| 未设置（默认）、`0` | 关闭。 |
| `1` | 开启。 |

## 配置示例

以下命令使用 Linux Bash。在构建或在线编译前开启，之后调用算子时采集输入和 tiling。

```bash
export CANNBOTDSL_DUMP_ASCENDC=1
export CANNBOTDSL_DUMP_DIR="$PWD/operator-dump"
python your_compile_or_jit_script.py
```

## 使用约束

- 加载已有二进制不会补充生成源码，需要完整源码时，应在构建阶段开启后重新编译。
- 根目录的 `<入口函数名>.asc` 可能被同名入口或后续变体覆盖，保存多个变体时应使用 `asc/` 归档。
- 编译时开启才会采集并嵌入 `kernel_tiling`，运行时的输入快照、tiling 写文件配置在 callable 创建或加载时读取。切换配置后需重新创建或加载对象，旧产物缺少诊断入口时需重新编译。
- 输入快照会进行设备到 CPU 的阻塞复制，tiling 会在提交前落盘，会增加运行开销，建议仅排障时开启。

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持
