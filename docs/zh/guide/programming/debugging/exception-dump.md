# 异常Tensor落盘

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

算子执行过程中发生 AIC/AIV 异常时，自动将当次任务的异常 Tensor 数据及关联信息落盘，供配套的 `msaicerr` 工具解析：

- **自动触发**：由运行时异常监测自动触发，无显式 Python 调用接口，业务代码无需主动调用保存函数。
- **落盘内容**：输出 CANN 标准异常 Tensor 文件（`.custom.<timestamp>`）、辅助元数据文件（`.json`）以及故障算子设备侧二进制文件（`*_host.o`）。

## 环境配置

使用 `torch_npu` 初始化 CANN 环境时，默认已启用异常 Dump，无需额外配置场景开关。如需指定产物保存目录，可在启动 Python、初始化 ACL/NPU **之前**配置环境变量：

| 参数名 | 必选/可选 | 默认行为 | 说明 |
| --- | --- | --- | --- |
| `ASCEND_WORK_PATH` | 可选 | 默认使用程序当前执行目录。 | 指定 CANN 工作目录，建议使用有读、写、执行权限的绝对路径；目录不存在时会自动创建。若环境中存在优先级更高的路径配置（如 `NPU_COLLECT_PATH`），实际落盘位置以 CANN 生效的 Dump 路径为准。与[AscendC 源码归档](./ascendc-dump.md)使用的 `CANNBOTDSL_DUMP_DIR` 相互独立。 |

## 数据范围

支持导出的 Tensor 范围如下：

| 项目 | 支持范围 |
| --- | --- |
| 数据类型 | `bool`、`int8`、`uint8`、`int16`、`uint16`、`int32`、`uint32`、`int64`、`uint64`、`float16`、`bfloat16`、`float32`、`float64`。 |
| 布局与维数 | 连续 ND Tensor，rank 为 0～25。 |
| 参数角色 | `input` 和 `inout` 按 input 保存，纯 `output` 按 output 保存。 <!-- codespell:ignore inout --> |

## 输出文件

未被其他路径配置（如优先级更高的 `NPU_COLLECT_PATH`）覆盖时，异常产物默认落盘在 `<ASCEND_WORK_PATH>/extra-info/data-dump/<device_id>/` 目录下（以下为示例路径，实际落盘位置以 CANN 生效的 Dump 路径为准）：

```text
<CANN 生效的 Dump 路径>/  # 示例（未被其他配置覆盖时）：<ASCEND_WORK_PATH>/extra-info/data-dump/<device_id>/
  cannbot_dsl_<kernel>_p<pid>.custom.<timestamp>
  cannbot_dsl_<kernel>_p<pid>.json
  cannbot_dsl_<kernel>_<short_id>_host.o
```

| 产物 | 说明 |
| --- | --- |
| `cannbot_dsl_<kernel>_p<pid>.custom.<timestamp>` | CANN 标准异常 Tensor 二进制文件，可直接传给 `msaicerr` 解析。 |
| `cannbot_dsl_<kernel>_p<pid>.json` | 同次异常的辅助元数据文件，记录保存状态、设备与异常核信息及 Tensor 描述。 |
| `cannbot_dsl_<kernel>_<short_id>_host.o` | 故障算子的设备侧二进制文件，供 `msaicerr` 反汇编与定位。 |

## 约束说明

- 仅在 AIC/AIV 执行异常时触发落盘；普通 Python 异常、编译失败及 AI CPU 异常不会生成异常 Tensor 文件。
- 非连续、负 stride、空 Tensor、超维（rank > 25）及未使用的参数不会导出，同次任务中的其他有效 Tensor 仍正常保存。
- 不导出片上缓存（如 UB/L1 Buffer）数据。
- 落盘数据为异常发生时刻的观测值，不保证为算子执行前原始输入或完整输出，不能直接作为复跑输入。

## 使用示例

### 配置路径并运行算子

```bash
source /path/to/cann/set_env.sh
export ASCEND_WORK_PATH="$PWD/.dump/cann"
mkdir -p "$ASCEND_WORK_PATH"
python your_operator.py
```

### 使用 msaicerr 解析异常 Tensor 文件

```bash
python "$ASCEND_HOME_PATH/tools/msaicerr/msaicerr.py" \
  -d /absolute/path/extra-info/data-dump/0/cannbot_dsl_<kernel>_p<pid>.custom.<timestamp> \
  -out /absolute/path/decoded
```

解析后会在 `/absolute/path/decoded` 下生成对应 Tensor 的 `.npy` 文件，可直接核对 shape、dtype 和数据值：

```text
cannbot_dsl_<kernel>_p<pid>.custom.<timestamp>.input.0.int32.npy
cannbot_dsl_<kernel>_p<pid>.custom.<timestamp>.output.0.int32.npy
```

## 相关文档

- [AIC异常诊断](./aic-error-debug.md)：查看异常报告、源码定位及DSL异常输入快照。
- [调试与性能优化](./README.md)：调试指南总览。
- [dump_tensor](../../../api/utils/diagnostics/dump_tensor.md)：设备代码主动输出 Tensor 数据。
- [dump_reg](../../../api/utils/diagnostics/dump_reg.md)：设备代码主动输出矢量寄存器。
