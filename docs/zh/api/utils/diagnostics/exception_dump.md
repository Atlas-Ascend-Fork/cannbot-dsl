# 异常Tensor落盘 {#异常-tensor-落盘}

## 功能说明

运行算子时若发生 AIC/AIV 异常，CANNBot-DSL 会将当次任务可导出的 Tensor 信息交给 CANN，由 CANN 生成 `.custom.<timestamp>` 二进制文件，供配套的 AI Core Error 工具解析。该过程由运行时异常监测触发，业务代码无需主动调用保存接口。

普通 Python 异常、参数类型检查和编译失败不会触发 AIC/AIV 异常回调。使用前请确认所安装的 CANNBot-DSL 版本支持该功能，并已加载兼容的 CANN 运行环境。若运行环境不支持异常 Tensor 落盘，正常算子执行不受影响。

## 配置与启用

本业务通过 `torch_npu` 初始化 CANN，无需额外设置异常 Dump 场景。需要指定产物目录时，在启动 Python、初始化 ACL/NPU **之前**设置路径：

```bash
# 替换为实际 CANN 安装目录下的环境脚本。
source /path/to/cann/set_env.sh
export ASCEND_WORK_PATH="$PWD/.dump/cann"
mkdir -p "$ASCEND_WORK_PATH"
python your_operator.py
```

`your_operator.py`替换为实际算子程序。正常执行不应生成异常Tensor文件，无需为了验证配置而在业务设备上主动制造故障。

| 配置/参数 | 必选/可选 | 未设置时的默认行为 | 有效值与作用 | 异常值或异常情况 |
| --- | --- | --- | --- | --- |
| `ASCEND_WORK_PATH` | 可选，仅在需要指定工作目录时设置 | 无其他路径配置时，CANN 默认使用程序当前执行目录 | 建议使用执行用户有读、写、执行权限的绝对路径；目录不存在时 CANN 会尝试创建 | 路径无效，或执行用户无法创建、写入目录时可能无法落盘 |

`ASCEND_WORK_PATH` 是 CANN 的通用工作目录，也会影响其他组件的文件位置；示例中的 `mkdir -p` 用于提前确认目录权限。实际 Dump 目录以 CANN 返回的路径为准，已有业务配置可能影响目录。它与 [AscendC 源码归档](../../../guide/programming/debugging/ascendc-dump.md)使用的 `CANNBOTDSL_DUMP_DIR` 用途不同。

## Tensor范围 {#tensor-范围}

| 项目 | 支持范围与处理方式 |
| --- | --- |
| 布局和维数 | 连续 ND Tensor，逻辑与物理 shape 一致，rank 为 0～25。 |
| 数据类型 | bool，8/16/32/64 位有符号和无符号整数，float16、bfloat16、float32、float64。 |
| 参数角色 | `input`、`inout`、`unknown` 按 input 保存；纯 `output` 按 output 保存。 <!-- codespell:ignore inout --> |
| 不可导出参数 | unused、非连续、负 stride、空 Tensor、私有格式、未知类型或超维 Tensor 等会被跳过；其他有效 Tensor 仍可能保存。 |
| 片上数据 | 不导出内部 UB/L1 或未登记的 workspace。 |

读写型 Tensor 保存异常时的一份观测值。落盘数据**不保证是执行前输入，也不保证包含完整输出或可以用于复现故障**。

## 输出文件

实际测试中，设备 0 的产物位于 `<ASCEND_WORK_PATH>/extra-info/data-dump/0/`。因此，若按上例设置 `ASCEND_WORK_PATH`，应在下列目录查找，而不是只检查 `<ASCEND_WORK_PATH>` 根目录：

```text
<CANN 返回目录>/  # 示例：<ASCEND_WORK_PATH>/extra-info/data-dump/<device_id>/
  cannbot_dsl_<kernel>_p<pid>.custom.<timestamp>   # 同进程多次异常时追加 _<sequence>
  cannbot_dsl_<kernel>_p<pid>.json                 # 同进程多次异常时追加 _<sequence>
  cannbot_dsl_<kernel>_<short_id>_host.o
```

| 产物 | 用途 |
| --- | --- |
| `cannbot_dsl_<kernel>_p<pid>.custom.<timestamp>` | CANN 异常 Tensor 二进制文件，交给配套工具解析。 |
| `cannbot_dsl_<kernel>_p<pid>.json` | 同次异常的辅助结果，包含保存结果、文件路径、设备与异常核信息及 Tensor 描述；可能因进程退出或目录不可写而未生成。 |
| `cannbot_dsl_<kernel>_<short_id>_host.o` | 故障算子的设备侧二进制文件，由 CANN 异常 Dump 自动落盘，供配套 AI Core Error 工具反汇编与定位。 |

目录和设备编号以实际运行环境为准。同一进程内仅触发一次异常时，`.custom` 和 `.json` 文件名使用 `cannbot_dsl_<kernel>_p<pid>` 前缀；若同一进程触发多次异常，会在进程号后追加 `_<sequence>` 以区分不同事件。文件存在不代表内容已经解析验证；缺少辅助 JSON 也不能单独证明二进制文件保存失败。关联产物时应核对文件名中的算子名称、进程号及辅助 JSON 中的任务信息，避免混用不同故障的文件。

## 解析与验证

使用目标 CANN 安装包附带的 `msaicerr` 解析 `.custom` 文件：

```bash
python "$ASCEND_HOME_PATH/tools/msaicerr/msaicerr.py" \
  -d /absolute/path/extra-info/data-dump/0/cannbot_dsl_<kernel>_p<pid>.custom.<timestamp> \
  -out /absolute/path/decoded
```

部分安装包将工具放在 CANN 根目录，请将入口替换为实际安装路径。解析后核对 Tensor 的 shape、dtype 和数据值。单文件解析成功只验证该文件的解析结果，不能据此判定完整故障材料自动采集、定位和算子复跑均已通过。

## 约束说明

- CANN 接口、驱动或设备故障可能导致数据不可读，不保证所有故障都能生成完整文件。
- 异常时的 Tensor 可能被复用或被其他 stream 修改，不能将落盘内容当作稳定的复跑输入。
- 不同 CANN 环境的实际落盘目录可能不同，请以运行时返回的目录和实际文件为准。

## 相关资料

- [调试与性能分析](./index.md)
- [调试与精度验证](../../../guide/programming/debugging/debugging.md)
- [dump_tensor](./dump_tensor.md)：设备代码主动输出Tensor数据。
- [dump_reg](./dump_reg.md)：设备代码主动输出矢量寄存器。
- [acldumpSaveExceptionInfo 官方文档](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/920beta2/API/runtimeapi/aclcppdevg_03_1289.html)。
