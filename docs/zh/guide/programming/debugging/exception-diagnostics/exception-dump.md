# 异常Tensor落盘

算子在NPU上执行并触发AIC/AIV异常时，除了通过[AIC/AIV异常诊断](../aic-error-debug.md)定位报错代码外，通常还需要查看异常时刻的实际Tensor数据，或结合CANN配套工具[msaicerr](https://gitcode.com/cann/oam-tools/blob/master/docs/zh/user_guide/msaicerr/README.md)分析故障现场。

使用`torch_npu`初始化NPU环境时，CANNBot-DSL会在AIC/AIV执行异常时自动触发落盘，将当次任务的异常Tensor数据、辅助元信息及设备侧二进制文件保存到CANN异常Dump目录中，无需修改算子代码或额外开启开关。

## 指定落盘目录并复现异常

排查问题时，如需将本次异常产物集中保存到独立目录，可在启动Python进程、初始化NPU之前设置`ASCEND_WORK_PATH`，再运行复现脚本：

```bash
source /path/to/cann/set_env.sh
export ASCEND_WORK_PATH="$PWD/.dump/cann"
mkdir -p "$ASCEND_WORK_PATH"
python your_operator.py
```

- `ASCEND_WORK_PATH`未设置时，默认使用当前工作目录；建议设置为具备读、写、执行权限的绝对路径（目录不存在时会自动创建）。
- 如果环境中已配置优先级更高的CANN采集路径（例如`NPU_COLLECT_PATH`），实际落盘位置以CANN生效的Dump路径为准。

> [!NOTE]说明
> 异常Tensor落盘仅在设备侧发生AIC/AIV执行异常时触发。正常运行、普通Python异常、编译失败或AI CPU异常不会生成异常Tensor文件。

## 查找并核对落盘产物

异常发生后，在CANN生效的Dump目录（未被其他路径配置覆盖时为`<ASCEND_WORK_PATH>/extra-info/data-dump/<device_id>/`）下查看本次生成的三类文件：

```text
<ASCEND_WORK_PATH>/extra-info/data-dump/<device_id>/
  cannbot_dsl_<kernel>_p<pid>.custom.<timestamp>
  cannbot_dsl_<kernel>_p<pid>.json
  cannbot_dsl_<kernel>_<short_id>_host.o
```

同一进程发生多次异常时，`.custom.<timestamp>`和`.json`文件名会追加序号后缀（`_<sequence>`），避免覆盖先前现场。

| 文件 | 排查用途 |
| --- | --- |
| `cannbot_dsl_<kernel>_p<pid>.custom.<timestamp>` | CANN标准异常Tensor二进制文件，直接交给`msaicerr`解析为可读取的`.npy`数据。 |
| `cannbot_dsl_<kernel>_p<pid>.json` | 同次异常的辅助元信息文件，记录保存状态、设备与异常核信息、对应算子标识以及各Tensor的shape、dtype和参数映射关系。 |
| `cannbot_dsl_<kernel>_<short_id>_host.o` | 故障算子的设备侧二进制文件，可用[llvm-symbolizer定位Kernel中的Python调用位置](./llvm-symbolizer.md)，或用`msaicerr`进行反汇编与故障定位。 |

排查时建议先核对同前缀的`.json`文件：

- **确认对应事件**：多进程或多次异常并存时，通过`<kernel>`、`p<pid>`以及`.json`中的设备与核信息确认本次故障文件，并关联同目录下的`*_host.o`。
- **对照参数索引**：导出文件中的输入参数和原地更新参数按`input`索引编号，纯输出参数按`output`索引编号。可结合`.json`中的逐参数描述，将解析出的`input.<idx>`/`output.<idx>`对应回原算子的具体参数。
- **确认导出完整性**：当前支持导出常见的连续ND Tensor（包含`bool`、8/16/32/64位有符号与无符号整数、`float16`、`bfloat16`、`float32`和`float64`）。若某些参数未导出（例如非连续Tensor、空Tensor、维数超过25、未使用的参数，或片上UB/L1缓存数据），`.json`中会记录对应原因，同次任务中的其他有效Tensor仍会正常保存。

## 使用msaicerr解析异常Tensor

找到对应的`.custom.<timestamp>`文件后，使用目标环境CANN安装包附带的`msaicerr`工具进行解析：

```bash
# 运行前将路径替换为实际生成的.custom文件路径与输出目录
dump_file="/absolute/path/extra-info/data-dump/0/cannbot_dsl_copy_p12345.custom.20261207153000"
output_dir="/absolute/path/decoded"

python "${ASCEND_HOME_PATH}/tools/msaicerr/msaicerr.py" \
  -d "$dump_file" \
  -out "$output_dir"
```

部分CANN安装包的`msaicerr.py`位于CANN安装根目录而非`$ASCEND_HOME_PATH`下，请按实际安装路径调整命令。关于`msaicerr`的完整参数与故障分析用法，可参考[msaicerr工具使用指南](https://gitcode.com/cann/oam-tools/blob/master/docs/zh/user_guide/msaicerr/README.md)。

解析完成后，`/absolute/path/decoded`目录下会按输入、输出索引生成对应的`.npy`文件：

```text
cannbot_dsl_<kernel>_p<pid>.custom.<timestamp>.input.0.int32.npy
cannbot_dsl_<kernel>_p<pid>.custom.<timestamp>.output.0.int32.npy
```

随后可在Python中加载这些`.npy`文件，核对shape、dtype以及数据值（例如检查是否存在越界索引、`NaN`/`Inf`或异常填充值）：

```python
import numpy as np

inp = np.load(
    "/absolute/path/decoded/cannbot_dsl_copy_p12345.custom.20261207153000.input.0.int32.npy"
)
print("shape:", inp.shape, "dtype:", inp.dtype)
print("values:", inp)
```

> [!NOTE]说明
> 异常落盘保存的是异常发生时刻可观测到的Tensor数据，部分输出或原地更新缓冲区可能已被修改，不能保证与算子执行前的原始输入完全一致。若需要获取执行前的原始输入用于复现，请使用[输入Tensor导出](../input-tensor-dump.md)。
