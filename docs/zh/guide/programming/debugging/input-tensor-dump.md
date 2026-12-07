# 输入Tensor导出

在算子执行前，将调用方传入的Tensor保存为CPU `.pt`文件，并在`metadata.json`中记录原始shape、dtype和format，用于检查输入和复现精度问题。

[异常输入Tensor保存](aic-error-debug.md#异常输入tensor保存)在异常回调时读取数据；本功能导出调用前的输入数据，不需要先发生AIC / AIV错误。

## 开启方法

使用包含输入Tensor导出能力的CANNBotDSL、PyTorch和TorchNPU环境。输入Tensor导出与Ascend C源码归档、Tiling结果共用开关，默认关闭。在启动编译或运行进程前设置：

```bash
export CANNBOTDSL_DUMP_ASCENDC=1
export CANNBOTDSL_DUMP_DIR="$PWD/operator-dump"
python your_program.py
```

将`your_program.py`替换为实际算子程序。只设置输出目录不会开启输入Tensor导出。配置在可调用对象创建或加载时读取；修改后需重新创建或加载对象，建议重启运行进程。

| 配置 | 说明 |
| --- | --- |
| `CANNBOTDSL_DUMP_ASCENDC` | 设为`1`开启源码归档、输入Tensor导出和Tiling导出；设为`0`或不设置时关闭。 |
| `CANNBOTDSL_DUMP_DIR` | 普通dump根目录，默认当前目录下的`.dump`；输入Tensor导出使用其`inputs/`子目录。 |
| `CANNBOTDSL_DUMP_INPUT_NAMES` | 可选，按Python参数名筛选，多个名称以逗号分隔。 |

`CANNBOTDSL_AIC_ERROR_DEBUG`另行控制编译产物中的设备行号、Ascend C源码快照及可用的Python来源映射，默认关闭。它不控制本功能或默认启用的异常监测，也不会代替`CANNBOTDSL_DUMP_ASCENDC`开启手动归档和输入Tensor导出。配置差异见[AIC异常诊断](aic-error-debug.md#配置方法)。

本功能使用`CANNBOTDSL_DUMP_DIR/inputs/`，属于普通调试输出，默认不写到`.dump/aic_error/`。异常输入另用`CANNBOTDSL_AIC_ERROR_DEBUG_DIR`，两者的创建时机和路径配置见[普通dump与异常诊断目录](ascendc-dump.md#查看本次输入与分块)。

## 保存范围与文件组织

```text
operator-dump/inputs/<入口名>-<算子身份哈希>/
  process-<PID>/
    call-<时间戳>-<唯一后缀>/
      000-x-32x64-float16.pt
      001-y-32x64-float16.pt
      metadata.json
```

不同算子身份、进程及调用分别保存，避免覆盖。`.pt`与metadata使用临时文件加原子替换发布。

- `<入口名>-<算子身份哈希>`标识可调用对象；入口同名时用身份哈希区分。
- `process-<PID>`标识本次运行进程。
- `call-<时间戳>-<唯一后缀>`标识一次调用；时间戳为Unix时间的纳秒值，唯一后缀避免并发覆盖。
- `000-x-32x64-float16.pt`依次包含参数序号、参数名、shape和dtype。完整描述及原始format以同目录的`metadata.json`为准。

默认保存所有传入的Tensor参数，包括TensorList展开后的元素、输出缓冲区和原地更新缓冲区。保存的是调用前数据；输出缓冲区若尚未初始化，导出的数据不代表有效计算结果。

仅保存特定参数时：

```bash
export CANNBOTDSL_DUMP_INPUT_NAMES=x,xs
```

`xs`选择整个TensorList，`xs[1]`只选择该元素。未匹配名称记录在`unmatched_parameters`中并告警。

## 读取数据和元信息

将`directory`替换为实际`call-*`目录：

```python
import json
from pathlib import Path
import torch

directory = Path("/absolute/path/to/call-directory")
metadata = json.loads((directory / "metadata.json").read_text())
for item in metadata["tensors"]:
    print(item["name"], item.get("shape"), item.get("dtype"), item.get("format"))
    if item["status"] == "saved":
        value = torch.load(
            directory / item["file"], map_location="cpu", weights_only=True
        )
        print(value.shape, value.dtype)
    else:
        print(item.get("error"))
```

| 内容 | 阅读方法 |
| --- | --- |
| `shape`、`dtype`、`stride`、`storage_offset`、`device`、`format` | 原始Tensor描述；NPU format记录格式ID及可获取的名称，CPU Tensor记录`torch.layout`。 |
| `saved_stride`、`saved_layout` | 保存后的CPU数据布局，可能不同于原始NPU布局。 |
| Tensor的`status=saved` | 该项数据已保存；其他状态结合`error`判断。 |
| 顶层`status=complete` / `partial` | 前者表示选中Tensor及格式信息均保存成功；后者表示部分数据、格式或参数选择存在问题。 |
| PID、TID、rank、local_rank | 用于区分并发调用与进程，结合算子身份和目录关联。 |

`.pt`保存逻辑数值。NPU私有格式通过独立的detached值转换为ND再复制到CPU，不修改原始Tensor。加载后的CPU Tensor不具有原NPU私有存储布局；复现时按metadata和算子的输入要求重建格式。格式查询失败会记录不可用原因。

## 执行路径与限制

- 仅加载已有算子包也可保存输入；没有重新编译时不会补生成未保留的Ascend C源码。源码归档和每次kernel提交前的Tiling导出分别见[源码归档](ascendc-dump.md)与[Tiling结果](tiling-dump.md)。
- 每次调用包含设备到CPU的阻塞复制和磁盘写入，会增加Host耗时并影响异步流水。测量性能时关闭本功能。
- NPU Graph capture期间不执行CPU复制或同步，记录`partial`元数据和跳过原因。Graph replay不重复执行Python侧导出逻辑；需要导出输入Tensor时，在capture之外执行。
- 当前支持`torch.Tensor`。其他provider、格式查询或文件写入失败会记录原因并告警，保留算子原本的结果或异常。目录不可写时metadata也可能无法落盘，应查看stderr。
- 关闭时不执行本功能的元信息查询、数据复制和文件写入。普通dump与AIC诊断目录独立。
