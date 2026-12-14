# 输入Tensor导出

在算子执行前，将传入的Tensor保存为`.pt`文件，并记录其原始形状、数据类型和存储格式。

## 开启输入Tensor导出

以[快速入门中的矢量加法](../../getting-started/add-simd.md#完整代码)为例。Host入口`run(src0, src1, dst)`接收两个加数和一个输出缓冲区。将示例保存为`add_simd.py`，在安装了CANNBot-DSL、PyTorch和TorchNPU的环境中运行：

```bash
export CANNBOTDSL_DUMP_INPUTS=1
export CANNBOTDSL_DUMP_DIR="$PWD/add-dump"
python add_simd.py
find "$CANNBOTDSL_DUMP_DIR/inputs" -name metadata.json
```

导出默认关闭。可调用程序在创建或加载时读取开关，修改设置后需要重新创建或加载。已有算子包可在加载时直接开启，无需重编。未指定根目录时，结果位于当前目录的`.dump/inputs/`。

## 找到这一调用的文件

导出目录按算子入口、进程和调用分层。选择对应入口和PID，再按`call-<时间戳>-<唯一后缀>`找到目标调用。多进程作业还可用`metadata.json`中的`rank`和`local_rank`核对进程。以下是矢量加法示例中一次调用的目录结构：

```text
inputs/<入口名>-<身份哈希>/process-<PID>/call-<时间戳>-<唯一后缀>/
  000-src0-64-float32.pt
  001-src1-64-float32.pt
  002-dst-64-float32.pt
  metadata.json
```

`metadata.json`中的`tensors`列出各个Tensor的参数名（`name`）和文件名（`file`）。本例用`torch.empty_like`创建输出缓冲区`dst`，因此导出的`dst`文件记录的是算子写入结果前的未初始化数据。

## 在CPU上核对数值

进入上一步找到的`call-*`目录，运行以下代码，读取两个加数并打印各自的前四个元素：

```python
import json
from pathlib import Path

import torch

metadata = json.loads(Path("metadata.json").read_text(encoding="utf-8"))
entries = {item["name"]: item for item in metadata["tensors"]}
for name in ("src0", "src1"):
    item = entries[name]
    if item["status"] == "saved":
        tensor = torch.load(item["file"], map_location="cpu", weights_only=True)
        print(name, list(tensor.shape), tensor.dtype, tensor[:4].tolist())
    else:
        print(name, item.get("error"))
```

两组输入均含64个`float32`元素，一组从0开始，另一组从1开始。对应输出为：

```text
src0 [64] torch.float32 [0.0, 1.0, 2.0, 3.0]
src1 [64] torch.float32 [1.0, 2.0, 3.0, 4.0]
```

复制到CPU后，逻辑数值仍可直接读取。判断原始NPU存储格式时，要看`metadata.json`中的`format`。下图摘自另一次私有格式Tensor的导出记录，展示同一条记录的两种用途。

![一次输入导出中，metadata.json记录原始shape和FRACTAL_NZ格式，.pt保存可在CPU上读取的逻辑数值。](../../figures/input-tensor-readback.svg)

该输入的shape为`[32, 64]`，dtype为`torch.float16`，原始`format.name`为`FRACTAL_NZ`，`format.id`为29。复现依赖私有格式的算子时，需要按原格式重建NPU输入。`stride`和`storage_offset`描述原始Tensor，`saved_stride`和`saved_layout`描述保存后的CPU Tensor。

## 数据缺失或导出影响测量时

- **缺少某个输入。** 如果`metadata.json`的顶层`status`为`partial`，查看相应Tensor的`status`、`error`及`format.status`。如果没有生成元数据文件，检查导出目录的写权限和运行日志。
- **在Graph中运行。** 捕获期间跳过设备到CPU的复制，元数据记录跳过原因。回放不会重新执行Python侧导出逻辑；需要输入值时，在捕获之外执行一次相同调用。
- **测量性能。** 设备到CPU的阻塞复制和文件写入会增加Host耗时。采集完数据后，关闭`CANNBOTDSL_DUMP_INPUTS`并重新创建或加载程序，再进行性能测量。
