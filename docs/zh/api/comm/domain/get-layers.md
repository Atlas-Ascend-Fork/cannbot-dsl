# CommHandle.get_layers

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持（试验）

## 功能说明

查询通信域提供的网络层级ID。选定层级后，可查询该层的网络分组、拓扑实例和对端链路。

## 函数原型

```python
cbd.comm.CommHandle.get_layers(self) -> list[int]
```

## 参数说明

无参数。

## 返回值说明

返回网络层级ID列表。后续查询和建连使用列表中的ID。

## 约束说明

> [!CAUTION]注意
> 该接口在后续版本可能存在变更，暂不支持应用于生产环境。

在Host上通过[get_comm_by_name](./get-comm-by-name.md)返回的通信域句柄调用，调用时通信域须有效。层级ID不一定连续。

## 调用示例

逐个打印本端可查询的网络层级。

单机双卡，每个进程使用一张卡。以`demo.py`为脚本名，执行`torchrun --standalone --nproc-per-node=2 demo.py`。

```python
# 试验特性：通信接口仅供试用和评估，后续版本可能变更或移除。
import os

import torch
import torch.distributed as dist
import torch_npu
import cannbotdsl as cbd


def main():
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("hccl")
    rank = dist.get_rank()
    backend = dist.group.WORLD._get_backend(torch.device("npu"))
    name = backend.get_hccl_comm_name(rank)
    domain = cbd.comm.get_comm_by_name(name)
    for layer in domain.get_layers():
        print(rank, layer)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
```

**预期结果**

每行依次为本端Rank ID和一个网络层级ID。层级数量及编号由实际拓扑决定。
