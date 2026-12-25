# CommHandle.get_rank_id

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持（试验）

## 功能说明

查询当前进程在通信域中的Rank ID。

## 函数原型

```python
cbd.comm.CommHandle.get_rank_id(self) -> int
```

## 参数说明

无参数。

## 返回值说明

返回本端Rank ID，取值从0到通信域内的Rank数量减1。

## 约束说明

> [!CAUTION]注意
> 该接口在后续版本可能存在变更，暂不支持应用于生产环境。

在Host上通过[get_comm_by_name](./get-comm-by-name.md)返回的通信域句柄调用，调用时通信域须有效。多机部署时，Rank ID和本机设备编号可能不同。

## 调用示例

获取本端编号，确定另一个进程的编号。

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
    rank_id = domain.get_rank_id()
    print(rank_id, 1 - rank_id)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
```

**预期结果**

Rank 0输出`0 1`，Rank 1输出`1 0`。
