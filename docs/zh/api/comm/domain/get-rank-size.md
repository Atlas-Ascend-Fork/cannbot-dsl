# CommHandle.get_rank_size

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持（试验）

## 功能说明

查询通信域内的Rank总数，包括本端。

## 函数原型

```python
cbd.comm.CommHandle.get_rank_size(self) -> int
```

## 参数说明

无参数。

## 返回值说明

返回通信域内的Rank数量。

## 约束说明

> [!CAUTION]注意
> 该接口在后续版本可能存在变更，暂不支持应用于生产环境。

在Host上通过[get_comm_by_name](./get-comm-by-name.md)返回的通信域句柄调用，调用时通信域须有效。创建连接时可以只指定部分对端，连接的对端数量由`peers`决定。

## 调用示例

根据通信域大小生成除本端外的对端列表。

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
    size = domain.get_rank_size()
    peers = [r for r in range(size) if r != rank]
    print(rank, size, peers)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
```

**预期结果**

Rank 0输出`0 2 [1]`，Rank 1输出`1 2 [0]`。
