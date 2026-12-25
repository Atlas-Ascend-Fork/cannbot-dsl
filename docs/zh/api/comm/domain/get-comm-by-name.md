# get_comm_by_name

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持（试验）

## 功能说明

在Host上按名称获取已初始化的HCCL通信域，返回`cbd.comm.CommHandle`对象。可用该对象查询通信域信息，也可调用[CommHandle.connect](../connection/connect.md)建立连接。

## 函数原型

```python
cbd.comm.get_comm_by_name(name: str) -> cbd.comm.CommHandle
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `name` | 输入 | 已有HCCL通信域的名称。传入非空字符串，不能包含空字符`\0`。 |

## 返回值说明

返回`cbd.comm.CommHandle`。通信域由创建它的应用管理。

## 约束说明

> [!CAUTION]注意
> 该接口在后续版本可能存在变更，暂不支持应用于生产环境。

- 调用前须在当前进程初始化通信域。
- 在所有连接断开前保持通信域有效。销毁通信域后，不能再使用该句柄。

## 调用示例

从PyTorch默认进程组取得HCCL通信域名称，检查通信域中的Rank ID和Rank数量。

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
    assert domain.get_rank_id() == rank
    assert domain.get_rank_size() == dist.get_world_size()
    print(rank, domain.get_rank_size())
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
```

**预期结果**

两个进程分别输出`0 2`和`1 2`，输出顺序可能不同。
