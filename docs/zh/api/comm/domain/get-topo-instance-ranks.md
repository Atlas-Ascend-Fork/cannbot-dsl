# CommHandle.get_topo_instance_ranks

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持（试验）

## 功能说明

查询指定网络层级和拓扑实例中的成员。

## 函数原型

```python
cbd.comm.CommHandle.get_topo_instance_ranks(self, layer: int, topo_instance_id: int) -> list[int]
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `layer` | 输入 | 网络层级ID，取自[get_layers](./get-layers.md)的返回值。 |
| `topo_instance_id` | 输入 | 在同一`layer`上调用[get_topo_instance_ids](./get-topo-instance-ids.md)返回的拓扑实例ID。 |

## 返回值说明

返回指定拓扑实例的Rank ID列表。

## 约束说明

> [!CAUTION]注意
> 该接口在后续版本可能存在变更，暂不支持应用于生产环境。

在Host上通过[get_comm_by_name](./get-comm-by-name.md)返回的通信域句柄调用，调用时通信域须有效。

## 调用示例

按层级列出各个拓扑实例的成员。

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
        for instance in domain.get_topo_instance_ids(layer):
            members = domain.get_topo_instance_ranks(layer, instance)
            print(layer, instance, members)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
```

**预期结果**

每行依次为网络层级ID、拓扑实例ID和成员列表。
