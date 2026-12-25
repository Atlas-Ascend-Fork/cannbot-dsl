# CommHandle.get_peer_protocols

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持（试验）

## 功能说明

查询指定网络层级上，从本端到目标Rank的链路协议。

## 函数原型

```python
cbd.comm.CommHandle.get_peer_protocols(self, layer: int, dst_rank: int) -> list[cbd.comm.Protocol]
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `layer` | 输入 | 网络层级ID，取自[get_layers](./get-layers.md)的返回值。 |
| `dst_rank` | 输入 | 通信域内的对端Rank ID，不能是本端Rank ID。 |

## 返回值说明

返回按首次出现顺序去重的`cbd.comm.Protocol`列表。查询成功但没有符合条件的链路时返回`[]`。查询失败时抛出异常。

查询返回的`cbd.comm.Protocol`表示链路协议。调用[CommHandle.connect](../connection/connect.md)时，按下表选择`transport`配置。

| `cbd.comm.Protocol`成员 | 建连时的传输配置 |
| --- | --- |
| `UB_MEM`、`PCIE` | [UbMem](../connection/ub-mem.md)，使用`cbd.comm.UbMemProtocol`指定协议 |
| `UB_CTP`、`UBC_TP`、`UBOE`、`UB_RTP` | [Urma](../connection/urma.md)，使用`cbd.comm.UrmaProtocol`指定协议 |
| `ROCE` | [Roce](../connection/roce.md) |
| `HCCS`、`HCCS_ONLY`、`SIO`、`RESERVED` | 当前无对应的建连配置 |

`UBC_CTP`是`UB_CTP`的别名，`UBG`是`UB_RTP`的别名。

## 约束说明

> [!CAUTION]注意
> 该接口在后续版本可能存在变更，暂不支持应用于生产环境。

- 在Host上通过[get_comm_by_name](./get-comm-by-name.md)返回的有效通信域句柄调用。
- 查询到匹配的链路后，能否建连还取决于通信资源和内存注册情况。

## 调用示例

查询本端到另一端的链路，找出可用于UB_MEM的候选层级。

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
    peer = 1 - rank
    for layer in domain.get_layers():
        protocols = domain.get_peer_protocols(layer, peer)
        print(layer, [p.name for p in protocols], cbd.comm.Protocol.UB_MEM in protocols)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
```

**预期结果**

每行显示层级ID、协议名称列表，以及该层是否有UB_MEM链路。
