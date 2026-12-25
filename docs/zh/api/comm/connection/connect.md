# CommHandle.connect

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持（试验）

## 功能说明

在Host上使用已有通信域，与`peers`指定的对端建立连接。各参与方分别提供本端内存，核函数通过返回的连接访问通信资源。

## 函数原型

```python
cbd.comm.CommHandle.connect(
    self,
    *,
    peers: list[int],
    layer: int,
    transport: UbMem | Urma | Roce,
    memories: list[MemoryDesc],
    tag: str,
) -> ConnectHandle
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `peers` | 输入 | 对端Rank ID的非空列表。各ID必须属于当前通信域，不能重复，也不能包含本端。 |
| `layer` | 输入 | 在[get_layers](../domain/get-layers.md)返回的网络层级中，选择支持本次传输协议的层级。 |
| `transport` | 输入 | 传输配置，传入[UbMem](./ub-mem.md)、[Urma](./urma.md)或[Roce](./roce.md)对象。 |
| `memories` | 输入 | 本端的[MemoryDesc](./memory-desc.md)非空列表。各端按约定的顺序提供内存。 |
| `tag` | 输入 | 标识本次连接的非空字符串，不能包含空字符`\0`。同一次建连的各端使用相同的值。 |

## 返回值说明

返回`cbd.comm.ConnectHandle`的具体子类对象。可直接传给核函数，也可在Host上调用[get_peers](./get-peers.md)取得对端句柄列表。

| 传输配置 | 连接类型 | 对端句柄 |
| --- | --- | --- |
| `UbMem` | `UbMemConnection` | [UbMemPeerHandle](../device/ub-mem-peer.md) |
| `Urma` | `UrmaConnection` | [UrmaPeerHandle](../device/urma-peer.md) |
| `Roce` | `RoceConnection` | [RocePeerHandle](../device/roce-peer.md) |

## 约束说明

> [!CAUTION]注意
> 该接口在后续版本可能存在变更，暂不支持应用于生产环境。

- 所有参数均按关键字传入。各端将自己的Rank ID与`peers`合并后，得到的参与者集合必须相同。各端使用一致的层级、协议和传输配置，按相同顺序建立连接。
- 同一进程内须串行调用`connect`和[disconnect](./disconnect.md)。多次建连时，为不同连接指定唯一的`tag`。
- 建连前可用[get_peer_protocols](../domain/get-peer-protocols.md)查询链路。建连失败时按[CommError](./comm-error.md)的说明处理。

## 调用示例

两个进程各注册一段GM。Rank 0的对端列表为`[1]`，Rank 1的对端列表为`[0]`。两端须有可用的`UB_MEM`链路。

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
    # 选择两个方向均可使用的网络层级。
    layers = [i for i in domain.get_layers()
              if cbd.comm.Protocol.UB_MEM in domain.get_peer_protocols(i, peer)]
    both = [None, None]
    dist.all_gather_object(both, layers)
    common = set(both[0]).intersection(both[1])
    if not common:
        raise RuntimeError("No common UB_MEM layer")

    buffer = torch.empty(4096, dtype=torch.uint8, device="npu")
    memory = cbd.comm.MemoryDesc(buffer.data_ptr(), buffer.numel() * buffer.element_size())
    conn = domain.connect(
        peers=[peer], layer=min(common), transport=cbd.comm.UbMem(),
        memories=[memory], tag="connect_demo",
    )
    print(rank, len(conn.get_peers()))
    # 双方均已完成访问，再分别断开本端连接。
    dist.barrier()
    conn.disconnect()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
```

**预期结果**

两个进程分别输出`0 1`和`1 1`，表示各有一个对端。
