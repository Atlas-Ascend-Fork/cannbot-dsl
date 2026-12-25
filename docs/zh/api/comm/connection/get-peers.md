# ConnectHandle.get_peers

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持（试验）

## 功能说明

在Host上获取本次连接的对端句柄列表。列表顺序与调用[CommHandle.connect](./connect.md#参数说明)时传入的`peers`顺序一致。

## 函数原型

```python
cbd.comm.ConnectHandle.get_peers(
    self,
) -> list[UbMemPeerHandle] | list[UrmaPeerHandle] | list[RocePeerHandle]
```

## 参数说明

无参数。

## 返回值说明

返回Python列表，元素类型由传输配置决定，分别为`UbMemPeerHandle`、`UrmaPeerHandle`或`RocePeerHandle`。

## 约束说明

> [!CAUTION]注意
> 该接口在后续版本可能存在变更，暂不支持应用于生产环境。

- 仅对有效连接调用。列表下标从0开始。例如，`peers=[2, 0]`时，第0个句柄对应Rank 2。
- Host可以传递句柄。在核函数中调用句柄的字段查询方法。传入整个列表的写法见[句柄列表](../device/handle-lists.md)。

## 调用示例

取得第一个对端句柄，检查其类型。两端须有可用的`UB_MEM`链路。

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
        memories=[memory], tag="peer_demo",
    )
    peers = conn.get_peers()
    print(isinstance(peers[0], cbd.comm.UbMemPeerHandle))
    # 双方均已完成访问，再分别断开本端连接。
    dist.barrier()
    conn.disconnect()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
```

**预期结果**

两个进程均输出`True`。
