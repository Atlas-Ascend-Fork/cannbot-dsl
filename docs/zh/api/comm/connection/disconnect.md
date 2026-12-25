# ConnectHandle.disconnect

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持（试验）

## 功能说明

在Host上断开本端连接。应用管理的通信域和数据缓冲区仍由应用负责释放。

## 函数原型

```python
cbd.comm.ConnectHandle.disconnect(self) -> None
```

## 参数说明

无参数。

## 返回值说明

无返回值。成功后[closed](./closed.md)返回`True`，原连接派生的句柄和设备地址失效。

## 约束说明

> [!CAUTION]注意
> 该接口在后续版本可能存在变更，暂不支持应用于生产环境。

- 所有参与方均完成对连接和注册内存的访问后，各端分别调用本接口。`disconnect()`只处理本端资源，不会等待其他Rank。
- 对已断开的连接重复调用本接口不会重复释放资源。失败时按[CommError](./comm-error.md)的说明重试清理。
- UB_MEM和RoCE的内存注册由HCOMM管理。即使本端已断开连接，通信域仍可能引用这些内存。示例保留缓冲区直至通信域销毁。

## 调用示例

建连后查询对端数量，双方都查询完成后再断开连接。两端须有可用的`UB_MEM`链路。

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
        memories=[memory], tag="close_demo",
    )
    print(len(conn.get_peers()))
    # 双方均已完成访问，再分别断开本端连接。
    dist.barrier()
    conn.disconnect()
    print(conn.closed())
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
```

**预期结果**

每个进程先输出`1`，断连后输出`True`。
