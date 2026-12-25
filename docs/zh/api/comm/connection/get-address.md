# ConnectHandle.get_address

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持（试验）

## 功能说明

在Host上取得当前连接的设备地址。需要将连接地址作为参数传递时，核函数可用[from_address](../device/from-address.md)访问已有连接。

## 函数原型

```python
cbd.comm.ConnectHandle.get_address(self) -> int
```

## 参数说明

无参数。

## 返回值说明

返回表示设备地址的Python整数。该地址指向连接信息。[MemoryDesc](./memory-desc.md)的`addr`参数指定数据在GM中的起始地址。

## 约束说明

> [!CAUTION]注意
> 该接口在后续版本可能存在变更，暂不支持应用于生产环境。

连接断开后地址失效。若核函数直接接收连接对象，无需调用本接口。

## 调用示例

检查连接地址是否有效，不打印地址值。两端须有可用的`UB_MEM`链路。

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
        memories=[memory], tag="addr_demo",
    )
    print(conn.get_address() != 0)
    # 双方均已完成访问，再分别断开本端连接。
    dist.barrier()
    conn.disconnect()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
```

**预期结果**

每个进程输出`True`。
