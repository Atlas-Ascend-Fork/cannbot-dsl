# UbMemPeerHandle

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持（试验）

## 功能说明

核函数通过`cbd.comm.UbMemPeerHandle`查询对端内存在本端的映射地址。下表中的`peer`由`UbMemConnection.get_peer(peer_idx)`取得，也可由Host通过[get_peers](../connection/get-peers.md)取得后作为核函数参数传入。

| 调用方式 | 返回值 | 说明 |
| --- | --- | --- |
| `peer.get_rank_id()` | `uint32` | 对端在通信域中的Rank ID。 |
| `peer.get_memory_size(memory_idx)` | `uint64` | 指定内存区的大小，单位为字节。 |
| `peer.get_mapped_addr(memory_idx)` | `uint64` | 对端指定内存区在本端的映射起始地址。 |

`memory_idx`是对端建连时传入的`memories`列表中的下标。地址和大小对应对端同一项[MemoryDesc](../connection/memory-desc.md)。查询地址本身不会读写对端数据。

## 约束说明

> [!CAUTION]注意
> 该接口在后续版本可能存在变更，暂不支持应用于生产环境。

- 下标从0开始。常量须在`uint32`范围内，运行时下标须为`cbd.dtypes.uint32`类型。
- 访问范围不得超出对端注册的内存区。读取前须确认对端写入已完成。所有参与方结束访问前，不能断开连接或释放内存。

## 调用示例

Rank 0和Rank 1分别将本端输入填为10和11。两个进程准备好输入后，各自读取对端的第一个元素。两端须有可用的`UB_MEM`链路。

单机双卡，每个进程使用一张卡。以`demo.py`为脚本名，执行`torchrun --standalone --nproc-per-node=2 demo.py`。

```python
# 试验特性：通信接口仅供试用和评估，后续版本可能变更或移除。
import os

import torch
import torch.distributed as dist
import torch_npu
import cannbotdsl as cbd


@cbd.kernel
def query_kernel(conn: cbd.comm.UbMemConnection, out: cbd.Tensor):
    peer = conn.get_peer(0)
    # 取对端注册的第 0 段内存，按 uint32 读取第一个元素。
    addr = peer.get_mapped_addr(0)
    ptr = cbd.tensor.make_pointer(cbd.dtypes.uint32, cbd.dtypes.int64(addr), cbd.MemLoc.GM)
    src = cbd.make_tensor(ptr, cbd.make_layout((1,)))
    out[0] = cbd.dtypes.uint64(cbd.scalar.load_bypass(src.ptr(0)))


@cbd.host
def run(conn: cbd.comm.UbMemConnection, out: cbd.Tensor):
    query_kernel[1](conn, out)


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

    buffer = torch.full((1024,), rank + 10, dtype=torch.int32, device="npu")
    # 两端均完成输入写入后再读对端数据。
    torch.npu.synchronize()
    dist.barrier()
    memory = cbd.comm.MemoryDesc(buffer.data_ptr(), buffer.numel() * buffer.element_size())
    conn = domain.connect(
        peers=[peer], layer=min(common), transport=cbd.comm.UbMem(),
        memories=[memory], tag="read_peer",
    )
    out = torch.empty(1, dtype=torch.uint64, device="npu")
    run(conn, out)
    torch.npu.synchronize()
    print(out.cpu().tolist())
    # 双方均已完成访问，再分别断开本端连接。
    dist.barrier()
    conn.disconnect()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
```

**预期结果**

Rank 0输出`[11]`，Rank 1输出`[10]`。
