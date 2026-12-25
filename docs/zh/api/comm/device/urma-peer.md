# UrmaPeerHandle

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持（试验）

## 功能说明

核函数通过`cbd.comm.UrmaPeerHandle`查询URMA对端和已注册内存的信息。下表中的`peer`由`UrmaConnection.get_peer(peer_idx)`取得。

| 调用方式 | 返回值 | 说明 |
| --- | --- | --- |
| `peer.get_rank_id()` | `uint32` | 对端在通信域中的Rank ID。 |
| `peer.get_memory_size(memory_idx)` | `uint64` | 指定内存区的大小，单位为字节。 |
| `peer.get_tp_id()` | `uint32` | 传输通道（TP）的ID。 |
| `peer.get_remote_eid()` | 只读GM指针 | 指向对端的端点标识（EID），元素类型为`uint8`，长度为16字节。 |
| `peer.get_remote_addr(memory_idx)` | `uint64` | 对端内存区的起始地址。 |
| `peer.get_token_id(memory_idx)` | `uint32` | 该内存区的访问令牌ID。 |
| `peer.get_token_value(memory_idx)` | `uint32` | 该内存区的访问令牌值。 |

`memory_idx`是对端建连时传入的`memories`列表中的下标。

## 约束说明

> [!CAUTION]注意
> 该接口在后续版本可能存在变更，暂不支持应用于生产环境。

- 下标从0开始。常量须在`uint32`范围内，运行时下标须为`cbd.dtypes.uint32`类型。
- 地址和访问令牌须对应同一个对端的同一段内存。`get_remote_addr()`返回对端地址，不能作为本端的映射地址直接访问。

## 调用示例

每端注册一段4096字节的内存。核函数查询对端Rank ID和第0段内存的大小。两端须有可用的`UB_CTP`链路。

单机双卡，每个进程使用一张卡。以`demo.py`为脚本名，执行`torchrun --standalone --nproc-per-node=2 demo.py`。

```python
# 试验特性：通信接口仅供试用和评估，后续版本可能变更或移除。
import os

import torch
import torch.distributed as dist
import torch_npu
import cannbotdsl as cbd


@cbd.kernel
def query_kernel(conn: cbd.comm.UrmaConnection, out: cbd.Tensor):
    peer = conn.get_peer(0)
    out[0] = cbd.dtypes.uint64(peer.get_rank_id())
    out[1] = peer.get_memory_size(0)


@cbd.host
def run(conn: cbd.comm.UrmaConnection, out: cbd.Tensor):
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
              if cbd.comm.Protocol.UB_CTP in domain.get_peer_protocols(i, peer)]
    both = [None, None]
    dist.all_gather_object(both, layers)
    common = set(both[0]).intersection(both[1])
    if not common:
        raise RuntimeError("No common UB_CTP layer")

    buffer = torch.empty(4096, dtype=torch.uint8, device="npu")
    memory = cbd.comm.MemoryDesc(buffer.data_ptr(), buffer.numel() * buffer.element_size())
    conn = domain.connect(
        peers=[peer], layer=min(common), transport=cbd.comm.Urma(jetty_count=1),
        memories=[memory], tag="query_urma",
    )
    out = torch.empty(2, dtype=torch.uint64, device="npu")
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

Rank 0输出`[1, 4096]`，Rank 1输出`[0, 4096]`。
