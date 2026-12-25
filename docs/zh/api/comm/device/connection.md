# 连接与对端查询

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持（试验）

## 功能说明

Host调用[CommHandle.connect](../connection/connect.md)后，可将连接直接传给核函数。下表中的`conn`为核函数接收的`UbMemConnection`、`UrmaConnection`或`RoceConnection`对象。

| 调用方式 | 返回值 | 说明 |
| --- | --- | --- |
| `conn.get_peer_count()` | `uint32` | 建连时指定的对端数量，不含本端。 |
| `conn.get_peer(peer_idx)` | 对端句柄 | 取得`peers`列表中指定位置的对端。 |
| `conn.get_jetty_count()` | `uint32` | 查询本端Jetty数量。 |
| `conn.get_jetty(jetty_idx)` | [JettyHandle](./jetty.md) | 取得URMA连接中指定的Jetty。 |

`peer_idx`是建连时`peers`列表中的下标，须小于`conn.get_peer_count()`。`jetty_idx`是本端Jetty的下标，须小于`conn.get_jetty_count()`。

对端句柄的类型取决于连接类型，分别为[UbMemPeerHandle](./ub-mem-peer.md)、[UrmaPeerHandle](./urma-peer.md)或[RocePeerHandle](./roce-peer.md)。

## 约束说明

> [!CAUTION]注意
> 该接口在后续版本可能存在变更，暂不支持应用于生产环境。

- 下标从0开始。常量须在`uint32`范围内，运行时下标须为`cbd.dtypes.uint32`类型。
- 只在核函数中调用这些查询方法。仅URMA连接提供可用的Jetty。连接断开后，句柄失效。

## 调用示例

每端只有一个对端，核函数用下标0取得对端，再查询它在通信域中的Rank ID。两端须有可用的`UB_MEM`链路。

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
    out[0] = cbd.dtypes.uint64(conn.get_peer_count())
    peer = conn.get_peer(0)
    out[1] = cbd.dtypes.uint64(peer.get_rank_id())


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

    buffer = torch.empty(4096, dtype=torch.uint8, device="npu")
    memory = cbd.comm.MemoryDesc(buffer.data_ptr(), buffer.numel() * buffer.element_size())
    conn = domain.connect(
        peers=[peer], layer=min(common), transport=cbd.comm.UbMem(),
        memories=[memory], tag="query_peer",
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

Rank 0输出`[1, 1]`，Rank 1输出`[1, 0]`。第一个数是对端数量，第二个数是对端Rank ID。
