# RocePeerHandle

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持（试验）

## 功能说明

核函数通过`cbd.comm.RocePeerHandle`查询RoCE对端的通道。每条通道都可查询发送队列（SQ）、完成队列（CQ）和内存窗口。下表中的`peer`由`RoceConnection.get_peer(peer_idx)`取得，`channel`由`peer.get_channel(index)`取得。

| 调用方式 | 返回值 | 说明 |
| --- | --- | --- |
| `peer.get_rank_id()` | `uint32` | 对端的Rank ID。 |
| `peer.get_channel_count()` | `uint32` | 当前对端的通道数量。 |
| `peer.get_channel(index)` | 通道对象 | 获取指定通道。 |
| `channel.get_raw_handle()` | `uint64` | 通道的原始句柄。 |
| `channel.get_sq_count()` | `uint32` | 发送队列数量。 |
| `channel.get_cq_count()` | `uint32` | 完成队列数量。 |
| `channel.get_memory_count()` | `uint32` | 内存窗口数量。 |
| `channel.get_sq(index)` | 发送队列对象 | 获取指定发送队列。 |
| `channel.get_cq(index)` | 完成队列对象 | 获取指定完成队列。 |
| `channel.get_local_memory(index)` | 本端内存窗口 | 获取指定本端窗口。 |
| `channel.get_remote_memory(index)` | 对端内存窗口 | 获取指定对端窗口。 |

`index`从0开始，须小于对应的通道数、队列数或内存窗口数。

### 队列与内存窗口的属性

| 对象 | 属性 | 含义 |
| --- | --- | --- |
| 发送队列、完成队列 | `base`、`depth`、`stride` | 队列基址、深度和相邻队列元素间的字节间隔 |
| 发送队列、完成队列 | `db_hw_va`、`db_sw_va` | 硬件和软件门铃的虚拟地址，未提供的映射为0 |
| 发送队列 | `qpn` | 队列对编号 |
| 完成队列 | `cqn` | 完成队列编号 |
| 本端和对端内存窗口 | `addr`、`size` | 起始地址和字节数 |
| 本端内存窗口 | `lkey` | 本端内存访问键 |
| 对端内存窗口 | `rkey` | 对端内存访问键 |

## 约束说明

> [!CAUTION]注意
> 该接口在后续版本可能存在变更，暂不支持应用于生产环境。

下标为常量时须在`uint32`范围内，运行时下标须为`cbd.dtypes.uint32`类型。同一对端的通道数由[Roce](../connection/roce.md)指定。各队列和内存窗口须在对应连接有效期间使用。

## 调用示例

在每个对端的第0条通道上，查询发送队列、完成队列和内存窗口的数量。两端须有可用的`ROCE`链路。

两台主机各使用一张NPU卡。两端将`MASTER_ADDR`设为第一台主机的通信地址，分别将`NODE_RANK`设为0和1。以`demo.py`为脚本名，在两端执行以下命令。

```bash
torchrun --nnodes=2 --nproc-per-node=1 --node-rank="$NODE_RANK" --master-addr="$MASTER_ADDR" --master-port=29500 demo.py
```

```python
# 试验特性：通信接口仅供试用和评估，后续版本可能变更或移除。
import os

import torch
import torch.distributed as dist
import torch_npu
import cannbotdsl as cbd


@cbd.kernel
def query_kernel(conn: cbd.comm.RoceConnection, out: cbd.Tensor):
    channel = conn.get_peer(0).get_channel(0)
    out[0] = cbd.dtypes.uint64(channel.get_sq_count())
    out[1] = cbd.dtypes.uint64(channel.get_cq_count())
    out[2] = cbd.dtypes.uint64(channel.get_memory_count())


@cbd.host
def run(conn: cbd.comm.RoceConnection, out: cbd.Tensor):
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
              if cbd.comm.Protocol.ROCE in domain.get_peer_protocols(i, peer)]
    both = [None, None]
    dist.all_gather_object(both, layers)
    common = set(both[0]).intersection(both[1])
    if not common:
        raise RuntimeError("No common ROCE layer")

    buffer = torch.empty(4096, dtype=torch.uint8, device="npu")
    memory = cbd.comm.MemoryDesc(buffer.data_ptr(), buffer.numel() * buffer.element_size())
    conn = domain.connect(
        peers=[peer], layer=min(common), transport=cbd.comm.Roce(),
        memories=[memory], tag="query_roce",
    )
    out = torch.empty(3, dtype=torch.uint64, device="npu")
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

输出三个计数，依次表示发送队列数量、完成队列数量和内存窗口数量。
