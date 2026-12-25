# 句柄列表

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持（试验）

## 功能说明

Host可以把[get_peers](../connection/get-peers.md)或[get_jettys](../connection/get-jettys.md)返回的Python列表传给算子。使用以下类型标注Host入口和核函数参数。

| 列表元素 | 运行时确定长度 | 编译时确定长度 |
| --- | --- | --- |
| [UbMemPeerHandle](./ub-mem-peer.md) | `cbd.comm.UbMemPeerList` | `cbd.comm.StaticUbMemPeerList` |
| [UrmaPeerHandle](./urma-peer.md) | `cbd.comm.UrmaPeerList` | `cbd.comm.StaticUrmaPeerList` |
| [JettyHandle](./jetty.md) | `cbd.comm.JettyList` | `cbd.comm.StaticJettyList` |

## 使用方法

在核函数中用`peers.length`读取列表长度，用`peers[i]`取得下标为`i`的句柄。使用`Static`开头的类型时，列表长度在编译时确定，可用于编译期计算。

## 约束说明

> [!CAUTION]注意
> 该接口在后续版本可能存在变更，暂不支持应用于生产环境。

- 表中的类型仅用于参数标注。调用Host入口时传入实际列表。
- 仅在核函数内按下标访问列表。下标须在`[0, length)`范围内，不能使用负下标。
- 句柄引用的连接须保持有效，直至所有使用该列表的核函数执行完成。

## 调用示例

传入对端句柄列表，查询第一个对端注册的内存大小。两端须有可用的`UB_MEM`链路。

单机双卡，每个进程使用一张卡。以`demo.py`为脚本名，执行`torchrun --standalone --nproc-per-node=2 demo.py`。

```python
# 试验特性：通信接口仅供试用和评估，后续版本可能变更或移除。
import os

import torch
import torch.distributed as dist
import torch_npu
import cannbotdsl as cbd


@cbd.kernel
def query_kernel(peers: cbd.comm.UbMemPeerList, out: cbd.Tensor):
    out[0] = peers[0].get_memory_size(0)


@cbd.host
def run(peers: cbd.comm.UbMemPeerList, out: cbd.Tensor):
    query_kernel[1](peers, out)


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
        memories=[memory], tag="query_list",
    )
    out = torch.empty(1, dtype=torch.uint64, device="npu")
    run(conn.get_peers(), out)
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

两端均输出`[4096]`，单位为字节。
