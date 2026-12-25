# JettyHandle

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持（试验）

## 功能说明

核函数通过`cbd.comm.JettyHandle`查询本端发送队列（SQ）和完成队列（CQ）。下表中的`jetty`由`UrmaConnection.get_jetty(jetty_idx)`取得。

| 调用方式 | 返回值 | 说明 |
| --- | --- | --- |
| `jetty.get_sq_base_addr()` | `uint64` | SQ起始地址。 |
| `jetty.get_cq_base_addr()` | `uint64` | CQ起始地址。 |
| `jetty.get_sq_doorbell_addr()` | `uint64` | SQ的门铃地址。 |
| `jetty.get_cq_doorbell_addr()` | `uint64` | CQ的门铃地址。 |
| `jetty.get_sq_depth()` | `uint32` | SQ深度。 |
| `jetty.get_cq_depth()` | `uint32` | CQ深度。 |
| `jetty.get_wqe_bb_size()` | `uint32` | 工作队列元素（WQE）的基本块大小，单位为字节。 |
| `jetty.get_cqe_size()` | `uint32` | 完成队列元素（CQE）的大小，单位为字节。 |
| `jetty.get_sq_head_ptr()` | GM指针 | 指向SQ头指针值，元素类型为`uint64`。 |
| `jetty.get_sq_tail_ptr()` | GM指针 | 指向SQ尾指针值，元素类型为`uint32`。 |
| `jetty.get_cq_tail_ptr()` | GM指针 | 指向CQ尾指针值，元素类型为`uint32`。 |

队列的起始地址和门铃地址以整数表示。带`_ptr`后缀的接口返回保存队列位置的GM指针。

## 约束说明

> [!CAUTION]注意
> 该接口在后续版本可能存在变更，暂不支持应用于生产环境。

这些方法只查询队列信息。提交请求、等待完成和更新队列位置由算子负责。连接须在使用Jetty期间保持有效。

## 调用示例

申请一个Jetty，在核函数中查询两条队列的深度。两端须有可用的`UB_CTP`链路。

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
    jetty = conn.get_jetty(0)
    out[0] = cbd.dtypes.uint64(jetty.get_sq_depth())
    out[1] = cbd.dtypes.uint64(jetty.get_cq_depth())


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
        memories=[memory], tag="query_jetty",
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

每端分别输出发送队列和完成队列的深度。具体数值由实际分配的资源决定。
