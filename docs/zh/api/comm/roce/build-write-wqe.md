# roce.build_write_wqe

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持（试验）

## 功能说明

在核函数中构造一条RoCE WRITE请求的工作队列元素（WQE），用于将本端数据写入对端。本接口只生成描述符。调用方负责提交请求和确认传输完成。

## 函数原型

```python
cbd.comm.roce.build_write_wqe(
    sq_depth: int | ScalarValue,
    head: int | ScalarValue,
    src_va: int | ScalarValue,
    lkey: int | ScalarValue,
    dst_va: int | ScalarValue,
    rkey: int | ScalarValue,
    nbytes: int | ScalarValue,
    *,
    fence: bool = True,
    completion: bool = True,
) -> tuple[ScalarValue, ...]
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `sq_depth` | 输入 | 发送队列深度，须为2的整数次幂，且不小于2。 |
| `head` | 输入 | 本次请求在发送队列中的生产者索引。 |
| `src_va` | 输入 | 本端源地址。 |
| `lkey` | 输入 | 本端内存窗口的访问键。 |
| `dst_va` | 输入 | 对端目的地址。 |
| `rkey` | 输入 | 对端内存窗口的访问键。 |
| `nbytes` | 输入 | 请求写入的字节数，取值范围为`[0, 2**31)`。 |
| `fence` | 输入 | 是否设置请求的Fence标志，编译期布尔值，默认为`True`。 |
| `completion` | 输入 | 是否请求完成通知，编译期布尔值，默认为`True`。 |

## 返回值说明

返回包含8个`uint64`值的元组，按字节偏移从小到大排列，共64字节。

## 约束说明

> [!CAUTION]注意
> 该接口在后续版本可能存在变更，暂不支持应用于生产环境。

- 适用于Hi1825的单个分散聚集元素（SGE）格式。
- 本端和对端的地址、访问键分别取自对应的通道内存窗口。读写范围均不得超出各自窗口。字段说明见[队列与内存窗口的属性](../device/roce-peer.md#队列与内存窗口的属性)。
- `head`按发送队列的实际进度传入。`completion=True`只设置请求标志，调用本接口不会等待传输完成。

## 调用示例

从首条通道的两个内存窗口取得参数，构造一条64字节的写入请求。示例只检查描述符，不向发送队列提交请求。两端须有可用的`ROCE`链路。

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
    sq = channel.get_sq(0)
    local = channel.get_local_memory(0)
    remote = channel.get_remote_memory(0)
    # 仅演示新队列的第一条请求，生产者索引为 0。
    words = cbd.comm.roce.build_write_wqe(
        sq.depth, 0, local.addr, local.lkey, remote.addr, remote.rkey, 64
    )
    for i in cbd.range_constexpr(8):
        out[i] = words[i]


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
        memories=[memory], tag="encode_write",
    )
    out = torch.empty(8, dtype=torch.uint64, device="npu")
    run(conn, out)
    torch.npu.synchronize()
    print(out.cpu().tolist()[0] != 0)
    # 双方均已完成访问，再分别断开本端连接。
    dist.barrier()
    conn.disconnect()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
```

**预期结果**

每端输出`True`，表示描述符首字非零。此结果仅用于检查构造过程。
