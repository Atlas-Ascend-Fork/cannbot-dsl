# from_address

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持（试验）

## 功能说明

在核函数中通过有效的连接地址访问已建立的连接。Host通过[get_address](../connection/get-address.md)获得该地址。

## 函数原型

```python
from_address(address: ScalarValue) -> UbMemConnection | UrmaConnection | RoceConnection
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `address` | 输入 | 本端有效连接的设备地址，类型为`cbd.dtypes.uint64`。 |

## 返回值说明

返回与连接类型对应的视图。核函数可通过该视图查询对端资源，详见[连接与对端查询](./connection.md)。

| 调用方式 | 返回类型 |
| --- | --- |
| `cbd.comm.UbMemConnection.from_address(address)` | `UbMemConnection` |
| `cbd.comm.UrmaConnection.from_address(address)` | `UrmaConnection` |
| `cbd.comm.RoceConnection.from_address(address)` | `RoceConnection` |

## 约束说明

> [!CAUTION]注意
> 该接口在后续版本可能存在变更，暂不支持应用于生产环境。

- 按原连接的传输方式选择具体连接类型。不能直接调用`ConnectHandle.from_address`。
- 此方法不建立新连接，原连接须保持有效直至核函数完成。

## 调用示例

把本端的连接地址传给核函数，用`UbMemConnection.from_address`取得连接视图并查询对端数量。两端须有可用的`UB_MEM`链路。

单机双卡，每个进程使用一张卡。以`demo.py`为脚本名，执行`torchrun --standalone --nproc-per-node=2 demo.py`。

```python
# 试验特性：通信接口仅供试用和评估，后续版本可能变更或移除。
import os

import torch
import torch.distributed as dist
import torch_npu
import cannbotdsl as cbd


@cbd.kernel
def query_kernel(address: cbd.dtypes.uint64, out: cbd.Tensor):
    conn = cbd.comm.UbMemConnection.from_address(address)
    out[0] = cbd.dtypes.uint64(conn.get_peer_count())


@cbd.host
def run(address: cbd.dtypes.uint64, out: cbd.Tensor):
    query_kernel[1](address, out)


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
        memories=[memory], tag="query_address",
    )
    out = torch.empty(1, dtype=torch.uint64, device="npu")
    run(conn.get_address(), out)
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

每个进程输出`[1]`。
