# CommError

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持（试验）

## 功能说明

`cbd.comm.CommError`是通信运行时异常。调用通信域查询、建连或断连接口失败时，可通过异常属性定位失败的操作。参数类型或取值不合法时，也可能抛出`TypeError`或`ValueError`。

## 异常属性

| 属性 | 说明 |
| --- | --- |
| `stage` | 出错的阶段，例如查询或建连 |
| `peer_rank` | 发生错误的对端Rank ID |
| `sdk_api`、`sdk_code` | 失败的底层接口及错误码 |
| `channel_index`、`window_index` | 出错的通道下标或内存窗口下标 |
| `registered_window_indices` | 已注册的内存窗口下标 |
| `cleanup_connection` | 仍需清理的连接。没有待清理的连接时为`None` |

## 约束说明

> [!CAUTION]注意
> 该接口在后续版本可能存在变更，暂不支持应用于生产环境。

- 可用的异常属性取决于失败阶段。建连失败且资源未完全释放时，`cleanup_connection`仅用于重试[disconnect](./disconnect.md)。
- 断连失败时，`cleanup_connection`指向原连接。保留通信域和相关内存，直到清理成功。不能用待清理的连接继续通信。

## 调用示例

获取通信域时捕获异常。发生错误时保留原始异常，便于调用方继续处理。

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
    try:
        domain = cbd.comm.get_comm_by_name(name)
        print(domain.get_rank_id())
    except cbd.comm.CommError as error:
        print(error.stage, error.sdk_code)
        raise
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
```

**预期结果**

正常时两个进程分别输出`0`和`1`。查询失败时输出失败阶段和错误码，并抛出异常。
