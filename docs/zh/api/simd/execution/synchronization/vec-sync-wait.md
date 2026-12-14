# vec_sync_wait

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

与 [vec_sync_notify](./vec-sync-notify.md) 配对使用，实现同一 AIV 内的多流水同步。目的流水等待对应的硬件标志位变为 1，然后将其清零并继续执行后续指令。

## 函数原型

```python
cbd.ops.sync.vec_sync_wait(src_pipe: PIPE, dst_pipe: PIPE, event_id: int) -> None
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `src_pipe` | 输入 | 设置标志位的源流水，使用编译期确定的 [PIPE](../../data-structures/pipeline.md) 值 |
| `dst_pipe` | 输入 | 等待标志位变为 1 的目的流水，使用编译期确定的 `PIPE` 值 |
| `event_id` | 输入 | 同步事件 ID，使用编译期确定的整数。本例使用 0 |

## 返回值说明

无返回值。

## 约束说明

- 在源流水的读写指令之后调用 `vec_sync_notify`，在目的流水依赖该读写结果的指令之前调用 `vec_sync_wait`。
- 两次调用的 `src_pipe`、`dst_pipe` 和 `event_id` 必须相同。
- 同一对流水上，前一次 `vec_sync_wait` 清除标志位后才能复用该同步事件 ID。

## 调用示例

同一 AIV 先把输入 `x` 复制到 GM 工作区 `workspace`，再从该工作区读回并写入 `out`。在读回 `workspace` 前调用 `vec_sync_wait`，使 MTE2 等待 MTE3 完成写入。

```python
import torch
import torch_npu
import cannbotdsl as cbd


@cbd.kernel
def copy_via_gm(x: cbd.Tensor, workspace: cbd.Tensor, out: cbd.Tensor):
    layout = cbd.make_layout((64,))
    send = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.float32, layout)
    recv = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.float32, layout)

    # MTE2 写入 send 后，框架自动保证 MTE3 可以读取它。
    cbd.mem_copy(send, x)
    # MTE3 将数据写入 GM 工作区。
    cbd.mem_copy(workspace, send)

    # MTE3 写回完成后设置标志位，MTE2 检测到标志位后再读回。
    cbd.ops.sync.vec_sync_notify(cbd.PIPE.MTE3, cbd.PIPE.MTE2, event_id=0)
    cbd.ops.sync.vec_sync_wait(cbd.PIPE.MTE3, cbd.PIPE.MTE2, event_id=0)

    # MTE2 从同一 GM 地址读回数据。
    cbd.mem_copy(recv, workspace)
    cbd.mem_copy(out, recv)


@cbd.host
def run(x, workspace, out):
    copy_via_gm[1](x, workspace, out)


def main():
    x = torch.arange(64, device="npu", dtype=torch.float32)
    workspace = torch.empty_like(x)
    out = torch.empty_like(x)
    run(x, workspace, out)
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu(), x.cpu())
    print("vec_sync_wait example passed")


if __name__ == "__main__":
    main()
```

**预期结果**

```text
vec_sync_wait example passed
```
