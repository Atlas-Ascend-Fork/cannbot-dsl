# cube_sync_wait

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

与 [cube_sync_notify](./cube-sync-notify.md) 配对使用，实现同一 AIC 内的多流水同步。目的流水等待对应的硬件标志位变为 1，然后将其清零并继续执行后续指令。

## 函数原型

```python
cbd.ops.sync.cube_sync_wait(src_pipe: PIPE, dst_pipe: PIPE, event_id: int) -> None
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

- 在源流水的读写指令之后调用 `cube_sync_notify`，在目的流水依赖该读写结果的指令之前调用 `cube_sync_wait`。
- 两次调用的 `src_pipe`、`dst_pipe` 和 `event_id` 必须相同。
- 同一对流水上，前一次 `cube_sync_wait` 清除标志位后才能复用该同步事件 ID。

## 调用示例

同一 AIC 连续计算两次矩阵乘法。右矩阵 `b` 是单位矩阵的 2 倍，第一次计算得到 `2 * a`，写入 GM 工作区 `workspace`。第二次从该工作区读回左矩阵，计算得到 `4 * a`。在第二次乘法前调用 `cube_sync_wait`，使 MTE2 等待 FIXPIPE 完成写回。

```python
import torch
import torch_npu
import cannbotdsl as cbd


@cbd.kernel
def multiply(a, b, workspace, out):
    layout = cbd.make_layout((16, 16))
    a_l1 = cbd.Buffer(cbd.MemLoc.L1, a.dtype, layout)
    b_l1 = cbd.Buffer(cbd.MemLoc.L1, b.dtype, layout)
    a_l0 = cbd.Buffer(cbd.MemLoc.L0A, a.dtype, layout)
    b_l0 = cbd.Buffer(cbd.MemLoc.L0B, b.dtype, layout)
    acc = cbd.Buffer(cbd.MemLoc.L0C, cbd.dtypes.float32, layout)

    cbd.mem_copy(a_l1, a)
    cbd.mem_copy(b_l1, b)
    cbd.mem_copy(a_l0, a_l1)
    cbd.mem_copy(b_l0, b_l1.permute(1, 0))
    acc = cbd.matmul(acc, a_l0, b_l0, init=True)
    # FIXPIPE 将第一次乘法的结果写入 GM。
    cbd.mem_copy(workspace, acc.convert(cbd.dtypes.float16))
    cbd.ops.sync.cube_sync_notify(cbd.PIPE.FIXPIPE, cbd.PIPE.MTE2, event_id=0)

    # MTE2 等待同一事件，再从 GM 读回结果作为第二次乘法的左矩阵。
    cbd.ops.sync.cube_sync_wait(cbd.PIPE.FIXPIPE, cbd.PIPE.MTE2, event_id=0)
    cbd.mem_copy(a_l1, workspace)
    cbd.mem_copy(a_l0, a_l1)
    acc = cbd.matmul(acc, a_l0, b_l0, init=True)
    cbd.mem_copy(out, acc)


@cbd.host
def run(a, b, workspace, out):
    multiply[1](a, b, workspace, out)


def main():
    a = torch.arange(256, dtype=torch.float16).reshape(16, 16).npu()
    b = (2 * torch.eye(16, dtype=torch.float16)).npu()
    workspace = torch.empty_like(a)
    out = torch.empty_like(a, dtype=torch.float32)
    run(a, b, workspace, out)
    torch.npu.synchronize()
    torch.testing.assert_close(workspace.cpu(), 2 * a.cpu())
    torch.testing.assert_close(out.cpu(), 4 * a.cpu().float())
    print("cube_sync_wait example passed")


if __name__ == "__main__":
    main()
```

**预期结果**

```text
cube_sync_wait example passed
```
