# BlockSync.wait

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

目的核等待 [BlockSync](./block-sync.md) 指定的所有源核通过 [BlockSync.arrive](./block-sync-arrive.md) 发出通知。收到通知后，`pipe` 才能执行后续指令。

## 函数原型

```python
wait(pipe: PIPE) -> None
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `pipe` | 输入 | 等待通知的目的流水，取值为 [PIPE](../../data-structures/pipeline.md) 枚举。 |

`pipe` 指定哪条流水需要等待通知。例如，AIC 要将 AIV 写入 GM 的数据搬入 L1，应在搬入前调用 `wait(cbd.PIPE.MTE2)`，让 MTE2 等待 AIV 写入完成。

下表列出各目的核在所有[同步场景](./block-sync.md#选择同步场景)下支持的全部取值。

| 目的核 | `pipe` 取值 |
| --- | --- |
| AIC | `cbd.PIPE.S`、`cbd.PIPE.M`、`cbd.PIPE.MTE1`、`cbd.PIPE.MTE2`、`cbd.PIPE.FIXPIPE`、`cbd.PIPE.MTE3` |
| AIV | `cbd.PIPE.S`、`cbd.PIPE.V`、`cbd.PIPE.MTE2`、`cbd.PIPE.MTE3` |

在 AIC 上，框架将 `cbd.PIPE.MTE3` 映射为 `cbd.PIPE.FIXPIPE`，建议直接使用 `cbd.PIPE.FIXPIPE`。

## 返回值说明

无返回值。

## 约束说明

- 在核函数的 VF 区域外调用。通知和等待使用相同的 `scenario` 和 `flag_id`。
- 在目的核访问数据之前调用。一次 `wait` 等待当前 `scenario` 指定的所有源核发出本轮通知。如果其中一个源核未发送通知，目的核可能一直等待。
- 目的核需要等待多个 `BlockSync` 对象的通知时，须对每个对象分别调用 `wait`。

## 调用示例

本例使用 `block_vec_to_cube`（模式 2）。同一 Block 内的两个 AIV 各写入 16 行数据，各调用一次 `arrive`。AIC 调用一次 `wait`，等两个 AIV 都写完后，再将 32 行数据搬入 L1。右矩阵为单位矩阵，输出应与输入相同。

```python
import torch
import torch_npu
import cannbotdsl as cbd


@cbd.kernel
def collect(a, b, workspace, out):
    ready = cbd.BlockSync("block_vec_to_cube", flag_id=0)
    a_layout = cbd.make_layout((32, 16))
    b_layout = cbd.make_layout((16, 16))
    part = cbd.Buffer(cbd.MemLoc.UB, a.dtype, b_layout)
    index = (cbd.get_subblock_id(), 0)

    # 两个 AIV 各写 16 行，分别在 MTE3 写完后发出通知。
    cbd.mem_copy(part, cbd.tile_slice(a, (16, 16), index))
    cbd.mem_copy(cbd.tile_slice(workspace, (16, 16), index), part)
    ready.arrive(cbd.PIPE.MTE3)

    # AIC 等待两个 AIV 写完，再读取整个左矩阵。
    a_l1 = cbd.Buffer(cbd.MemLoc.L1, a.dtype, a_layout)
    b_l1 = cbd.Buffer(cbd.MemLoc.L1, b.dtype, b_layout)
    a_l0 = cbd.Buffer(cbd.MemLoc.L0A, a.dtype, a_layout)
    b_l0 = cbd.Buffer(cbd.MemLoc.L0B, b.dtype, b_layout)
    acc = cbd.Buffer(cbd.MemLoc.L0C, cbd.dtypes.float32, a_layout)
    ready.wait(cbd.PIPE.MTE2)
    cbd.mem_copy(a_l1, workspace)
    cbd.mem_copy(b_l1, b)
    cbd.mem_copy(a_l0, a_l1)
    cbd.mem_copy(b_l0, b_l1.permute(1, 0))
    acc = cbd.matmul(acc, a_l0, b_l0, init=True)
    cbd.mem_copy(out, acc)


@cbd.host
def run(a, b, workspace, out):
    collect[1](a, b, workspace, out)


def main():
    a = torch.arange(512, dtype=torch.float16).reshape(32, 16).npu()
    b = torch.eye(16, dtype=torch.float16).npu()
    out = torch.empty_like(a, dtype=torch.float32)
    workspace = torch.empty_like(a)
    run(a, b, workspace, out)
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu(), a.cpu().float())
    print("BlockSync.wait example passed")


if __name__ == "__main__":
    main()
```

**预期结果**

```text
BlockSync.wait example passed
```
