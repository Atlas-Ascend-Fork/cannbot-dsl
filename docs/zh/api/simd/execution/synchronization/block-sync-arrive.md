# BlockSync.arrive

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

源核在 `pipe` 上完成前序操作后，向 [BlockSync](./block-sync.md) 指定的目的核发送通知。目的核用 [BlockSync.wait](./block-sync-wait.md) 等待该通知。

## 函数原型

```python
arrive(pipe: PIPE) -> None
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `pipe` | 输入 | 发送通知的源流水，取值为 [PIPE](../../data-structures/pipeline.md) 枚举。 |

`pipe` 指定哪条流水完成操作后发送通知。例如，AIC 通过 FIXPIPE 将矩阵计算结果从 L0C 写入 GM，应调用 `arrive(cbd.PIPE.FIXPIPE)`，在写入完成后通知接收方。

下表列出各源核在所有[同步场景](./block-sync.md#选择同步场景)下均支持的取值。

| 源核 | `pipe` 取值 |
| --- | --- |
| AIC | `cbd.PIPE.M`、`cbd.PIPE.MTE1`、`cbd.PIPE.MTE2`、`cbd.PIPE.FIXPIPE`、`cbd.PIPE.MTE3` |
| AIV | `cbd.PIPE.V`、`cbd.PIPE.MTE2`、`cbd.PIPE.MTE3` |

仅在以下场景中，`pipe` 还可以取 `cbd.PIPE.S`，由标量流水发送通知。

- AIC 发送通知时，支持 `block_cube_to_vec0`、`block_cube_to_vec1`。
- AIV 发送通知时，支持 `block_vec0_to_cube`、`block_vec1_to_cube`、`all_vec0_to_cube`、`all_vec1_to_cube`。

在 AIC 上，框架将 `cbd.PIPE.MTE3` 映射为 `cbd.PIPE.FIXPIPE`，建议直接使用 `cbd.PIPE.FIXPIPE`。

## 返回值说明

无返回值。

## 约束说明

- 在核函数的 VF 区域外调用。通知和等待使用相同的 `scenario` 和 `flag_id`。
- 在源核需要同步的操作之后调用。每轮同步中，`scenario` 指定的每个源核各调用一次 `arrive`。

## 调用示例

一个 AIC 计算 32 行矩阵乘积，通过 FIXPIPE 将结果写入 GM 工作区。本例使用 `block_cube_to_vec`（模式 2）。AIC 调用一次 `arrive`，同一 Block 内的两个 AIV 各调用一次 `wait`，随后分别读取前 16 行和后 16 行。

```python
import torch
import torch_npu
import cannbotdsl as cbd


@cbd.kernel
def distribute(a, b, workspace, out):
    ready = cbd.BlockSync("block_cube_to_vec", flag_id=0)
    a_layout = cbd.make_layout((32, 16))
    b_layout = cbd.make_layout((16, 16))
    a_l1 = cbd.Buffer(cbd.MemLoc.L1, a.dtype, a_layout)
    b_l1 = cbd.Buffer(cbd.MemLoc.L1, b.dtype, b_layout)
    a_l0 = cbd.Buffer(cbd.MemLoc.L0A, a.dtype, a_layout)
    b_l0 = cbd.Buffer(cbd.MemLoc.L0B, b.dtype, b_layout)
    acc = cbd.Buffer(cbd.MemLoc.L0C, cbd.dtypes.float32, a_layout)

    # AIC 计算矩阵乘积，FIXPIPE 写完 GM 后通知两个 AIV。
    cbd.mem_copy(a_l1, a)
    cbd.mem_copy(b_l1, b)
    cbd.mem_copy(a_l0, a_l1)
    cbd.mem_copy(b_l0, b_l1.permute(1, 0))
    acc = cbd.matmul(acc, a_l0, b_l0, init=True)
    cbd.mem_copy(workspace, acc)
    ready.arrive(cbd.PIPE.FIXPIPE)

    # 每个 AIV 等待通知后，搬出自己负责的 16 行。
    part = cbd.Buffer(cbd.MemLoc.UB, out.dtype, b_layout)
    index = (cbd.get_subblock_id(), 0)
    ready.wait(cbd.PIPE.MTE2)
    cbd.mem_copy(part, cbd.tile_slice(workspace, (16, 16), index))
    cbd.mem_copy(cbd.tile_slice(out, (16, 16), index), part)


@cbd.host
def run(a, b, workspace, out):
    distribute[1](a, b, workspace, out)


def main():
    a = torch.arange(512, dtype=torch.float16).reshape(32, 16).npu()
    b = torch.eye(16, dtype=torch.float16).npu()
    out = torch.empty_like(a, dtype=torch.float32)
    workspace = torch.empty_like(out)
    run(a, b, workspace, out)
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu(), a.cpu().float())
    print("BlockSync.arrive example passed")


if __name__ == "__main__":
    main()
```

**预期结果**

```text
BlockSync.arrive example passed
```
