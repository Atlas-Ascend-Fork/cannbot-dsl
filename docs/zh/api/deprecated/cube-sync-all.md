# cube_sync_all

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

对当前 AIC 进行全流水同步。本核所有流水的前序指令都完成后，各流水才能继续执行。此操作不等待其他核。

## 函数原型

```python
cbd.cube_sync_all() -> None
```

## 参数说明

无参数。

## 返回值说明

无返回值。

## 约束说明

> [!CAUTION]注意
> 此接口后续版本会废弃，请使用`cbd.cube_pipe_barrier(cbd.PIPE.ALL)`。详见[cube_pipe_barrier参数说明](../simd/execution/synchronization/cube-pipe-barrier.md#参数说明)。

- 在核函数的 VF 区域外调用。

## 调用示例

同一 AIC 分两轮计算矩阵乘法，右矩阵 `b` 为单位矩阵的 2 倍。第一轮将 `2 * a` 写入 GM 工作区 `workspace`。调用 `cbd.cube_sync_all()` 后，本核所有流水都已完成第一轮操作。第二轮从 `workspace` 读回结果，再与 `b` 相乘，得到 `4 * a`。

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
    # 等待本 AIC 的所有流水完成第一轮操作，包括 FIXPIPE 写回结果。
    cbd.cube_sync_all()

    # MTE2 从 GM 读回第一轮结果，作为第二次乘法的左矩阵。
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
    print("cube_sync_all example passed")


if __name__ == "__main__":
    main()
```

**预期结果**

```text
cube_sync_all example passed
```
