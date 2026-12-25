# vec_sync_all

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

对当前 AIV 进行全流水同步。本核所有流水的前序指令都完成后，各流水才能继续执行。此操作不等待其他核。

## 函数原型

```python
cbd.vec_sync_all() -> None
```

## 参数说明

无参数。

## 返回值说明

无返回值。

## 约束说明

> [!CAUTION]注意
> 此接口后续版本会废弃，请使用`cbd.vec_pipe_barrier(cbd.PIPE.ALL)`。详见[全流水同步示例](../simd/execution/synchronization/vec-pipe-barrier.md#全流水同步)。

- 在核函数的 VF 区域外调用。

## 调用示例

同一 AIV 通过 GM 工作区 `workspace` 交换 `x` 和 `y` 的内容。第一阶段，MTE3 将 `x` 的原值写入 `workspace`，MTE2 将 `y` 的原值读入 UB。调用 `cbd.vec_sync_all()` 等待两次搬运完成。第二阶段将 `y` 的原值写入 `x`，再从 `workspace` 读回 `x` 的原值并写入 `y`。

```python
import torch
import torch_npu
import cannbotdsl as cbd


@cbd.kernel
def swap(x, y, workspace):
    layout = cbd.make_layout((64,))
    x_buf = cbd.Buffer(cbd.MemLoc.UB, x.dtype, layout)
    y_buf = cbd.Buffer(cbd.MemLoc.UB, y.dtype, layout)
    tmp = cbd.Buffer(cbd.MemLoc.UB, x.dtype, layout)

    # 第一阶段：暂存 x，同时读出 y 的原值。
    cbd.mem_copy(x_buf, x)
    cbd.mem_copy(workspace, x_buf)
    cbd.mem_copy(y_buf, y)

    # 等待本核所有流水完成第一阶段的操作。
    cbd.vec_sync_all()

    # 第二阶段：把 y 的原值写入 x，再把暂存的数据写入 y。
    cbd.mem_copy(x, y_buf)
    cbd.mem_copy(tmp, workspace)
    cbd.mem_copy(y, tmp)


@cbd.host
def run(x, y, workspace):
    swap[1](x, y, workspace)


def main():
    x = torch.arange(64, dtype=torch.float32, device="npu")
    y = torch.full_like(x, -1)
    workspace = torch.empty_like(x)
    old_x, old_y = x.cpu(), y.cpu()
    run(x, y, workspace)
    torch.npu.synchronize()
    torch.testing.assert_close(x.cpu(), old_y)
    torch.testing.assert_close(y.cpu(), old_x)
    print("vec_sync_all example passed")


if __name__ == "__main__":
    main()
```

**预期结果**

```text
vec_sync_all example passed
```
