# vec_pipe_barrier

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

用于控制当前 AIV 内流水指令的执行顺序。指定流水上的前序指令完成全部数据读写后，后续指令才能开始执行。

## 函数原型

```python
cbd.vec_pipe_barrier(pipe: PIPE) -> None
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `pipe` | 输入 | 使用 [PIPE](../../data-structures/pipeline.md) 指定同步范围。传入单条流水（如 `cbd.PIPE.MTE2`）时，仅等待该流水的前序指令完成。传入 `cbd.PIPE.ALL` 时，等待本核所有流水的前序指令完成。 |

## 返回值说明

无返回值。

## 约束说明

- 在核函数的 VF 区域外调用。

## 调用示例

### 单流水同步

MTE2 先将 128 个零搬入 UB，再用 `tail` 覆盖前 72 个位置。在两次搬运之间调用 `cbd.vec_pipe_barrier(cbd.PIPE.MTE2)`，保证清零完成后再写入 `tail`。

```python
import torch
import torch_npu
import cannbotdsl as cbd


@cbd.kernel
def pad_tail(zeros: cbd.Tensor, tail: cbd.Tensor, out: cbd.Tensor):
    buf = cbd.Buffer(cbd.MemLoc.UB, tail.dtype, cbd.make_layout((128,)))
    # MTE2 先将整个缓冲区清零。
    cbd.mem_copy(buf, zeros)
    # 等待清零完成，再写入尾块的有效元素。
    cbd.vec_pipe_barrier(cbd.PIPE.MTE2)
    cbd.mem_copy(buf[:tail.shape[0],], tail)
    # MTE3 读取同一个缓冲区，框架自动处理这次先写后读的依赖。
    cbd.mem_copy(out, buf)


@cbd.host
def run(zeros, tail, out):
    pad_tail[1](zeros, tail, out)


def main():
    zeros = torch.zeros(128, dtype=torch.float32, device="npu")
    tail = torch.arange(1, 73, dtype=torch.float32, device="npu")
    out = torch.empty_like(zeros)
    run(zeros, tail, out)
    torch.npu.synchronize()
    expected = torch.cat((tail.cpu(), torch.zeros(56)))
    torch.testing.assert_close(out.cpu(), expected)
    print("vec_pipe_barrier example passed")


if __name__ == "__main__":
    main()
```

**预期结果**

```text
vec_pipe_barrier example passed
```

### 全流水同步

本例通过 GM 工作区 `workspace` 交换 `x` 和 `y` 的内容。MTE3 将 `x` 的原值写入 `workspace`，同时 MTE2 将 `y` 的原值读入 UB。通过全流水同步，保证 MTE3 写完 `workspace` 后，MTE2 才能读回数据，同时保证 MTE2 读完 `y` 后，MTE3 才能覆盖 `y`。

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
    cbd.vec_pipe_barrier(cbd.PIPE.ALL)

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
    print("swap example passed")


if __name__ == "__main__":
    main()
```

**预期结果**

```text
swap example passed
```
