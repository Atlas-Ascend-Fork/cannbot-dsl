# vec_sync_pipe

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

控制当前 AIV 内的流水执行顺序。指定流水的前序指令完成全部读写后，该流水的后续指令才能开始执行。

## 函数原型

```python
cbd.vec_sync_pipe(pipe: PIPE) -> None
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `pipe` | 输入 | 使用 [PIPE](../simd/data-structures/pipeline.md) 指定需要同步的流水。单流水同步可选 `cbd.PIPE.V`、`cbd.PIPE.MTE2` 和 `cbd.PIPE.MTE3`。传入 `cbd.PIPE.ALL` 时，等同于调用`cbd.vec_sync_all()`。 |

## 返回值说明

无返回值。

## 约束说明

> [!CAUTION]注意
> 此接口后续版本会废弃，请使用`cbd.vec_pipe_barrier(pipe)`。详见[单流水同步示例](../simd/execution/synchronization/vec-pipe-barrier.md#单流水同步)。

- 在核函数的 VF 区域外调用。
- 不支持对 `cbd.PIPE.S` 进行单流水同步。
- `cbd.PIPE.V` 上的指令由硬件保证同步，无需为此调用本接口。

## 调用示例

MTE2 先将 UB 缓冲区的 128 个元素清零，再用 `tail` 覆盖前 72 个元素。两次写入之间调用 `cbd.vec_sync_pipe(cbd.PIPE.MTE2)`，保证清零完成后再写入有效数据。输出的后 56 个元素仍为 0。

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
    cbd.vec_sync_pipe(cbd.PIPE.MTE2)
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
    print("vec_sync_pipe example passed")


if __name__ == "__main__":
    main()
```

**预期结果**

```text
vec_sync_pipe example passed
```
