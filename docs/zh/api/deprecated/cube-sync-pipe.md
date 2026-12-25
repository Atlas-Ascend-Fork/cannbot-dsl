# cube_sync_pipe

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

控制当前 AIC 内的流水执行顺序。指定流水的前序指令完成全部读写后，该流水的后续指令才能开始执行。

## 函数原型

```python
cbd.cube_sync_pipe(pipe: PIPE) -> None
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `pipe` | 输入 | 使用 [PIPE](../simd/data-structures/pipeline.md) 指定需要同步的流水。单流水同步可选 `cbd.PIPE.M`、`cbd.PIPE.MTE1`、`cbd.PIPE.MTE2` 和 `cbd.PIPE.FIXPIPE`。传入 `cbd.PIPE.ALL` 时，等同于调用`cbd.cube_sync_all()`。 |

## 返回值说明

无返回值。

## 约束说明

> [!CAUTION]注意
> 此接口后续版本会废弃，请使用`cbd.cube_pipe_barrier(pipe)`。详见[单流水同步示例](../simd/execution/synchronization/cube-pipe-barrier.md#调用示例)。

- 在核函数的 VF 区域外调用。
- 不支持对 `cbd.PIPE.S` 进行单流水同步。

## 调用示例

MTE2 先将矩阵 `a` 搬入 L1，再用 `prefix` 覆盖前 16 行。两次搬运之间调用 `cbd.cube_sync_pipe(cbd.PIPE.MTE2)`，保证第一次写入完成后再覆盖。将更新后的矩阵与单位矩阵 `b` 相乘，输出的前 16 行应与 `prefix` 相同，后 16 行保持原值。

```python
import torch
import torch_npu
import cannbotdsl as cbd


@cbd.kernel
def multiply(a, prefix, b, out):
    layout = cbd.make_layout((32, 16))
    b_layout = cbd.make_layout((16, 16))
    a_l1 = cbd.Buffer(cbd.MemLoc.L1, a.dtype, layout)
    b_l1 = cbd.Buffer(cbd.MemLoc.L1, b.dtype, b_layout)
    a_l0 = cbd.Buffer(cbd.MemLoc.L0A, a.dtype, layout)
    b_l0 = cbd.Buffer(cbd.MemLoc.L0B, b.dtype, b_layout)
    acc = cbd.Buffer(cbd.MemLoc.L0C, cbd.dtypes.float32, layout)

    cbd.mem_copy(a_l1, a)
    # 等待整个矩阵搬入 L1，再覆盖前 16 行。
    cbd.cube_sync_pipe(cbd.PIPE.MTE2)
    cbd.mem_copy(a_l1[:16, None], prefix)
    cbd.mem_copy(b_l1, b)
    # MTE1 读取更新后的矩阵，框架根据 L1 缓冲区的读写自动同步。
    cbd.mem_copy(a_l0, a_l1)
    cbd.mem_copy(b_l0, b_l1.permute(1, 0))
    acc = cbd.matmul(acc, a_l0, b_l0, init=True)
    cbd.mem_copy(out, acc)


@cbd.host
def run(a, prefix, b, out):
    multiply[1](a, prefix, b, out)


def main():
    a = torch.arange(512, dtype=torch.float16).reshape(32, 16).npu()
    prefix = torch.full((16, 16), -1.0, dtype=torch.float16, device="npu")
    b = torch.eye(16, dtype=torch.float16).npu()
    out = torch.empty_like(a, dtype=torch.float32)
    run(a, prefix, b, out)
    torch.npu.synchronize()
    expected = torch.cat((prefix.cpu(), a.cpu()[16:])).float()
    torch.testing.assert_close(out.cpu(), expected)
    print("cube_sync_pipe example passed")


if __name__ == "__main__":
    main()
```

**预期结果**

```text
cube_sync_pipe example passed
```
