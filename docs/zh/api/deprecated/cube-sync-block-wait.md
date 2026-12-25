# cube_sync_block_wait

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

AIC等待同步模式指定的发送核发出通知。通知到达后，对应计数器减1，指定流水的后续指令可以继续执行。各核的执行时序见[关键特性说明](../simd/execution/synchronization/key-features.md)。

## 函数原型

```python
cbd.cube_sync_block_wait(
    pipe: PIPE,
    flag_id: int | ScalarValue,
    mode: int = 2,
) -> None
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `pipe` | 输入 | 等待通知的流水，类型为[PIPE](../simd/data-structures/pipeline.md#定义)。支持`cbd.PIPE.S`、`cbd.PIPE.M`、`cbd.PIPE.MTE1`、`cbd.PIPE.MTE2`、`cbd.PIPE.FIXPIPE`。 |
| `flag_id` | 输入 | 可传入整数常量或运行时整数标量。取值范围为0～15，收发双方使用相同编号。每个编号对应一个4位计数器。 |
| `mode` | 输入 | 收发双方使用相同模式，默认值为`2`。`0`表示AIC全核同步，`2`表示同一Block内AIC与全部AIV之间的同步。模式2用于Mix算子。 |

## 返回值说明

无返回值。

## 约束说明

> [!CAUTION]注意
> 此接口后续版本会废弃，请使用[BlockSync.wait](../simd/execution/synchronization/block-sync-wait.md)。

请根据参与同步的核选择[同步场景](../simd/execution/synchronization/block-sync.md#选择同步场景)。

- 模式0使用`all_cube_to_cube`。
- 模式2使用`block_vec_to_cube`。

例如，模式0下先定义`sync = cbd.BlockSync("all_cube_to_cube", flag_id=0)`，再将`cbd.cube_sync_block_wait(cbd.PIPE.MTE2, 0, mode=0)`改为`sync.wait(cbd.PIPE.MTE2)`。通知端使用相同的场景和`flag_id`。

- 模式0下，每个AIC的本接口调用须与一次`cube_sync_block_arrive`配对，全部参与AIC均须发送对应通知。
- 模式2下，AIC的一次本接口调用须对应同一Block内各AIV的一次`vec_sync_block_arrive`，不能只由部分AIV发送通知。

## 调用示例

两个AIC各自计算一个16×16的矩阵乘积`A @ B.T`。本例要求两个AIC的矩阵乘加都完成后才能开始写回，因此用模式0同步。通知方选择执行乘加的`cbd.PIPE.M`，等待方选择搬出结果的`cbd.PIPE.FIXPIPE`。

```python
import torch
import torch_npu

import cannbotdsl as cbd

# 模式 0 的参与者是本次启动的全部 AIC，所有参与 block 需要同时驻留执行。
_BLOCKS = 2
# 每个 block 负责一对 16×16 的 A/B 分片。
_TILE = 16

@cbd.kernel
def _grid_barrier_kernel(source_a, source_b, destination):
    l1_a = cbd.Buffer(cbd.MemLoc.L1, cbd.dtypes.float16, cbd.make_layout((_TILE, _TILE)), data_format="nz")
    l1_b = cbd.Buffer(cbd.MemLoc.L1, cbd.dtypes.float16, cbd.make_layout((_TILE, _TILE)), data_format="nz")
    l0a = cbd.Buffer(cbd.MemLoc.L0A, cbd.dtypes.float16, cbd.make_layout((_TILE, _TILE)), data_format="nz")
    l0b = cbd.Buffer(cbd.MemLoc.L0B, cbd.dtypes.float16, cbd.make_layout((_TILE, _TILE)), data_format="nz")
    l0c = cbd.Buffer(cbd.MemLoc.L0C, cbd.dtypes.float32, cbd.make_layout((_TILE, _TILE)), data_format="nz")
    block = cbd.get_block_idx()

    # 阶段一：本 AIC 把自己的 A/B 分片搬进 L1，再经 L0A/L0B 算出 C 分片。
    cbd.mem_copy(l1_a, cbd.tile_slice(source_a, (_TILE, _TILE), (block, 0)))
    cbd.mem_copy(l1_b, cbd.tile_slice(source_b, (_TILE, _TILE), (block, 0)))
    cbd.mem_copy(l0a, l1_a)
    cbd.mem_copy(l0b, l1_b)
    l0c_acc = cbd.matmul(l0c, l0a, l0b, init=True)

    # 全核同步：本次启动的全部 AIC 都完成阶段一之后，才允许任一个 AIC 进入阶段二。
    cbd.cube_sync_block_arrive(cbd.PIPE.M, 0, mode=0)
    cbd.cube_sync_block_wait(cbd.PIPE.FIXPIPE, 0, mode=0)

    # 阶段二：把 C 分片写回 GM。
    cbd.mem_copy(cbd.tile_slice(destination, (_TILE, _TILE), (block, 0)), l0c_acc)

@cbd.host
def grid_barrier(source_a, source_b, destination):
    _grid_barrier_kernel[_BLOCKS](source_a, source_b, destination)

def main():
    torch.manual_seed(0)
    rows = _BLOCKS * _TILE
    a_cpu = torch.randn(rows, _TILE, dtype=torch.float16)
    b_cpu = torch.randn(rows, _TILE, dtype=torch.float16)
    expected = torch.matmul(a_cpu.float().view(_BLOCKS, _TILE, _TILE),
                            b_cpu.float().view(_BLOCKS, _TILE, _TILE).transpose(1, 2))
    source_a, source_b = a_cpu.npu(), b_cpu.npu()
    destination = torch.zeros(rows, _TILE, dtype=torch.float32).npu()
    grid_barrier(source_a, source_b, destination)
    torch.npu.synchronize()
    torch.testing.assert_close(destination.cpu().view(_BLOCKS, _TILE, _TILE),
                               expected, rtol=1e-3, atol=1e-3)
    print("cube-sync-block-wait example passed")

if __name__ == "__main__":
    main()
```

**预期结果**

```text
cube-sync-block-wait example passed
```
