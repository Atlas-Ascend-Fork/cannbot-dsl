# vec_sync_block_arrive

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

AIV在指定流水的前序操作完成后，向同步模式指定的接收核发送通知。各核的执行时序见[关键特性说明](../simd/execution/synchronization/key-features.md)。

## 函数原型

```python
cbd.vec_sync_block_arrive(
    pipe: PIPE,
    flag_id: int | ScalarValue,
    mode: int = 2,
) -> None
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `pipe` | 输入 | 发出通知的流水，类型为[PIPE](../simd/data-structures/pipeline.md#定义)。支持`cbd.PIPE.V`、`cbd.PIPE.MTE2`、`cbd.PIPE.MTE3`。 |
| `flag_id` | 输入 | 可传入整数常量或运行时整数标量。取值范围为0～15，收发双方使用相同编号。每个编号对应一个4位计数器。 |
| `mode` | 输入 | 收发双方使用相同模式，默认值为`2`。`0`表示AIV全核同步，`1`表示同一Block内两个AIV之间的同步，`2`表示同一Block内AIC与全部AIV之间的同步。模式2用于Mix算子。 |

## 返回值说明

无返回值。

## 约束说明

> [!CAUTION]注意
> 此接口后续版本会废弃，请使用[BlockSync.arrive](../simd/execution/synchronization/block-sync-arrive.md)。

请根据参与同步的核选择[同步场景](../simd/execution/synchronization/block-sync.md#选择同步场景)。

- 模式0使用`all_vec_to_vec`。
- 模式1使用`block_vec_to_vec`。
- 模式2使用`block_vec_to_cube`。

例如，模式0下先定义`sync = cbd.BlockSync("all_vec_to_vec", flag_id=0)`，再将`cbd.vec_sync_block_arrive(cbd.PIPE.MTE3, 0, mode=0)`改为`sync.arrive(cbd.PIPE.MTE3)`。等待端使用相同的场景和`flag_id`。

- 模式0下，本次启动的全部AIV必须参与，每个AIV的本接口调用须与一次`vec_sync_block_wait`配对。
- 模式1下，同一Block内全部AIV必须参与，每个AIV的本接口调用须与一次`vec_sync_block_wait`配对。
- 模式2下，同一Block内各AIV均须调用本接口一次，与AIC上的一次`cube_sync_block_wait`配对。
- 发送通知时，接收端对应`flag_id`计数器中尚未通过`wait`接收的通知数不得超过15。

## 调用示例

同一Block的两个AIV各写一行数据到GM工作区`workspace`，然后读出对方写入的行。两个AIV都要写完才能开始读取，因此用模式1同步。另一个Block独立执行。

```python
import torch
import torch_npu

import cannbotdsl as cbd

# 模式 1 的参与者是同一 Block 内的全部 AIV，每个 block 含 2 个 AIV。
_BLOCKS = 2
# 每个 AIV 处理的分片大小。
_ELEMENTS = 8
_SHAPE = (1, _ELEMENTS)
_GRID = (_BLOCKS * 2, _ELEMENTS)

@cbd.kernel
def _aiv_subblock_barrier_kernel(source, workspace, destination):
    ub = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.float32, cbd.make_layout(_SHAPE))
    l1 = cbd.Buffer(cbd.MemLoc.L1, cbd.dtypes.float32, cbd.make_layout(_SHAPE), data_format="nd")

    # AIC 侧只做一次数据搬运，本示例的同步在 AIV 之间进行。
    cbd.mem_copy(l1, cbd.tile_slice(source, _SHAPE, (cbd.get_block_idx(), 0)))

    # 同一 Block 内两个 AIV 各写一行。own 是本核的行号，peer 是另一个 AIV 的行号。
    own = cbd.get_block_idx() * 2 + cbd.get_subblock_id()
    peer = cbd.get_block_idx() * 2 + (1 - cbd.get_subblock_id())

    # 将本核负责的一行写入 GM 工作空间 workspace。
    cbd.mem_copy(ub, cbd.tile_slice(source, _SHAPE, (own, 0)))
    cbd.mem_copy(cbd.tile_slice(workspace, _SHAPE, (own, 0)), ub)

    # 使用模式 1 等待同一 Block 内的两个 AIV 都写完。
    cbd.vec_sync_block_arrive(cbd.PIPE.MTE3, 0, mode=1)
    cbd.vec_sync_block_wait(cbd.PIPE.MTE2, 0, mode=1)

    # 读取另一个 AIV 写入的行，写入本核负责的输出行。
    cbd.mem_copy(ub, cbd.tile_slice(workspace, _SHAPE, (peer, 0)))
    cbd.mem_copy(cbd.tile_slice(destination, _SHAPE, (own, 0)), ub)

@cbd.host
def aiv_subblock_barrier(source, workspace, destination):
    _aiv_subblock_barrier_kernel[_BLOCKS](source, workspace, destination)

def main():
    source_cpu = torch.arange(_GRID[0] * _GRID[1], dtype=torch.float32).reshape(_GRID)
    expected = source_cpu.view(_BLOCKS, 2, _ELEMENTS).flip(1).reshape(_GRID)
    source = source_cpu.npu()
    workspace = torch.full(_GRID, -1.0, dtype=torch.float32).npu()
    destination = torch.full(_GRID, -1.0, dtype=torch.float32).npu()
    aiv_subblock_barrier(source, workspace, destination)
    torch.npu.synchronize()
    torch.testing.assert_close(destination.cpu(), expected, rtol=0, atol=0)
    print("vec-sync-block-arrive example passed")

if __name__ == "__main__":
    main()
```

**预期结果**

```text
vec-sync-block-arrive example passed
```
