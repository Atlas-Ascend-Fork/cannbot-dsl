# cube_sync_intra_arrive

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

AIC在指定流水的前序操作完成后，向同一Block内指定的AIV发送通知。各核的执行时序见[关键特性说明](../simd/execution/synchronization/key-features.md)。

## 函数原型

```python
cbd.cube_sync_intra_arrive(
    pipe: PIPE,
    sync_id: int | ScalarValue,
) -> None
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `pipe` | 输入 | 发出通知的流水，类型为[PIPE](../simd/data-structures/pipeline.md#定义)。支持`cbd.PIPE.S`、`cbd.PIPE.M`、`cbd.PIPE.MTE1`、`cbd.PIPE.MTE2`、`cbd.PIPE.FIXPIPE`。 |
| `sync_id` | 输入 | 可传入整数常量或运行时整数标量。AIC侧的编号范围为0～31，收发双方的对应关系见[约束说明](#约束说明)。与自动核间同步一起使用时，框架须能在编译时确定其取值范围。每个编号对应一个4位计数器。 |

## 返回值说明

无返回值。

## 约束说明

> [!CAUTION]注意
> 此接口后续版本会废弃，请使用[BlockSync.arrive](../simd/execution/synchronization/block-sync-arrive.md)。

请根据参与同步的核选择[同步场景](../simd/execution/synchronization/block-sync.md#选择同步场景)。

- AIV0参与时，使用`block_cube_to_vec0`。
- AIV1参与时，使用`block_cube_to_vec1`。

两端都使用AIV侧的`sync_id`作为`flag_id`。例如，AIC侧编号为19，AIV1侧编号为3，使用`sync = cbd.BlockSync("block_cube_to_vec1", flag_id=3)`。本端的`cbd.cube_sync_intra_arrive(cbd.PIPE.FIXPIPE, 19)`改为`sync.arrive(cbd.PIPE.FIXPIPE)`。

- 与`cbd.vec_sync_intra_wait`配对，每次通知对应一次等待。AIV0的编号0～15对应AIC的编号0～15，AIV1的编号0～15对应AIC的编号16～31。
- 发送通知时，目标AIV对应计数器中尚未接收的通知数不得超过15。

## 调用示例

本例中，同一Block的两个AIV各写一行数据到GM工作区`workspace`，随后交换读取对方写入的行。AIC分别与两个AIV同步。

1. 两个AIV写完后，各用本地编号0通知AIC。
2. AIC分别用编号0和16等待两个AIV。第一行搬入L1后，AIC分别发出通知。
3. 两个AIV各自在编号0上等待，再读出对方写入的行。

```python
import torch
import torch_npu

import cannbotdsl as cbd

_ELEMENTS = 128
_SHAPE = (1, _ELEMENTS)
_GRID = (2, _ELEMENTS)

@cbd.kernel
def _intra_round_trip_kernel(source, workspace, destination):
    ub = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.float32, cbd.make_layout(_SHAPE))
    l1 = cbd.Buffer(cbd.MemLoc.L1, cbd.dtypes.float32, cbd.make_layout(_SHAPE), data_format="nd")

    own = cbd.get_subblock_id()
    peer = 1 - own

    # 两个 AIV 写入各自的 workspace 分片，再在本地 sync_id 0 上通知 AIC。
    cbd.mem_copy(ub, cbd.tile_slice(source, _SHAPE, (own, 0)))
    cbd.mem_copy(cbd.tile_slice(workspace, _SHAPE, (own, 0)), ub)
    cbd.vec_sync_intra_arrive(cbd.PIPE.MTE3, 0)

    # AIC 用 sync_id 0 等 AIV0、用 sync_id 16 等 AIV1，然后读取 AIV0 的 workspace 分片。
    cbd.cube_sync_intra_wait(cbd.PIPE.MTE2, 0)
    cbd.cube_sync_intra_wait(cbd.PIPE.MTE2, 16)
    cbd.mem_copy(l1, cbd.tile_slice(workspace, _SHAPE, (0, 0)))

    # AIC 分别通知两个 AIV，AIV 在本地的 sync_id 0 上等待。
    cbd.cube_sync_intra_arrive(cbd.PIPE.MTE2, 0)
    cbd.cube_sync_intra_arrive(cbd.PIPE.MTE2, 16)
    cbd.vec_sync_intra_wait(cbd.PIPE.MTE2, 0)

    # 等待 AIC 回应后，读取另一个 AIV 的分片。
    cbd.mem_copy(ub, cbd.tile_slice(workspace, _SHAPE, (peer, 0)))
    cbd.mem_copy(cbd.tile_slice(destination, _SHAPE, (own, 0)), ub)

@cbd.host
def intra_round_trip(source, workspace, destination):
    _intra_round_trip_kernel[1](source, workspace, destination)

def main():
    source_cpu = torch.arange(2 * _ELEMENTS, dtype=torch.float32).reshape(_GRID)
    expected = source_cpu.flip(0)
    source = source_cpu.npu()
    workspace = torch.full(_GRID, -1.0, dtype=torch.float32).npu()
    destination = torch.zeros(_GRID, dtype=torch.float32).npu()
    intra_round_trip(source, workspace, destination)
    torch.npu.synchronize()
    torch.testing.assert_close(destination.cpu(), expected, rtol=0, atol=0)
    print("cube-sync-intra-arrive example passed")

if __name__ == "__main__":
    main()
```

**预期结果**

```text
cube-sync-intra-arrive example passed
```
