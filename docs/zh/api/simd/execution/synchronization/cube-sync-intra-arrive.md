# cube_sync_intra_arrive

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

AIC 在指定流水的前序操作完成后，向同一 Block 内指定的 AIV发送通知。各核的执行时序见[关键特性说明](./key-features.md)。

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
| `pipe` | 输入 | 发出通知的[流水](../../data-structures/pipeline.md)。支持 `cbd.PIPE.S`、`cbd.PIPE.M`、`cbd.PIPE.MTE1`、`cbd.PIPE.MTE2`、`cbd.PIPE.FIXPIPE`。 |
| `sync_id` | 输入 | 可传入整数常量或运行时整数标量。AIC 侧的编号范围为 0～31，收发双方的对应关系见[约束说明](#约束说明)。与自动核间同步一起使用时，框架须能在编译时确定其取值范围。每个编号对应一个 4 位计数器。 |

## 返回值说明

无返回值。

## 约束说明

> [!CAUTION]注意
> 此接口在当前版本中仍可使用。新代码建议使用 [BlockSync](./block-sync.md#选择同步场景)。
>
> - AIV0 参与时，使用 `block_cube_to_vec0`。
> - AIV1 参与时，使用 `block_cube_to_vec1`。
>
> 两端都使用 AIV 侧的 `sync_id` 作为 `flag_id`。例如，AIC 侧编号为 19，AIV1 侧编号为 3，使用 `sync = cbd.BlockSync("block_cube_to_vec1", flag_id=3)`。本端的 `cbd.cube_sync_intra_arrive(cbd.PIPE.FIXPIPE, 19)` 改为 `sync.arrive(cbd.PIPE.FIXPIPE)`。

- 与 `cbd.vec_sync_intra_wait` 配对，每次通知对应一次等待。AIV0 的编号 0～15 对应 AIC 的编号 0～15，AIV1 的编号 0～15 对应 AIC 的编号 16～31。
- 发送通知时，目标AIV对应计数器中尚未接收的通知数不得超过 15。

## 调用示例

本例中，同一 Block 的两个 AIV 各写一行数据到 GM 工作区 `workspace`，随后交换读取对方写入的行。AIC 分别与两个 AIV 同步。

1. 两个 AIV 写完后，各用本地编号 0 通知 AIC。
2. AIC 分别用编号 0 和 16 等待两个 AIV。第一行搬入 L1 后，AIC 分别发出通知。
3. 两个 AIV 各自在编号 0 上等待，再读出对方写入的行。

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
