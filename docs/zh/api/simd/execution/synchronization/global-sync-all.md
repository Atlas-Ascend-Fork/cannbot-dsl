# global_sync_all

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

每个参与核先等待本核所有流水的前序操作完成，再等待本次启动的其他参与核。Cube 算子只同步 AIC，Vector 算子只同步 AIV，Mix 算子同步所有参与的 AIC 和 AIV。

## 函数原型

```python
cbd.global_sync_all(
    *,
    flag_ids: Iterable[int] | None = None,
) -> None
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `flag_ids` | 输入 | 仅支持关键字传参。可传入包含三个不同整数的列表或元组，取值范围为 0～15。传入 `None` 或省略时使用 `(0, 1, 2)`。 |

Mix 算子中，三个编号依次用于同一 Block 内的 AIV 通知 AIC、同类核跨 Block 同步、同一 Block 内的 AIC 通知 AIV。Cube 算子和 Vector 算子只使用第二个编号进行全核同步。显式传入 `flag_ids` 时，仍须提供三个不同的编号。

一次全核同步完成后可复用这些编号。若其他尚未完成的同步也占用相同的计数器，请选择不同的编号。

## 返回值说明

无返回值。

## 约束说明

> [!CAUTION]注意
> 此接口在当前版本中仍可使用。新代码建议使用 [BlockSync](./block-sync.md#选择同步场景)。
>
> - 仅 AIC 参与时，各 AIC 先调用 `cbd.cube_pipe_barrier(cbd.PIPE.ALL)` 进行全流水同步，再用 `all_cube_to_cube` 进行 AIC 全核同步。
> - 仅 AIV 参与时，各 AIV 先调用 `cbd.vec_pipe_barrier(cbd.PIPE.ALL)` 进行全流水同步，再用 `all_vec_to_vec` 进行 AIV 全核同步。
> - Mix 算子需要同步所有 AIC 和 AIV 时，各参与核先执行全流水同步。随后，每个 AIC 通过 `block_vec_to_cube` 等待同一 Block 内的两个 AIV。所有 AIC 通过 `all_cube_to_cube` 完成全核同步后，再分别通过 `block_cube_to_vec` 通知同一 Block 内的两个 AIV。三个阶段使用不同的 `flag_id`。
>
> 每个场景均使用配对的 `arrive` 和 `wait`。

- 必须由本次启动的全部参与核执行，各参与核的调用次数必须一致，不能仅在部分参与核执行的分支中调用。
- 启动的 Block 必须能同时驻留。否则，已启动的 Block 可能一直等待尚未启动的 Block。

## 调用示例

两个 AIV 各自将一行数据写入 GM 工作区 `workspace`。调用 `global_sync_all` 后，每个核再读出另一行并写入输出。Host 检查输出的两行是否已交换。

```python
import torch
import torch_npu

import cannbotdsl as cbd

# 模式 0 的参与者是本次启动的全部核，所有参与 block 需要同时驻留执行。
_BLOCKS = 2
# 每个 block 处理的分片大小。
_ELEMENTS = 128
_SHAPE = (1, _ELEMENTS)
_GRID = (_BLOCKS, _ELEMENTS)

@cbd.kernel
def _grid_barrier_kernel(source, workspace, destination):
    ub = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.float32, cbd.make_layout(_SHAPE))
    block = cbd.get_block_idx()

    # 阶段一：本 block 把自己的分片从输入写进 GM workspace。
    cbd.mem_copy(ub, cbd.tile_slice(source, _SHAPE, (block, 0)))
    cbd.mem_copy(cbd.tile_slice(workspace, _SHAPE, (block, 0)), ub)

    # 全核同步：本次启动的全部核都完成阶段一之后，才允许任一个核进入阶段二。
    cbd.global_sync_all()

    # 阶段二：读取相邻 block 在阶段一写入的分片，写进自己的输出分片。
    cbd.mem_copy(ub, cbd.tile_slice(workspace, _SHAPE, ((block + 1) % _BLOCKS, 0)))
    cbd.mem_copy(cbd.tile_slice(destination, _SHAPE, (block, 0)), ub)

@cbd.host
def grid_barrier(source, workspace, destination):
    _grid_barrier_kernel[_BLOCKS](source, workspace, destination)

def main():
    source_cpu = torch.arange(_BLOCKS * _ELEMENTS, dtype=torch.float32).reshape(_GRID)
    expected = source_cpu.roll(-1, dims=0)
    source = source_cpu.npu()
    workspace = torch.full(_GRID, -1.0, dtype=torch.float32).npu()
    destination = torch.full(_GRID, -1.0, dtype=torch.float32).npu()
    grid_barrier(source, workspace, destination)
    torch.npu.synchronize()
    torch.testing.assert_close(destination.cpu(), expected, rtol=0, atol=0)
    print("global_sync_all example passed")

if __name__ == "__main__":
    main()
```

**预期结果**

```text
global_sync_all example passed
```
