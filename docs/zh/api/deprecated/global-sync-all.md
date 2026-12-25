# global_sync_all

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

每个参与核先等待本核所有流水的前序操作完成，再等待本次启动的其他参与核。Cube算子只同步AIC，Vector算子只同步AIV，Mix算子同步所有参与的AIC和AIV。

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
| `flag_ids` | 输入 | 仅支持关键字传参。可传入包含三个不同整数的列表或元组，取值范围为0～15。传入`None`或省略时使用`(0, 1, 2)`。 |

Mix算子中，三个编号依次用于同一Block内的AIV通知AIC、同类核跨Block同步、同一Block内的AIC通知AIV。Cube算子和Vector算子只使用第二个编号进行全核同步。显式传入`flag_ids`时，仍须提供三个不同的编号。

一次全核同步完成后可复用这些编号。若其他尚未完成的同步也占用相同的计数器，请选择不同的编号。

## 返回值说明

无返回值。

## 约束说明

> [!CAUTION]注意
> 此接口后续版本会废弃，请先进行本核的全流水同步，再使用[BlockSync](../simd/execution/synchronization/block-sync.md)进行核间同步。

请根据参与同步的核选择[同步场景](../simd/execution/synchronization/block-sync.md#选择同步场景)。

- 仅AIC参与时，各AIC先调用`cbd.cube_pipe_barrier(cbd.PIPE.ALL)`进行全流水同步，再用`all_cube_to_cube`进行AIC全核同步。
- 仅AIV参与时，各AIV先调用`cbd.vec_pipe_barrier(cbd.PIPE.ALL)`进行全流水同步，再用`all_vec_to_vec`进行AIV全核同步。
- Mix算子需要同步所有AIC和AIV时，各参与核先执行全流水同步。随后，每个AIC通过`block_vec_to_cube`等待同一Block内的两个AIV。所有AIC通过`all_cube_to_cube`完成全核同步后，再分别通过`block_cube_to_vec`通知同一Block内的两个AIV。三个阶段使用不同的`flag_id`。

每个场景均使用配对的`arrive`和`wait`。

- 必须由本次启动的全部参与核执行，各参与核的调用次数必须一致，不能仅在部分参与核执行的分支中调用。
- 启动的Block必须能同时驻留。否则，已启动的Block可能一直等待尚未启动的Block。

## 调用示例

两个AIV各自将一行数据写入GM工作区`workspace`。调用`global_sync_all`后，每个核再读出另一行并写入输出。Host检查输出的两行是否已交换。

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
