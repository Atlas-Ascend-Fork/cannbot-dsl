# Tiling结果采集

采集每次核函数调用的Tiling结果，包括输入Tensor的分块数量、各块大小和每个逻辑Block负责的数据块。

## 编译并运行一个分块算子

下面的示例将35个整数分别加上11，每块最多处理8个元素，启动3个逻辑Block。将代码保存为`tiling_demo.py`。`get_block_idx()`决定各Block从哪一块开始，`get_block_num()`决定下一次取块的步长。

```python
import torch
import torch_npu
import cannbotdsl as cbd


@cbd.kernel
def grid_tiles(x: cbd.Tensor, y: cbd.Tensor, bias: cbd.ScalarValue):
    count = (x.shape[0] + 7) // 8
    for tile in range(cbd.get_block_idx(), count, cbd.get_block_num()):
        src = cbd.tile_slice(x, (8,), (tile,))
        dst = cbd.tile_slice(y, (8,), (tile,))
        for i in range(src.shape[0]):
            cbd.scalar.cube_store_bypass(dst.ptr(i), src[i] + bias)


@cbd.host
def run(x: cbd.Tensor, y: cbd.Tensor, bias: cbd.ScalarValue):
    grid_tiles[3](x, y, bias)


if __name__ == "__main__":
    x = torch.arange(35, dtype=torch.int64, device="npu")
    y = torch.empty_like(x)
    spec = cbd.TensorSpec((35,), cbd.dtypes.int64)
    with cbd.compile(run, spec, spec, cbd.dtypes.int64) as program:
        program(x, y, 11)
        torch.testing.assert_close(y.cpu(), x.cpu() + 11)
```

在已配置CANN环境的终端运行：

```bash
export CANNBOTDSL_DUMP_ASCENDC=1
export CANNBOTDSL_DUMP_DIR="$PWD/grid-dump"
python tiling_demo.py
find "$CANNBOTDSL_DUMP_DIR/tiling" -name '*.json'
```

统一开关默认关闭，默认根目录为当前目录下的`.dump`。使用预编译产物时，要在**编译算子包时**开启开关以保留分块元数据，并在**创建或加载可调用程序前**开启开关以采集本次提交。已有产物缺少分块元数据时仍可能看到启动参数，缺少采集入口的旧产物则需要重新编译。

## 从一条提交读出分块和分核

在`tiling/process-<PID>-<会话>/<算子标识>/call-<调用序号>/`中选择一次调用。每次核函数提交对应一个JSON和一份同名TXT摘要，文件名前缀从`0000`开始，表示该次调用内的提交顺序。先从TXT确认核函数名，再打开JSON核对以下三项：

| 在本例中查看 | 记录值 | 怎么读 |
| --- | --- | --- |
| `block_dim` | `3` | 本次调用启动3个逻辑Block。 |
| `tiling.tiles`中`x`的分块描述 | `parent_shape=[35]`，`nominal_shape=[8]`，`tile_counts=[5]`，`last_tile_shape=[3]` | 前4块各8个元素，最后一块有3个元素。 |
| `tiling.loops`中的`grid_stride`循环 | `lower="block_id"`，`upper=5`，`step=3` | 从本Block的编号开始，每次跳过3个块编号，上界5不包含在内。 |

下图将该循环展开。用Block编号作为起点即可得到任务分配，无需用物理核号推断。

![35个元素分成5块。Block 0处理块0和3，Block 1处理块1和4，Block 2处理块2；块4仅含3个元素。](../../figures/tiling-grid-35.svg)

因此，Block 0处理16个元素，Block 1处理11个元素，Block 2处理8个元素。查看`block_ranges`时，`blocks`的两个端点均包含在内。`iterations`表示每次进入这层循环的迭代次数，嵌套循环和分支还应结合`within`阅读。逻辑Block的分配无法直接说明设备各核的实测耗时。

## 核对启动参数与片上缓冲

- **这条记录属于哪个核函数？** `operator`和`kernel`标出Host入口与核函数。`launch`描述启动配置，`arguments`可用于核对实际Tensor的shape、dtype、布局、用途和可解码的标量值。参数名来自核函数形参，嵌套参数保留元素路径。
- **循环中声明了几组buffer？** 查看`tiling.buffers.rings`中的RingBuffer深度和槽布局。`occurrences`统计相同规格的声明出现了几次。判断一次执行用了多少个槽，应看深度和槽布局。
- **每种存储空间规划了多少字节？** `tiling.buffers.allocations`保留各次分配的偏移。`planned_address_span_bytes`给出每种空间最大的规划结束地址，地址复用时无需将每笔分配大小相加。实际运行峰值需另行测量。

## 分配结果缺失时

先看`tiling.notes`和`unavailable`。依赖设备数据的条件、无法求值的边界或缺失的编译元数据都可能使部分字段无法解析。达到采集上限时报告会说明原因，例如最多枚举512个逻辑Block，超出范围时仍保留可解析的循环公式。不要用其他调用的shape或参数补齐这次记录。

此流程适用于直接即时编译、`cbd.compile()`和`cbd.load()`。NPU Graph在捕获阶段执行Host提交时生成记录，单独回放不再次写入。独立的OpKit/ACLNN C++运行时不经过该采集入口。

只有JSON时仍可分析其中的记录，TXT摘要单独写入。若目录不可写，查看运行日志中的`tiling_dump failed`并检查路径和权限。Tiling采集包含参数解析和文件写入，统一开关启用的[输入Tensor导出](./input-tensor-dump.md)还会产生设备到CPU的复制开销。采集完毕后，关闭开关并重新创建或加载程序再测量性能。
