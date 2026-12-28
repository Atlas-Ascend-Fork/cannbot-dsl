# 性能测量与分析

调整分块、核数或缓冲区深度后，先比较目标核函数在NPU上的执行时间，再根据各核的工作量和搬运、计算流水判断下一步调整。测量前应先验证精度，并移除设备打印和数据转储。

## 预热与采样

以分块复制为例。同一个核函数复制65,536个`float32`元素，每块128个元素。一次启动1个Block，另一次启动4个Block。两种实现搬运相同的数据，改变的是512个数据块在核间的分配。

先分别调用一次，完成编译和正确性检查，再用相同的输入交替调用两个版本。输出Tensor在采样前分配，全部任务提交后等待设备完成。

### 分块复制的采集示例

```python
import torch
import torch_npu

import cannbotdsl as cbd


@cbd.kernel
def copy_blocks(x, out):
    buf = cbd.Buffer(cbd.MemLoc.UB, x.dtype, cbd.make_layout((128,)))
    for t in cbd.range(cbd.get_block_idx(), x.shape[0] // 128, cbd.get_block_num()):
        src = cbd.tile_slice(x, (128,), (t,))
        dst = cbd.tile_slice(out, (128,), (t,))
        cbd.mem_copy(buf, src)
        cbd.mem_copy(dst, buf)


@cbd.host
def run1(x: cbd.Tensor, out: cbd.Tensor):
    copy_blocks[1](x, out)


@cbd.host
def run4(x: cbd.Tensor, out: cbd.Tensor):
    copy_blocks[4](x, out)


x = torch.arange(65536, device="npu", dtype=torch.float32)
out = torch.empty_like(x)
for run in (run1, run4):
    run(x, out)
    torch.testing.assert_close(out.cpu(), x.cpu())
for _ in range(15):
    run1(x, out)
    run4(x, out)
torch.npu.synchronize()
```

使用CANN性能工具采集包含上述调用的脚本。例如，将示例作为`profile_copy.py`运行时，以下命令会在`profile`目录下生成报告。

```bash
msprof --application="python profile_copy.py" --task-time=on --ai-core=on --output=./profile
```

## 读取设备任务耗时

在`mindstudio_profiler_output/op_summary_*.csv`中，按`Op Name`找到`copy_blocks`，再用`Block Num`区分两种启动配置。`Task Duration(us)`是该设备任务的执行时间。分别排除两个版本的首次调用，对后续各15次取中位数。

| 核函数 | Block数 | 每个Block处理的数据块数 | 设备任务耗时中位数 |
| --- | ---: | ---: | ---: |
| `copy_blocks` | 1 | 512 | 125.915µs |
| `copy_blocks` | 4 | 128 | 39.966µs |

本次在Ascend 950PR&950DT系列产品的一款设备上使用CANN 9.3.0，两种配置使用相同输入。本例有足够多的独立数据块，增加Block数后，每个Block负责的数据减少，整个任务用时缩短。对其他输入，应重新测量。

> [!NOTE]什么时候看Host耗时
> 设备任务变快，应用调用仍然较慢时，再查看Host与Device的时间线，检查参数准备、任务提交和等待结果花了多长时间。在Python端连续调用多次、最后同步，测得的是这些调用整体完成的时间。首次JIT编译耗时应单独记录。

## 根据性能报告选择优化方向

单个设备任务的耗时用于比较改动前后。要进一步区分计算、搬运和等待，可用msProf采集目标任务，再结合报告中各核和各流水的活动情况判断。

| 想回答的问题 | 重点观察 | 下一步 |
| --- | --- | --- |
| 各核的任务是否均衡 | 比较各核的活动区间，查看是否有少数核明显晚于其他核结束 | 核对每个Block实际分到的块数及每块工作量 |
| 计算是否在等待输入 | 在流水图中对照搬入和计算区间，查看计算开始前的空档 | 检查下一块的搬入时机，以及输入缓冲区何时可以复用 |
| 是否有重复搬运 | 对照存储通路的带宽与程序中重复读取的数据块 | 尝试调整块的遍历顺序或复用片上数据，再比较任务耗时 |

框架在核函数提交时向CANN上报核函数及Tensor参数信息，性能数据由采集工具记录。如果只需比较核函数内两个位置之间的设备周期，可以使用`get_system_cycle`或`print_time_stamp`；如果需要在Ascend 950PR&950DT的硬件流水图中按命名阶段定位搬运与计算区间，可以使用`profile.trace_start`和`profile.trace_end`（见下文[核内区间打点与流水图分析](#核内区间打点与流水图分析)）。解释周期差时要结合程序中的同步关系，标量单元到达打点位置时，先前提交的搬运或计算仍在执行。

## 按核采集与解析时间戳

要比较同一核执行到Kernel内两个位置的时间，可以分别调用`print_time_stamp`打点，按核保存记录后计算周期差。将[print_time_stamp调用示例](../../../api/utils/diagnostics/print_time_stamp.md#调用示例)保存为`timestamp_demo.py`。使用预编译算子包时，包中须已包含打点；增删打点后需重新编译算子包。

### 准备配置文件

在示例脚本所在目录创建可写的`timestamp-output`目录，并将以下配置保存为`dump.json`。相对输出路径按进程工作目录解析。若同时设置环境变量，输出目录优先级为`ASCEND_DUMP_PATH`、`ASCEND_WORK_PATH`、`dump_path`。

```json
{
  "dump": {
    "dump_kernel_data": "timestamp",
    "dump_path": "./timestamp-output"
  }
}
```

### 加载配置并运行

将下面的脚本保存为同一目录下的`timestamp_capture.py`。

```python
from pathlib import Path

import torch
import torch_npu
from timestamp_demo import main as run_example


def main():
    torch.npu.set_device(0)
    torch_npu.npu.init_dump()
    try:
        torch_npu.npu.set_dump(str(Path(__file__).with_name("dump.json").resolve()))
        run_example()
    finally:
        torch_npu.npu.finalize_dump()


if __name__ == "__main__":
    main()
```

在该目录运行采集脚本。

```bash
python timestamp_capture.py
```

多进程任务可分别设置输出目录。终端仍显示打点记录，CANN在输出目录下按核生成文件，例如`<时间目录>/asc_kernel_data_aic_<核索引>.bin`或`<时间目录>/asc_kernel_data_aiv_<核索引>.bin`。

### 解析二进制文件

在已加载CANN环境的终端执行以下命令。第一个参数为原始文件或目录，第二个参数为解析结果目录。

```bash
show_kernel_debug_data ./timestamp-output ./parsed
```

### 阅读解析结果

在`parsed/PARSER_<解析时间>/dump_data/<核索引>/time_stamp_core_<核索引>.csv`中查看各核的记录。例如：

```csv
打点标识,Cycle,Cycle间隔,PC指针
TIME_STAMP_WRAP_FIRST,7817693849148,7817693849148,19792505342748
71001,7817693849177,29,19792505344992
71002,7817693852873,3696,19792505344992
```

本例中，用户打点`71001`到`71002`相隔3696个设备周期。`TIME_STAMP_WRAP_FIRST`是保留编号0在解析工具中的名称；首行没有前一条记录，其“Cycle间隔”不用于计算耗时。

比较打点时，选取同一核、同一次Kernel执行中的两条记录。例如，上表中两个打点的PC相同，可用编号`71001`和`71002`区分代码位置。用两条记录的`Cycle`之差除以系统计数频率（MHz），即可得到间隔时间（微秒）。

对照终端输出时，`coreType`和`coreIndex`标识核类型和核索引，`blockIdx`是逻辑Block索引。在Mix算子中，AIC和AIV可能输出相同的打点编号。`entry`是本次Kernel在该核开始执行时的周期计数，`timeStamp - entry`是从该核入口到打点的周期数。

## 核内区间打点与流水图分析

在Ascend 950PR&950DT系列产品上，如果希望直接在硬件BIU流水图（`PipeTrace.json`）中识别核函数内部的数据搬运、矩阵乘、向量计算等阶段，可以在Kernel中使用`profile.trace_start(name, pipe=None)`与`profile.trace_end()`标记命名区间（默认标记当前核的全部硬件流水，也可按需通过`pipe`指定单条或多条流水），并配合[npu-compute](https://gitcode.com/cann/asc-tools/blob/master/docs/zh/06_npu_compute.md)（`npu-compute --section Pipeline`）采集：

```bash
mkdir -p ./out_pipeline
npu-compute --section Pipeline --no-pack --export ./out_pipeline -- python trace_range_demo.py
```

完整的接口原型、约束说明与可运行示例见[profile.trace_start和profile.trace_end](../../../api/utils/diagnostics/profile_trace.md)。

如果只需在流水图中标记关键时间点（如阶段边界、循环迭代节点）而无需配对起止区间，可使用`profile.mark(name, pipe=None)`插入单点打点，并配合[npu-compute](https://gitcode.com/cann/asc-tools/blob/master/docs/zh/06_npu_compute.md)（`npu-compute --section Pipeline`）采集。`profile.mark`可单独使用，也可与区间打点配合使用，完整说明与可运行示例见[profile.mark](../../../api/utils/diagnostics/profile_mark.md)。
