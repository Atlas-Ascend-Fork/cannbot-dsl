# 性能测量与分析

调整分块、核数或缓冲区深度后，先比较目标核函数在 NPU 上的执行时间，再根据各核的工作量和搬运、计算流水判断下一步调整。测量前应先验证精度，并移除设备打印和数据转储。

<span id="明确测量范围"></span>

## 预热与采样

以分块复制为例。同一个核函数复制 65,536 个 `float32` 元素，每块 128 个元素。一次启动 1 个 Block，另一次启动 4 个 Block。两种实现搬运相同的数据，改变的是 512 个数据块在核间的分配。

先分别调用一次，完成编译和正确性检查，再用相同的输入交替调用两个版本。输出 Tensor 在采样前分配，全部任务提交后等待设备完成。

::: details 分块复制的采集示例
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
:::

使用 CANN 性能工具采集包含上述调用的脚本。例如，将示例作为 `profile_copy.py` 运行时，以下命令会在 `profile` 目录下生成报告。

```bash
msprof --application="python profile_copy.py" --task-time=on --ai-core=on --output=./profile
```

<span id="比较优化效果"></span>

## 读取设备任务耗时

在 `mindstudio_profiler_output/op_summary_*.csv` 中，按 `Op Name` 找到 `copy_blocks`，再用 `Block Num` 区分两种启动配置。`Task Duration(us)` 是该设备任务的执行时间。分别排除两个版本的首次调用，对后续各 15 次取中位数。

| 核函数 | Block 数 | 每个 Block 处理的数据块数 | 设备任务耗时中位数 |
| --- | ---: | ---: | ---: |
| `copy_blocks` | 1 | 512 | 125.915 µs |
| `copy_blocks` | 4 | 128 | 39.966 µs |

本次使用 Ascend 950DT 和 CANN 9.3.0，两种配置使用相同输入。本例有足够多的独立数据块，增加 Block 数后，每个 Block 负责的数据减少，整个任务用时缩短。对其他输入，应重新测量。

::: info 什么时候看 Host 耗时
设备任务变快，应用调用仍然较慢时，再查看 Host 与 Device 的时间线，检查参数准备、任务提交和等待结果花了多长时间。在 Python 端连续调用多次、最后同步，测得的是这些调用整体完成的时间。首次 JIT 编译耗时应单独记录。
:::

<span id="使用性能分析工具"></span>

## 根据性能报告选择优化方向

单个设备任务的耗时用于比较改动前后。要进一步区分计算、搬运和等待，可用 msOpProf 采集目标任务，再结合报告中各核和各流水的活动情况判断。

| 想回答的问题 | 重点观察 | 下一步 |
| --- | --- | --- |
| 各核的任务是否均衡 | 比较各核的活动区间，查看是否有少数核明显晚于其他核结束 | 核对每个 Block 实际分到的块数及每块工作量 |
| 计算是否在等待输入 | 在流水图中对照搬入和计算区间，查看计算开始前的空档 | 检查下一块的搬入时机，以及输入缓冲区何时可以复用 |
| 是否有重复搬运 | 对照存储通路的带宽与程序中重复读取的数据块 | 尝试调整块的遍历顺序或复用片上数据，再比较任务耗时 |

框架在核函数提交时向 CANN 上报核函数及 Tensor 参数信息，性能数据由采集工具记录。如果只需比较核函数内两个位置之间的设备周期，可以使用 `get_system_cycle` 或 `print_time_stamp`。解释周期差时要结合程序中的同步关系，标量单元到达打点位置时，先前提交的搬运或计算仍可在执行。
