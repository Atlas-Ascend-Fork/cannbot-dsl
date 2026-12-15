# profile.trace_start和profile.trace_end

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

在Kernel中标记命名区间，用于在流水图中定位数据搬运、计算等阶段。`profile.trace_start(name)`打开名称为`name`的区间，`profile.trace_end()`关闭当前代码块中最近打开且尚未关闭的区间。接口根据区间内的操作自动选择对应硬件流水，无需用户手动指定流水或编号。

## 函数原型

```python
profile.trace_start(name: str) -> None
profile.trace_end() -> None
```

## 参数说明

`profile.trace_start`的参数如下；`profile.trace_end`无参数。

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `name` | 输入 | 必选，区间名称，非空编译期字符串。同一次编译涉及的所有Kernel共用名称集合，最多支持10个不同名称；同名区间复用编号。 |

## 返回值说明

无返回值。

## 约束说明

- 支持在AIC、AIV（SIMD算子，包括内部嵌套`vf(mode="simd")`或`vf(mode="simt")`的AIV算子）或MIX Kernel的标量代码中调用，也可在其调用的`@jit`辅助函数中使用；可将标记放在`vf`调用外侧包围相应阶段。Host代码、AI CPU Kernel、VF函数体内和纯SIMT Kernel不支持调用，编译期会直接拦截。
- 多Kernel场景：单次编译模块内包含多个Kernel时，编译和直接执行均正常，但当前`npu-compute --section Pipeline`仅支持采集首个Kernel，后续Kernel在采集中可能异常且不进入报告；使用`npu-compute`采集核内打点时，建议按单Kernel拆分采集。
- 起点与终点必须在同一个结构化代码块内成对出现，不允许跨代码块关闭或在无未关闭起点时调用`profile.trace_end()`。允许在循环外包围整个循环，或在同一个循环体、条件分支体内配对。
- 不同名称的区间支持嵌套，按后打开先关闭的顺序配对；同名区间未关闭前不能再次打开，关闭后可重复使用。
- MIX Kernel中，仅含Cube操作的区间仅在AIC侧保留，仅含Vector操作的区间仅在AIV侧保留，包含两侧操作的区间在两侧分别标记对应流水。
- 硬件限制：流水图基于硬件采样机制生成，与用户启用的核数无直接关系；即使启用全部核，流水图最多展示6个采样Group的数据。高频或密集打点场景下会偶现漏掉部分打点区间，建议适当控制打点数量并扩大区间粒度。
- 性能影响：打点会对算子性能产生一定影响，建议仅在调测和性能分析阶段使用，生产环境移除相关打点调用并重新编译。
- 增删标记或修改名称后，需重新编译并重新采集。

## 调用示例

### 嵌套区间

将下面的示例保存为`trace_range_demo.py`。示例经UB分4块复制4096个FP32元素，用外层`copy`区间包围整个搬运过程，每块分别用`load`和`store`标记搬入、搬出，并在Host侧校验结果。

```python
import torch
import torch_npu
import cannbotdsl as cbd
from cannbotdsl import profile


@cbd.kernel
def copy_kernel(src, dst):
    slots = cbd.RingBuffer(
        cbd.MemLoc.UB,
        cbd.dtypes.float32,
        cbd.make_layout((1024,)),
        depth=1,
    )

    profile.trace_start("copy")
    for t in range(4):
        profile.trace_start("load")
        cbd.mem_copy(slots.next_write(), cbd.tile_slice(src, (1024,), (t,)))
        profile.trace_end()

        profile.trace_start("store")
        cbd.mem_copy(cbd.tile_slice(dst, (1024,), (t,)), slots.next_read())
        profile.trace_end()
    profile.trace_end()


@cbd.host
def run(src, dst):
    copy_kernel[1](src, dst)


def main():
    torch.npu.set_device(0)
    src = torch.arange(4096, dtype=torch.float32).npu()
    dst = torch.empty_like(src)
    run(src, dst)
    torch.npu.synchronize()
    torch.testing.assert_close(dst.cpu(), src.cpu(), rtol=0, atol=0)
    print("profile.trace_start example passed")


if __name__ == "__main__":
    main()
```

预期结果：

```text
profile.trace_start example passed
```

### 循环中的区间

将下面的示例保存为`trace_end_demo.py`。示例用`update`区间包围整个循环，每轮用`write`区间包围一次写入，依次关闭内层和外层区间，并在Host侧校验4个输出元素。

```python
import torch
import torch_npu
import cannbotdsl as cbd
from cannbotdsl import profile


@cbd.kernel
def update_kernel(output):
    profile.trace_start("update")
    for i in range(4):
        profile.trace_start("write")
        output[i] = cbd.dtypes.int32(i)
        profile.trace_end()  # 关闭本轮的 write 区间。
    profile.trace_end()      # 关闭 update 区间。


@cbd.host
def run(output):
    update_kernel[1](output)


def main():
    torch.npu.set_device(0)
    output = torch.full((4,), -1, dtype=torch.int32).npu()
    run(output)
    torch.npu.synchronize()
    expected = torch.arange(4, dtype=torch.int32)
    torch.testing.assert_close(output.cpu(), expected, rtol=0, atol=0)
    print("profile.trace_end example passed")


if __name__ == "__main__":
    main()
```

预期结果：

```text
profile.trace_end example passed
```

在路径实际执行、记录完整的前提下，同一个被采样核的SCALAR流水上，`update`对应1个完整区间，`write`对应4个完整区间。

### 采集和查看流水图

在已加载DSL和CANN环境的950PR/950DT机器上执行：

```bash
mkdir -p ./out_pipeline
npu-compute --section Pipeline --no-pack --export ./out_pipeline -- \
  python trace_range_demo.py
```

采集循环示例时，将命令中的脚本替换为`trace_end_demo.py`。

命令执行完成后，会在`./out_pipeline`下生成形如`report_<时间戳>_<标识>`的子目录，包含以下文件：

| 文件名 | 说明 |
| --- | --- |
| `PipeTrace.json` | 硬件BIU流水图数据（Trace Event JSON格式），包含被采样核各硬件流水活动以及`profile.trace_start`/`profile.trace_end`标记的命名区间，可使用支持该格式的流水查看工具（如`chrome://tracing`或MindStudio Insight）打开。 |
| `AiCoreOccupancy.json` | AI Core任务窗口与各核占用时间线数据（Trace Event JSON格式），记录算子启动、任务窗口及核执行占用情况。 |
| `summary.jsonl` | 算子级性能摘要与优化提示（JSON Lines格式），包含算子名称、核类型、任务耗时（`Task Duration(us)`）、Block Dim、工作频率、核并行利用率与均衡度等信息。 |
| `HardwareInfo.jsonl` | 采集环境的硬件配置信息（JSON Lines格式），包含Host CPU/内存/磁盘以及Device芯片型号、架构、AI Core核数与频率、HBM容量等。 |

打开`PipeTrace.json`查看流水图：对于嵌套复制示例，对被采到的AIV核，`load`区间对应SCALAR和MTE2，`store`区间对应SCALAR和MTE3，外层`copy`区间对应SCALAR、MTE2和MTE3。

其他流水或区间外的工作仍可能出现在图中；没有某个区间的边界，不代表相应流水在整个Kernel内没有执行。原始点记录也可能显示区间名称，观察区间次数时应与已配对区间分开统计。使用`npu-compute`采集时，建议在CPU侧构造输入数据后再通过`.npu()`拷贝到设备，避免额外NPU初始化算子干扰采集。
