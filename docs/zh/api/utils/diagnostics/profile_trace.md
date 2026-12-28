# profile.trace_start和profile.trace_end

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

在Kernel中标记命名区间，用于在流水图中定位数据搬运、计算等阶段。`profile.trace_start(name, pipe=None)`打开名称为`name`的区间，默认标记当前核的全部硬件流水，也可通过`pipe`显式指定单条或多条流水；`profile.trace_end()`关闭当前代码块中最近打开且尚未关闭的区间。

## 函数原型

```python
profile.trace_start(
    name: str,
    pipe: PIPE | str | tuple[PIPE | str, ...] | list[PIPE | str] | None = None,
) -> None
profile.trace_end() -> None
```

## 参数说明

`profile.trace_start`的参数如下；`profile.trace_end`不接受任何位置参数或关键字参数。

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `name` | 输入 | 必选，区间名称，非空编译期字符串。长度不超过1024字节（UTF-8编码），且仅允许包含ASCII字母（`A`–`Z`、`a`–`z`）、数字（`0`–`9`）以及`_`、`-`、`.`；不可包含空格、中文、反斜杠`\`、引号、控制字符或其他特殊字符。同一次编译涉及的所有Kernel共用名称集合，且与[profile.mark](./profile_mark.md)共享同一名称空间，合计最多支持256个不同名称；同名区间或单点复用同一标识。 |
| `pipe` | 输入 | 可选，指定需要打点的硬件流水，默认值为`None`（标记当前核的全部硬件流水）。支持传入[PIPE](../../simd/data-structures/pipeline.md)枚举、流水名称字符串，或由两者组成的非空列表或元组，具体输入形式与限制见下表。 |

`pipe`参数的输入分类、生效行为与限制如下：

| 输入分类 | 输入示例 | 生效行为 | 限制说明 |
| --- | --- | --- | --- |
| 缺省或全流水 | `None`、`cbd.PIPE.ALL`、`"PIPE_ALL"` | 标记当前核支持的全部硬件流水 | 须直接传入，不可放入列表或元组中，也不可与单条流水组合传入 |
| 单条流水枚举 | `cbd.PIPE.M`、`cbd.PIPE.FIXPIPE`、`cbd.PIPE.V` | 仅标记指定的单条流水 | 须为当前核支持的流水 |
| 单条流水字符串 | `"PIPE_S"`、`"PIPE_V"`、`"PIPE_M"`、`"PIPE_MTE1"`、`"PIPE_MTE2"`、`"PIPE_MTE3"`、`"PIPE_FIX"`、`"PIPE_FIXPIPE"` | 仅标记指定的单条流水；`"PIPE_FIX"`与`"PIPE_FIXPIPE"`等价 | 区分大小写；须为当前核支持的流水 |
| 列表或元组组合 | `(cbd.PIPE.S, cbd.PIPE.MTE3)`、`["PIPE_M", cbd.PIPE.FIXPIPE]` | 同时标记指定的全部流水，重复项自动去重 | 不能为空序列；不可包含`cbd.PIPE.ALL`或`"PIPE_ALL"`（无论单独放入还是与其他流水混传均不允许） |

## 返回值说明

无返回值。

## 约束说明

- 执行上下文：支持在AIC、AIV（SIMD算子，包括内部嵌套`vf(mode="simd")`或`vf(mode="simt")`的AIV算子）或MIX Kernel的标量代码中调用，也可在其调用的`@jit`辅助函数中使用；可将标记放在`vf`调用外侧包围相应阶段。Host代码、AI CPU Kernel、VF函数体内和纯SIMT Kernel不支持调用，编译期会直接拦截。
- 入参格式与名称校验：`profile.trace_start`须传入必选参数`name`，且仅支持`name`和`pipe`两个参数；`profile.trace_end`不接受任何参数，缺少必选参数、多传参数、重复传参或传入未知关键字参数均会直接报错。`name`超长（超过1024字节）或包含ASCII字母、数字及`_`、`-`、`.`以外的字符时会在编译期报错。
- 流水与核型匹配：显式指定`pipe`时须与当前核类型匹配，各核型支持范围及传入非本核流水时的行为见下表。列表或元组中不可为空，也不可包含`cbd.PIPE.ALL`或`"PIPE_ALL"`（即使是单元素序列如`[cbd.PIPE.ALL]`或`("PIPE_ALL",)`也不允许）。
- AIC核`PIPE_MTE3`说明：在AIC核上，`cbd.PIPE.MTE3`（`"PIPE_MTE3"`）虽允许传入，但硬件上不会产生有效打点记录，流水图的Cube核（`cubecore`）中也不会展示`MTE3`轨道；如需观察AIC核的数据搬出阶段，请使用`cbd.PIPE.FIXPIPE`（对应流水图中的`FIXP`），`cbd.PIPE.MTE3`仅在AIV核（`veccore`）中展示有效打点。
- SCALAR轨道同步展示说明：受硬件采集机制影响，即使通过`pipe`仅显式指定了非SCALAR流水（如`cbd.PIPE.M`、`cbd.PIPE.MTE2`、`cbd.PIPE.V`等），流水图的`SCALAR`轨道上仍会保底同步展示该区间的对应打点记录，属于正常现象。
- MIX Kernel行为：按核类型分别决定AIC与AIV两侧的生效范围，详细生效与裁剪规则见下方表格及补充说明。
- 多Kernel场景：单次编译模块内包含多个Kernel时，编译和直接执行均正常，但当前`npu-compute --section Pipeline`仅支持采集首个Kernel，后续Kernel在采集中可能异常且不进入报告；使用`npu-compute`采集核内打点时，建议按单Kernel拆分采集。
- 块内成对匹配：起点与终点必须在同一个结构化代码块内成对出现，不允许跨代码块关闭或在无未关闭起点时调用`profile.trace_end()`。允许在循环外包围整个循环，或在同一个循环体、条件分支体内配对。
- 区间嵌套规则：不同名称的区间支持嵌套，按后打开先关闭的顺序配对；同名区间未关闭前不能再次打开，关闭后可重复使用。
- 硬件采样限制：流水图基于硬件采样机制生成，与用户启用的核数无直接关系；即使启用全部核，流水图最多展示6个采样Group的数据。高频或密集打点场景下会偶现漏掉部分打点区间，建议按需指定关注的`pipe`、适当控制打点数量并扩大区间粒度。
- 性能与重编译：打点会对算子性能产生一定影响，建议仅在调测和性能分析阶段使用，生产环境移除相关打点调用并重新编译；增删标记、修改名称或调整`pipe`参数后，需重新编译并重新采集。

各核型支持显式指定的流水范围如下：

| 核类型 | 支持显式指定的流水 | 传入非本核流水时的行为 |
| --- | --- | --- |
| 纯AIC Kernel | `cbd.PIPE.S`、`cbd.PIPE.M`、`cbd.PIPE.MTE1`、`cbd.PIPE.MTE2`、`cbd.PIPE.MTE3`、`cbd.PIPE.FIXPIPE`（及对应字符串） | 编译期报错（如传入`cbd.PIPE.V`） |
| 纯AIV Kernel | `cbd.PIPE.S`、`cbd.PIPE.MTE2`、`cbd.PIPE.V`、`cbd.PIPE.MTE3`（及对应字符串） | 编译期报错（如传入`cbd.PIPE.M`、`cbd.PIPE.MTE1`、`cbd.PIPE.FIXPIPE`） |
| MIX Kernel | 上述全部流水 | 传单核专属流水时仅对应核生效，另一侧不生效；传跨核组合时AIC与AIV分别保留各自支持的流水 |

MIX Kernel下的裁剪规则补充如下：

- 若某侧核（AIC或AIV）未指定`pipe`（全流水），或按核过滤后仅保留双核共享流水（`cbd.PIPE.S`、`cbd.PIPE.MTE2`、`cbd.PIPE.MTE3`），当该侧核未参与区间内的执行时，该侧的区间打点会被自动裁剪。
- 若某侧核按核过滤后包含该核专属流水（AIC的`cbd.PIPE.M`/`cbd.PIPE.MTE1`/`cbd.PIPE.FIXPIPE`或AIV的`cbd.PIPE.V`），即使该侧核未参与区间内的计算或搬运，该侧的打点仍会保留。
- 区间内部调用[profile.mark](./profile_mark.md)不会改变上述区间裁剪规则。

## 调用示例

### 嵌套区间与指定流水

将下面的示例保存为`trace_range_demo.py`。示例经UB分4块复制4096个FP32元素，用默认全流水的外层`copy`区间包围整个搬运过程，每块分别用显式指定流水的`load`和`store`区间标记搬入、搬出，并在Host侧校验结果。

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
        profile.trace_start("load", pipe=cbd.PIPE.MTE2)
        cbd.mem_copy(slots.next_write(), cbd.tile_slice(src, (1024,), (t,)))
        profile.trace_end()

        profile.trace_start("store", pipe=(cbd.PIPE.S, cbd.PIPE.MTE3))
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

将下面的示例保存为`trace_end_demo.py`。示例用默认全流水的`update`区间包围整个循环，每轮用指定`"PIPE_S"`的`write`区间包围一次标量写入，依次关闭内层和外层区间，并在Host侧校验4个输出元素。

```python
import torch
import torch_npu
import cannbotdsl as cbd
from cannbotdsl import profile


@cbd.kernel
def update_kernel(output):
    profile.trace_start("update")
    for i in range(4):
        profile.trace_start("write", pipe="PIPE_S")
        output[i] = cbd.dtypes.int32(i)
        profile.trace_end()  # 关闭本轮的write区间。
    profile.trace_end()      # 关闭update区间。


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

在已加载DSL和CANN环境的Ascend 950PR&950DT机器上，使用[npu-compute](https://gitcode.com/cann/asc-tools/blob/master/docs/zh/06_npu_compute.md)采集硬件流水图：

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

打开`PipeTrace.json`查看流水图：对于嵌套复制示例，对被采到的AIV核，未指定`pipe`的外层`copy`区间对应当前AIV核的全部流水（SCALAR、MTE2、VECTOR和MTE3），显式指定流水的`load`区间对应MTE2（受硬件机制影响，SCALAR轨道也会同步展示），`store`区间对应SCALAR和MTE3。

其他流水或区间外的工作仍可能出现在图中；没有某个区间的边界，不代表相应流水在整个Kernel内没有执行。原始点记录也可能显示区间名称，观察区间次数时应与已配对区间分开统计。使用`npu-compute`采集时，建议在CPU侧构造输入数据后再通过`.npu()`拷贝到设备，避免额外NPU初始化算子干扰采集。关于`npu-compute`的完整参数与报告解读，可参考[npu-compute工具使用指南](https://gitcode.com/cann/asc-tools/blob/master/docs/zh/06_npu_compute.md)。
