# profile.mark

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

在Kernel中标记命名单点事件，用于在硬件流水图中定位关键执行节点（如数据搬运完成、阶段边界、循环迭代节点等）。`profile.mark(name, pipe=None)`默认标记当前核的全部硬件流水，也可通过`pipe`显式指定单条或多条流水。

与需要成对调用的[profile.trace_start和profile.trace_end](./profile_trace.md)不同，`profile.mark`为独立单点打点，无需配对关闭，可单独使用，也可与区间打点配合使用。

## 函数原型

```python
profile.mark(
    name: str,
    pipe: PIPE | str | tuple[PIPE | str, ...] | list[PIPE | str] | None = None,
) -> None
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `name` | 输入 | 必选，打点名称，非空编译期字符串。长度不超过1024字节（UTF-8编码），且仅允许包含ASCII字母（`A`–`Z`、`a`–`z`）、数字（`0`–`9`）以及`_`、`-`、`.`；不可包含空格、中文、反斜杠`\`、引号、控制字符或其他特殊字符。同一次编译涉及的所有Kernel共用名称集合，且与[profile.trace_start和profile.trace_end](./profile_trace.md)共享同一名称空间，合计最多支持256个不同名称；同名打点复用同一标识。 |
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

- 执行上下文：支持在AIC、AIV（SIMD算子，包括内部嵌套`vf(mode="simd")`或`vf(mode="simt")`的AIV算子）或MIX Kernel的标量代码中调用，也可在其调用的`@jit`辅助函数中使用；可在`vf`调用前后标记关键节点。Host代码、AI CPU Kernel、VF函数体内和纯SIMT Kernel不支持调用，编译期会直接拦截。
- 入参格式与名称校验：`profile.mark`须传入必选参数`name`，且仅支持`name`和`pipe`两个参数；缺少必选参数、多传参数、重复传参或传入未知关键字参数均会直接报错。`name`超长（超过1024字节）或包含ASCII字母、数字及`_`、`-`、`.`以外的字符时会在编译期报错。
- 流水与核型匹配：显式指定`pipe`时须与当前核类型匹配，各核型支持范围及传入非本核流水时的行为见下表。列表或元组中不可为空，也不可包含`cbd.PIPE.ALL`或`"PIPE_ALL"`（即使是单元素序列如`[cbd.PIPE.ALL]`或`("PIPE_ALL",)`也不允许）。
- AIC核`PIPE_MTE3`说明：在AIC核上，`cbd.PIPE.MTE3`（`"PIPE_MTE3"`）虽允许传入，但硬件上不会产生有效打点记录，流水图的Cube核（`cubecore`）中也不会展示`MTE3`轨道；如需观察AIC核的数据搬出节点，请使用`cbd.PIPE.FIXPIPE`（对应流水图中的`FIXP`），`cbd.PIPE.MTE3`仅在AIV核（`veccore`）中展示有效打点。
- SCALAR轨道同步展示说明：受硬件采集机制影响，即使通过`pipe`仅显式指定了非SCALAR流水（如`cbd.PIPE.M`、`cbd.PIPE.MTE2`、`cbd.PIPE.V`等），流水图的`SCALAR`轨道上仍会保底同步展示该单点的对应打点记录，属于正常现象。
- MIX Kernel行为：按核类型分别决定AIC与AIV两侧的生效范围，详细生效与解耦规则见下方表格及补充说明。
- 单点调用规则：`profile.mark`无需与`profile.trace_end`配对，不受代码块配对或嵌套限制，可在循环、条件分支以及`profile.trace_start`与`profile.trace_end`区间内部任意调用；同一名称可在多处重复调用。
- 名称数量与共用限制：同一次编译涉及的所有Kernel中，`profile.mark`与`profile.trace_start`共享最多256个不同名称的上限，超出上限会在编译期报错。
- 多Kernel场景：单次编译模块内包含多个Kernel时，编译和直接执行均正常，但当前`npu-compute --section Pipeline`仅支持采集首个Kernel，后续Kernel在采集中可能异常且不进入报告；使用`npu-compute`采集核内打点时，建议按单Kernel拆分采集。
- 硬件采样限制：流水图基于硬件采样机制生成，与用户启用的核数无直接关系；即使启用全部核，流水图最多展示6个采样Group的数据。高频或密集打点场景下会偶现漏掉部分打点记录，建议按需指定关注的`pipe`并适当控制打点频次。
- 性能与重编译：打点会对算子性能产生一定影响，建议仅在调测和性能分析阶段使用，生产环境移除相关打点调用并重新编译；增删标记、修改名称或调整`pipe`参数后，需重新编译并重新采集。

各核型支持显式指定的流水范围如下：

| 核类型 | 支持显式指定的流水 | 传入非本核流水时的行为 |
| --- | --- | --- |
| 纯AIC Kernel | `cbd.PIPE.S`、`cbd.PIPE.M`、`cbd.PIPE.MTE1`、`cbd.PIPE.MTE2`、`cbd.PIPE.MTE3`、`cbd.PIPE.FIXPIPE`（及对应字符串） | 编译期报错（如传入`cbd.PIPE.V`） |
| 纯AIV Kernel | `cbd.PIPE.S`、`cbd.PIPE.MTE2`、`cbd.PIPE.V`、`cbd.PIPE.MTE3`（及对应字符串） | 编译期报错（如传入`cbd.PIPE.M`、`cbd.PIPE.MTE1`、`cbd.PIPE.FIXPIPE`） |
| MIX Kernel | 上述全部流水 | 传单核专属流水时仅对应核生效，另一侧不生效；传跨核组合时AIC与AIV分别保留各自支持的流水 |

MIX Kernel下的生效与解耦规则补充如下：

- `profile.mark`仅按上述核型规则过滤保留本核支持的流水，不按是否包含计算或搬运进行空区间裁剪；未指定`pipe`（全流水）时会在AIC与AIV两侧分别保留各自支持的全部流水。
- 当`profile.mark`调用位于[profile.trace_start和profile.trace_end](./profile_trace.md)区间内部时，不会影响外层区间在某侧核上是否被裁剪（即使单点显式指定了某核专属流水，也不会使该侧原本无操作的空区间被保留，而该单点自身仍按自身`pipe`规则正常保留）。

## 调用示例

### 单独使用单点打点

将下面的示例保存为`mark_point_demo.py`。示例经UB分4块复制4096个FP32元素，在搬运起止位置使用默认全流水的`copy_begin`和`copy_done`单点打点，每块搬入、搬出完成后分别使用显式指定流水的`tile_loaded`和`tile_stored`标记关键节点，并在Host侧校验结果。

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

    profile.mark("copy_begin")
    for t in range(4):
        cbd.mem_copy(slots.next_write(), cbd.tile_slice(src, (1024,), (t,)))
        profile.mark("tile_loaded", pipe=cbd.PIPE.MTE2)

        cbd.mem_copy(cbd.tile_slice(dst, (1024,), (t,)), slots.next_read())
        profile.mark("tile_stored", pipe=(cbd.PIPE.S, cbd.PIPE.MTE3))
    profile.mark("copy_done")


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
    print("profile.mark example passed")


if __name__ == "__main__":
    main()
```

预期结果：

```text
profile.mark example passed
```

### 与区间打点配合使用

将下面的示例保存为`mark_with_trace_demo.py`。示例用默认全流水的`update`区间包围整个循环，在每轮标量写入后调用指定`"PIPE_S"`的`step_done`单点打点，并在Host侧校验输出结果。

```python
import torch
import torch_npu
import cannbotdsl as cbd
from cannbotdsl import profile


@cbd.kernel
def update_kernel(output):
    profile.trace_start("update")
    for i in range(4):
        output[i] = cbd.dtypes.int32(i)
        profile.mark("step_done", pipe="PIPE_S")
    profile.trace_end()


@cbd.host
def run(output):
    update_kernel[1](output)


def main():
    torch.npu.set_device(0)
    output = torch.zeros(32, dtype=torch.int32).npu()
    run(output)
    torch.npu.synchronize()
    expected = torch.zeros(32, dtype=torch.int32)
    expected[:4] = torch.arange(4, dtype=torch.int32)
    torch.testing.assert_close(output.cpu(), expected, rtol=0, atol=0)
    print("profile.mark with trace example passed")


if __name__ == "__main__":
    main()
```

预期结果：

```text
profile.mark with trace example passed
```

在路径实际执行、记录完整的前提下，同一个被采样核的SCALAR流水上，`update`对应1个完整区间，`step_done`对应4次单点打点（当前`npu-compute`版本默认按共享编号显示为`MarkStamp1`）。

### 采集和查看流水图

在已加载DSL和CANN环境的Ascend 950PR&950DT机器上，使用[npu-compute](https://gitcode.com/cann/asc-tools/blob/master/docs/zh/06_npu_compute.md)采集硬件流水图：

```bash
mkdir -p ./out_pipeline
npu-compute --section Pipeline --no-pack --export ./out_pipeline -- \
  python mark_point_demo.py
```

采集配合区间打点的示例时，将命令中的脚本替换为`mark_with_trace_demo.py`。

命令执行完成后，会在`./out_pipeline`下生成形如`report_<时间戳>_<标识>`的子目录，包含以下文件：

| 文件名 | 说明 |
| --- | --- |
| `PipeTrace.json` | 硬件BIU流水图数据（Trace Event JSON格式），包含被采样核各硬件流水活动以及`profile.mark`标记的单点打点记录，可使用支持该格式的流水查看工具（如`chrome://tracing`或MindStudio Insight）打开。 |
| `AiCoreOccupancy.json` | AI Core任务窗口与各核占用时间线数据（Trace Event JSON格式），记录算子启动、任务窗口及核执行占用情况。 |
| `summary.jsonl` | 算子级性能摘要与优化提示（JSON Lines格式），包含算子名称、核类型、任务耗时（`Task Duration(us)`）、Block Dim、工作频率、核并行利用率与均衡度等信息。 |
| `HardwareInfo.jsonl` | 采集环境的硬件配置信息（JSON Lines格式），包含Host CPU/内存/磁盘以及Device芯片型号、架构、AI Core核数与频率、HBM容量等。 |

打开`PipeTrace.json`查看流水图：对于单点打点示例，对被采到的AIV核，未指定`pipe`的`copy_begin`和`copy_done`对应当前AIV核的全部流水（SCALAR、MTE2、VECTOR和MTE3），显式指定流水的`tile_loaded`对应MTE2（受硬件机制影响，SCALAR轨道也会同步展示），`tile_stored`对应SCALAR和MTE3。

在当前`npu-compute`工具版本下，单点打点在`PipeTrace.json`中默认以`MarkStamp<编号>`形式展示（编号从0开始，与`profile.trace_start`按编译期名称首次出现顺序共享分配；例如单点打点示例中`copy_begin`、`tile_loaded`、`tile_stored`、`copy_done`依次对应`MarkStamp0`~`MarkStamp3`，配合区间打点示例中`update`占编号0、`step_done`对应`MarkStamp1`）；待支持单点名称解析的`npu-compute`版本合入后，可直接展示对应的自定义`name`。

其他流水或打点位置之外的指令仍可能出现在图中；单点打点仅标记执行经过的瞬时位置，不构成起止区间。使用`npu-compute`采集时，建议在CPU侧构造输入数据后再通过`.npu()`拷贝到设备，避免额外NPU初始化算子干扰采集。关于`npu-compute`的完整参数与报告解读，可参考[npu-compute工具使用指南](https://gitcode.com/cann/asc-tools/blob/master/docs/zh/06_npu_compute.md)。
