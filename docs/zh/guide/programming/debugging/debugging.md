# 功能调试与精度验证

<span id="第一层-构图期-print-——-验证「生成了什么样的kernel」"></span>
<span id="构图期调试-print"></span>
<span id="设备侧调试-cbd-print"></span>
<span id="第二层-设备侧打印与转储-——-验证「算出来对不对」"></span>
<span id="精度验证"></span>
<span id="精度不对时的四个嫌疑人"></span>
<span id="常见精度问题"></span>
<span id="精度问题排查"></span>
<span id="调试检查项"></span>
<span id="debugging-s0"></span>
<span id="排查顺序"></span>
<span id="compiler-options-s8"></span>
<span id="运行期的三层观察"></span>
<span id="运行时的三层观察"></span>
<span id="debugging-s1"></span>
<span id="code-generation-s4"></span>
<span id="print-与-cbd-print"></span>
<span id="compiler-options-s12"></span>
<span id="debugging-s2"></span>
<span id="compiler-options-s13"></span>
<span id="debugging-s3"></span>
<span id="支持范围"></span>
<span id="约束"></span>
<span id="结构化记录"></span>
<span id="debugging-s4"></span>
<span id="debugging-s5"></span>
<span id="测试组织"></span>
<span id="写测试的要点"></span>
<span id="独立的checker"></span>
<span id="独立参考校验"></span>
<span id="debugging-s6"></span>
<span id="同步与cache问题的排查"></span>
<span id="同步与缓存问题排查"></span>
<span id="debugging-s7"></span>
<span id="性能分析"></span>
<span id="debugging-s8"></span>
<span id="用msprof采集"></span>
<span id="python侧粗测"></span>
<span id="dsl内置的profiling入口"></span>
<span id="对比基线"></span>
<span id="debugging-s9"></span>
<span id="下一步"></span>
<span id="debugging-s10"></span>
<span id="编译期调试-print"></span>
<span id="第一层-编译期-print-——-验证「生成了什么样的kernel」"></span>
<span id="编译期调试-print-1"></span>
<span id="编译期错误"></span>
<span id="结果错误"></span>
<span id="寄存器数据检查-dump-reg"></span>
<span id="常见错误与定位"></span>
<span id="设备周期打点与源码归档"></span>

算子能够执行，但结果与预期不符时，先用一组可复现的输入和独立的参考实现比较，找到第一个出现差异的元素，再检查产生这个元素的搬运和计算。如果设备已经报告 AI Core Error，可直接[定位异常对应的 Python 代码](./ascendc-dump.md#定位-ai-core-error)。

<span id="选择检查位置"></span>

<span id="检查编译期配置"></span>

<span id="定位精度差异"></span>

## 从输出差异选择检查位置

<figure class="guide-diagram guide-diagram--asc">

![先对照参考结果确定出错范围，再沿输入搬入、计算、结果写回逐步检查。](../../figures/operator-debugging-flow.svg)

<figcaption>定位计算结果首次出现差异的位置</figcaption>
</figure>

| 输出表现 | 优先检查 |
| --- | --- |
| 只有最后一个数据块出错 | 查看尾块的实际长度，再检查搬运范围、参与计算的元素和写回范围 |
| 单核结果正确，多核结果出错 | 根据 Block 编号检查输入、输出切片，确认各核负责的范围 |
| 量化或类型转换后误差增大 | 比较转换前后的中间值，核对累加类型、缩放因子和舍入顺序 |

例如，复制 1000 个元素、每块最多处理 128 个元素时，最后一块应复制下标 896 至 999 的 104 个元素。如果前 896 个元素均正确，可以只检查最后一块。需要确认本次启动使用的分块配置时，可[保存输入与 Tiling 信息](./ascendc-dump.md#查看本次输入与分块)。

<span id="检查设备中间结果"></span>

<span id="检查寄存器结果"></span>

## 检查核函数中的中间结果

以单核矢量加法为例。输入 `x` 和 `y` 各有 64 个 `float32` 元素，`x` 依次为 0 至 63，`y` 的元素均为 1。要区分输入搬运和加法计算的问题，可以在搬入 UB 后查看输入，在 SIMD 加法后查看寄存器结果。

```python
import cannbotdsl as cbd
from cannbotdsl.ops import reg


@cbd.kernel
def add_debug(x, y, out):
    layout = cbd.make_layout((64,))
    a = cbd.Buffer(cbd.MemLoc.UB, x.dtype, layout)
    b = cbd.Buffer(cbd.MemLoc.UB, y.dtype, layout)
    c = cbd.Buffer(cbd.MemLoc.UB, out.dtype, layout)
    cbd.mem_copy(a, x)
    cbd.mem_copy(b, y)
    cbd.print("block=%lld", cbd.get_block_idx())
    cbd.dump_tensor(a, desc=10, dump_size=4)
    with cbd.vf(mode="simd"):
        mask, _ = reg.update_mask(64, elem_bits=32)
        total = reg.vadd(reg.vload(a), reg.vload(b), mask=mask)
        cbd.dump_reg(total, desc=20, dump_size=4)
        reg.vstore(c, 0, total, mask)
    cbd.mem_copy(out, c)


@cbd.host
def run(x, y, out):
    add_debug[1](x, y, out)
```

::: details 调用示例并验证输出
```python
import torch
import torch_npu

x = torch.arange(64, dtype=torch.float32, device="npu")
y = torch.ones_like(x)
out = torch.empty_like(x)
run(x, y, out)
torch.npu.synchronize()
torch.testing.assert_close(out.cpu(), x.cpu() + 1)
```
:::

| 核函数中的操作 | 在本例中查看什么 |
| --- | --- |
| `cbd.print("block=%lld", cbd.get_block_idx())` | 当前执行的 Block 编号。本例只启动一个 Block，输出为 `block=0` |
| `cbd.dump_tensor(a, desc=10, dump_size=4)` | 编号 10 标记搬入后的 UB 数据。前 4 个元素应为 `0, 1, 2, 3` |
| `cbd.dump_reg(total, desc=20, dump_size=4)` | 编号 20 标记加法后的寄存器数据。前 4 个元素应为 `1, 2, 3, 4` |

如果编号 10 的数据已经出错，先检查输入及其切片。如果两个输入都正确，编号 20 的结果也正确，而最终输出仍有差异，就继续检查从寄存器写入 UB、再从 UB 搬回 GM 的过程。

::: info 说明
示例中的格式化打印和两次转储由 CANN 运行库输出。调试脚本可在提交任务后等待当前设备执行完成，再查看输出。`dump_size` 以元素为单位。`dump_tensor` 读取连续的物理存储区间，查看 NZ 等分形格式时，应按对应布局解释元素顺序。
:::

需要在 Python 中按标签读取数据时，也可以在核函数内使用 `cbd.print(a, label="input_ub")`。这种形式会采集 Tensor；执行后可用 `cannbotdsl.core.diag.debug.get_debug_prints()` 读取结构化记录。格式化打印适合查看核号、索引等少量标量，原生转储适合查看指定位置的一段 Tensor 或寄存器数据。

<span id="验证最终结果"></span>

<span id="设备周期打点"></span>

## 验证修正后的结果

重新运行之前出错的输入，并覆盖完整块、尾块以及多核分工等相关情况。整数复制可以逐元素比较。浮点计算使用算子约定的误差范围；融合算子的参考实现应保留影响结果的量化、累加和舍入顺序。精度验证通过后，移除调试输出，再进行[性能测量与分析](./performance-measurement.md)。
