# SIMD与SIMT混合编程

同一核函数可以用SIMD处理规整的批量计算，用SIMT处理逐线程索引或控制逻辑。外层Kernel共享Tensor和片上缓冲区，并安排数据在各计算阶段之间传递。

<span id="compute-s20"></span>
<span id="simd-simt混合编程"></span>

## 在同一核函数中组合计算区域

下面的SIMD区域向UB（Unified Buffer）缓冲区写入128个float32值；随后128个SIMT线程各读取一个元素，按线程编号0至127写入长度为128的 `float32` GM（Global Memory）输出Tensor。两个64元素的矢量存储共同覆盖整个缓冲区。

```python
import cannbotdsl as cbd
from cannbotdsl import Buffer, MemLoc, Tensor, dtypes, make_layout, vf
from cannbotdsl.ops.reg import full_mask, vdups, vstore


@cbd.kernel
def mixed_kernel(dst: Tensor):
    buf = Buffer(MemLoc.UB, dtypes.float32, make_layout((128,)))
    with vf(mode="simd"):
        mask = full_mask()
        value = vdups(1.0, dtypes.float32, mask=mask)
        vstore(buf, 0, value, mask)
        vstore(buf, 64, value, mask)
    with vf(mode="simt", thread=128):
        i = cbd.simt.thread_idx()[0]
        dst[i] = buf[i]


@cbd.host
def run_mixed(dst: Tensor):
    mixed_kernel[1](dst)  # 整数 block 数；线程宽度在 SIMT VF 中指定
```

Host用整数配置启动一个逻辑Block；`thread=128`为当前SIMT区域指定线程数。SIMD区域仍使用矢量寄存器和掩码，不按这128个线程执行。

## 搬运与计算的依赖

::: info 说明
本例的SIMD区域写入`buf`，随后SIMT区域读取`buf`。CANNBot-DSL根据受管理缓冲区的实际读写生成两区域之间的同步。SIMT线程分别读取不同元素，本例没有线程间数据交换；需要在线程间交换数据时，使用[线程协作与同步](../model/simt-cooperation.md)中的接口。
:::

例如，按数据块循环时可以组织为：

<figure class="guide-diagram guide-diagram--asc" tabindex="0" aria-label="输入搬入UB后分别执行SIMD与SIMT计算，再搬出结果。">

![输入搬入UB后分别执行SIMD与SIMT计算，再搬出结果。](../../figures/mixed-compute-flow.svg)

<figcaption>SIMD与SIMT计算的数据交接</figcaption>
</figure>

每个阶段保存并传递实际访问的Tensor；使用RingBuffer时，按处理顺序轮转各自的缓冲区。数据对象和依赖的基本规则见[Tensor与缓冲区](../model/data-organization/tensor-and-buffers.md)和[缓冲区自动同步](../model/memory-model.md)。双缓冲与预取安排见[片上存储复用与流水](./onchip-memory.md)。
