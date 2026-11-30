# Tiling参数计算与传递

确定分块方法后，可以将块大小、启动Block数等配置组织为Tiling参数。在Host侧根据输入规格和可用资源计算这些参数，再由核函数使用。

本节沿用前面的分块复制：每块最多128个`float32`元素，每个Block复用一块UB缓冲区。先使用普通Python函数计算配置，再用算子对象保存参数，通过Host函数启动核函数。

<span id="根据输入与资源计算配置"></span>

## 在Host侧计算Tiling参数

下面的`make_tiling`接收输入长度和可用Vector核数，先检查UB缓冲区的容量，再根据数据块数量确定启动Block数：

```python
import cannbotdsl as cbd


def make_tiling(length, available_blocks):
    if length <= 0 or available_blocks <= 0:
        raise ValueError("输入长度和可用核数须大于0")

    block_size = 128
    required_bytes = cbd.dtypes.float32.bytes_for(block_size)
    if required_bytes > cbd.get_mem_size("ub"):
        raise ValueError("所选分块超出UB容量")

    tile_count = (length + block_size - 1) // block_size
    block_num = min(available_blocks, tile_count)
    return {"block_size": block_size, "block_num": block_num}
```

例如，输入长度为1000、可用核数为4时，返回`{"block_size": 128, "block_num": 4}`。其中，128用于确定每次处理的数据量，4用于启动核函数；8个数据块分给4个Block处理。

::: info 说明
Tiling参数由算子按需定义。本例使用字典保存两个参数；矩阵或融合算子还可以保存各层矩阵块大小、缓冲深度和任务区间。
:::

<span id="将配置用于核函数"></span>

## 保存配置并用于核函数

下面的类在构造时保存Tiling参数。Host函数使用`self.block_num`设置启动规模，核函数使用`self.block_size`声明缓冲区、创建数据块切片，并组织数据搬入与写回。

<figure class="guide-diagram guide-diagram--compact guide-diagram--asc" tabindex="0" aria-label="Host侧生成Tiling参数，启动Block数用于Host函数，块大小用于核函数的缓冲区声明和分块">

![同一份Tiling配置中的block_num控制启动规模，block_size控制核内缓冲区和分块。](../../figures/tiling-parameter-usage.svg)

<figcaption>Tiling参数在Host函数与核函数中的使用</figcaption>
</figure>

下面的核函数按Block编号循环处理数据块。每轮根据输入切片的实际长度，取得UB中的有效范围，完成搬入和写回：

```python
class CopyKernel:
    def __init__(self, tiling):
        self.block_size = tiling["block_size"]
        self.block_num = tiling["block_num"]

    @cbd.host
    def __call__(self, x, out):
        self.run[self.block_num](x, out)

    @cbd.kernel
    def run(self, x, out):
        layout = cbd.make_layout((self.block_size,))
        buffer = cbd.Buffer(cbd.MemLoc.UB, x.dtype, layout)
        tile_count = cbd.ceil_div(x.shape[0], self.block_size)
        for t in cbd.range(cbd.get_block_idx(), tile_count, cbd.get_block_num()):
            src = cbd.tile_slice(x, (self.block_size,), (t,))
            dst = cbd.tile_slice(out, (self.block_size,), (t,))
            active = buffer[:src.shape[0],]
            cbd.mem_copy(active, src)
            cbd.mem_copy(dst, active)
```

<span id="确定参数的使用阶段"></span>

`block_size`用于生成当前配置下的缓冲区和循环。改变它时，需按新配置编译程序。每次调用时，输入和输出Tensor通过`x`、`out`传入。

::: info 说明
块大小决定缓冲区的容量，尾块的实际形状决定本次处理的有效范围。输入长度为1000时，最后一块的`src.shape[0]`为104；搬入和写回均使用这104个元素。
:::

## 编译并调用算子

调用前，已准备好位于当前NPU上的连续`float32` Tensor `x`和`out`，两者形状相同且非空。下面根据输入长度及当前可用Vector核数计算Tiling，再构造并编译算子：

```python
import torch

platform = cbd.get_platform_info(stream=torch.npu.current_stream(x.device))
tiling = make_tiling(x.shape[0], platform.vector_core_num)
op = CopyKernel(tiling)

spec = cbd.TensorSpec(tuple(x.shape), cbd.dtypes.float32)
program = cbd.compile(op.__call__, spec, spec)
program(x, out)
```

这里的[get_platform_info](../../../api/compilation/host/platform/get-platform-info.md)按输入 `x` 所在设备的当前执行流查询可用核数。相同输入规格和Tiling配置下，可以保留`program`，用于后续调用。

本例按输入形状编译。需要让同一份程序处理不同长度的输入时，可使用[参数规格与形状](../compilation/jit-arguments.md)声明动态维度。

## 使用运行时任务范围

任务起点与长度也可以由只读整数GM Tensor传入。以下片段写在Kernel中，offsets、lengths分别保存各Block的起点和长度，元素数量不少于启动Block数：

```python
block = cbd.get_block_idx()
begin = offsets[block]
count = lengths[block]
```

begin和count在设备执行时取得，用于后续的数据切片与处理循环。调用方需保证区间位于输入范围内，片上缓冲区容量及搬运要求仍按所选分块检查。
