# Attention输出投影融合算子

本节以Attention输出投影融合算子为例，介绍矢量计算核（AIV）与矩阵计算核（AIC）如何协同完成逆旋转位置编码（逆RoPE）、量化和两次投影。

## 算子概述

Attention输出中，每个Token都有多个注意力头（Head）。本算子先对各个Head做逆旋转式位置嵌入（逆RoPE），再做两次投影：第一次在每个分组内合并多个Head，第二次将各组的结果投影到模型的输出维度。两次投影使用量化后的激活和权重进行矩阵乘法。

以17个Token、两个本地分组为例。每个Token有16个Head，每个Head有512个元素。每组的8个Head合起来是4096个元素，第一次投影把它们变成1024个元素。第二次投影读取两个组共2048个元素，得到5120个输出。因此，整个算子接收形状为`(17, 16, 512)`的BF16激活，返回形状为`(17, 5120)`的BF16结果。

AIV负责逆RoPE和量化，AIC负责矩阵乘法。第一次投影完成后，AIC将结果从L0C直接搬入AIV的UB。AIV在片上完成舍入和量化，省去将完整中间结果写回GM再读入的搬运。

下图以一个输出块为例。两次矩阵乘法共用同一套核内分块乘加逻辑。

![AIV量化输入，AIC完成组内投影，AIV再次量化，最后由AIC合并各组并输出。](../figures/attention-output-projection.svg)

实现分为三个文件。可以从Python接口开始读，先看它需要什么程序，再看Host怎样为这个程序划分任务，最后看设备怎样执行这些任务。

| 文件 | 主要职责 | 本节内容 |
| --- | --- | --- |
| [attn_epilogue.py](../../../../samples/attention/attn_epilogue/attn_epilogue.py) | 向应用提供算子，管理程序和本次调用的Tensor | [算子接口](#算子接口) |
| [attn_epilogue_tiling.py](../../../../samples/attention/attn_epilogue/attn_epilogue_tiling.py) | 根据输入规格和可用核数，确定分块和缓冲区配置 | [分块设计](#分块设计) |
| [attn_epilogue_kernel.py](../../../../samples/attention/attn_epilogue/attn_epilogue_kernel.py) | 根据Tiling启动核函数，完成两次投影 | [核函数实现](#核函数实现) |

## 算子接口

### 接收输入与返回结果

应用调用普通Python函数`attn_epilogue`，传入激活、两次投影的权重、权重的缩放因子和逆RoPE的正弦、余弦表。该函数调用本文件注册的PyTorch自定义算子`_attn_epilogue`，返回计算结果。

```python
from samples.attention.attn_epilogue.attn_epilogue import attn_epilogue

out = attn_epilogue(x, woa, wob, descale_woa, descale_wob, rope_sin, rope_cos)
```

#### 本例七个输入的规格（ND格式的FP8权重）

| 参数 | 本例的shape | 内容 |
| --- | --- | --- |
| `x` | `(17, 16, 512)` | BF16的Attention输出，依次按Token、Head和Head内的元素排列 |
| `woa`、`wob` | `(2, 1024, 4096)`、`(5120, 2048)` | 第一次和第二次投影的FP8权重。ND权重的末维是归约维度K |
| `descale_woa`、`descale_wob` | `(2, 1024, 64, 2)`、`(5120, 32, 2)` | 对应权重的E8M0缩放因子。沿K每32个元素共用一个因子，末维将相邻两个因子成对存放 |
| `rope_sin`、`rope_cos` | 均为`(17, 64)` | FP32的正弦表和余弦表，同一个Token的各个Head使用同一行 |

### 准备程序与工作空间

`_attn_epilogue`从实际输入读取shape、元素类型和存储格式，并查询当前执行流可用的AIC数量。它用这些信息向`_compile`取得两项结果：可调用程序`launch`，以及分配四个GM工作空间和最终输出所需的规格`gm_specs`。

![准备程序时，输入规格经Tiling和编译得到可调用程序。每次执行时，程序接收七个输入、四块工作空间和一个输出。](../figures/attention-projection-calls.svg)

`_compile`先调用`Tiling.select_kernel(shapes, dtypes, formats, block_num)`取得核函数类和分块参数，再为输入、工作空间及输出构造`TensorSpec`。随后，`cbd.compile(kernel_type(tiling).__call__, *specs)`返回针对这些规格的程序。执行时，接口按`gm_specs`分配两对工作空间。`gm_aq`和`gm_asc`保存第一次投影的量化激活及其缩放因子，`gm_yq`和`gm_ysc`为第二次投影保存相应的数据。最终输出单独分配在`gm_out`中。

> [!NOTE]哪些工作可以复用
> `_compile`使用Python标准库的`@cache`。输入规格、设备和可用的AIC数量相同时，再次调用可以直接取回`launch`和`gm_specs`，跳过Tiling计算和`cbd.compile`。每次执行仍使用本次分配的工作空间和输出。

### 注册算子与图模式调用

同一个Python接口既可以直接调用，也可以放进`torch.compile`编译的图中。以本节的17个Token为例，两种方式都返回形状为`(17, 5120)`的BF16 Tensor。区别在于，构图时PyTorch需要先知道这个输出的规格，才能继续处理使用它的下一步计算。

**导入模块时，注册自定义算子**。下面摘出本例ND权重对应的实现。可以从装饰器一直读到返回计算结果的语句。

```python
@torch.library.custom_op("cannbotdsl::attn_epilogue", mutates_args=(), device_types="npu")
def _attn_epilogue(
    x: torch.Tensor, woa: torch.Tensor, wob: torch.Tensor,
    descale_woa: torch.Tensor, descale_wob: torch.Tensor,
    rope_sin: torch.Tensor, rope_cos: torch.Tensor,
) -> torch.Tensor:
    shapes, dtypes, formats = _get_compile_params(x, woa, wob, descale_woa, descale_wob, rope_sin, rope_cos)
    stream = torch.npu.current_stream(x.device)
    launch, gm_specs = _compile(
        shapes, dtypes, formats, device=x.device,
        block_num=cbd.get_platform_info(stream=stream).cube_core_num,
    )
    gm_aq, gm_asc, gm_yq, gm_ysc, gm_out = (
        torch.empty(shape, dtype=dtype, device=x.device)
        for shape, dtype, _ in gm_specs
    )
    launch(x, woa, wob, descale_woa, descale_wob, rope_sin, rope_cos,
           gm_aq, gm_asc, gm_yq, gm_ysc, gm_out)
    return gm_out
```

`cannbotdsl::attn_epilogue`是PyTorch识别这个算子的名称。`device_types="npu"`将NPU输入关联到此实现，`mutates_args=()`声明七个输入均保持原值，结果写入新分配的输出。导入模块使这个算子可被调用，实际计算发生在传入Tensor之后。

**直接调用时，执行NPU实现**。调用方写`attn_epilogue(x, ...)`。这个公开函数把七个参数原样传给已注册的`_attn_epilogue`。PyTorch根据输入设备进入上面的NPU实现，由`launch`启动核函数，返回包含投影数值的`gm_out`。

**构图时，推导输出规格**。PyTorch跟踪公开函数时，在图中保留一次对`cannbotdsl::attn_epilogue`的调用。为了让后续节点知道会收到什么样的Tensor，样例在同一个算子上注册了下面的FakeTensor实现：

```python
@_attn_epilogue.register_fake
def _attn_epilogue_fake(x, woa, wob, descale_woa, descale_wob, rope_sin, rope_cos):
    return x.new_empty((x.shape[0], OUTPUT_DIM), dtype=torch.bfloat16)
```

行数取自输入`x.shape[0]`，列数取自算子定义的`OUTPUT_DIM=5120`，输出设备沿用`x`的设备。这些信息足以描述输出。构图时无需读取权重的数值，也无需执行两次矩阵乘法。[PyTorch自定义算子的图模式支持](https://docs.pytorch.org/tutorials/advanced/python_custom_ops.html)

**执行图时，计算真实结果**。样例测试将同一公开接口传给`torch.compile`。下面的`args`是调用方准备好的七个NPU Tensor：

```python
compiled = torch.compile(
    attn_epilogue,
    backend="npugraph_ex",
    fullgraph=True,
    dynamic=False,
    options={"clone_input": False},
)
result = compiled(*args)
```

`compiled(*args)`首次调用时按输入构图并执行。构图使用前面的输出推导，执行则由NPU完成投影。测试把返回的真实Tensor与参考实现逐元素比较，以验证图中的计算结果。

## 分块设计

### 确定矩阵和数据块的大小

`Tiling.select_kernel`在Host上读取激活的shape。第一维给出Token数`t`，第二维是Head数，每8个Head组成一个本地分组。两次投影沿用相同的行数M，矩阵的列数N和归约维度K则取决于本次投影：

| 投影 | M（行） | N（输出列） | K（每个输出的归约长度） |
| --- | --- | --- | --- |
| 第一次，每组独立计算 | 17 | 1024 | 4096 |
| 第二次，两组合并计算 | 17 | 5120 | 2048 |

Tiling选择行块大小`bm`和列块大小`bn`，使一个任务计算一个输出块。然后确定沿K每次把多少数据搬入L1，以及从L1取多大一段送入L0做乘加。列块越宽，同一段K对应的权重越多，选择K分块时也要考虑L0B的容量。

### 为各个AIC分配输出块

第一次投影要为每个组分别安排任务。`mm1_bns`保存各组的列块大小。每组的任务数等于行块数乘以列块数，依次累加便得到各组的任务编号范围：

```python
m_tiles = _ceil_div(t, bm)
mm1_tile_offsets = [0]
for bn in mm1_bns:
    group_tiles = m_tiles * _ceil_div(MM1_OUTPUT_DIM, bn)
    mm1_tile_offsets.append(mm1_tile_offsets[-1] + group_tiles)
```

例如，组1的第一个任务编号是`mm1_tile_offsets[1]`，结束边界是`mm1_tile_offsets[2]`。Tiling将这些边界与Block的任务范围一起交给核函数。核函数中的`_mm1_get_tile_position`用任务编号得到组号、起始行和起始列，从而找到属于该任务的数据。分配方法见[核间任务分配](../programming/model/tiling.md)。

### 确定工作空间大小和每个AIV接收的行数

同一份Tiling参数由两个文件使用。接口文件用`m_align16`确定GM工作空间的容量，核函数用`quant_y_recv_rows`确定第一次投影时每个AIV从AIC接收多少行。

| 参数 | 如何确定 | 在哪里使用 |
| --- | --- | --- |
| `m_align16` | 将Token数向上补齐到16的整数倍，本例为32 | 第一次量化时，每组在GM中预留32行。组0从第0行写起，组1从第32行写起，各写17行有效数据 |
| `quant_y_recv_rows` | 将第一次投影的行块`bm`平分给配对的两个AIV | 每个AIV根据自己的编号确定起始行，再用实际Token数裁剪尾块 |

## 核函数实现

### 从Host入口启动核函数

`AttnEpilogueKernel`在构造时保存Tiling参数。Host入口`__call__`接收算子接口传入的Tensor，通过`self.run[self.block_num]`启动核函数`run`。本例是Mix算子，`self.block_num`指定Block数量，每个Block包含一个AIC和两个AIV。

```python
@cbd.host
def __call__(self, x, woa, wob, descale_woa, descale_wob, rope_sin, rope_cos,
             gm_aq, gm_asc, gm_yq, gm_ysc, gm_out):
    self.run[self.block_num](
        x, woa, wob, descale_woa, descale_wob, rope_sin, rope_cos,
        gm_aq, gm_asc, gm_yq, gm_ysc, gm_out,
    )
```

`run`用三个主要的`@cbd.jit`函数组织计算：`_rope_run_with_quant_a`准备第一次投影的输入，`_mm1_run_with_quant_y`完成组内投影并量化其结果，`_mm2_run`完成第二次投影并写回输出。

### 逆RoPE与输入量化

核函数把输入行及对应的正弦、余弦值搬到UB，在SIMD区域内处理每个Head的最后64个元素。相邻的偶数、奇数位置组成一对。代码中`x`是这64个元素所在的FP32寄存器，`partner`保存配对元素的下标，`cr`和`sr`分别保存余弦值和正弦值。

```python
xc = cbd.reg.vmul(x, cr, mask=full)
xs = cbd.reg.vmul(cbd.reg.vgather_reg(x, partner), sr, mask=full)
even = cbd.reg.vadd(xc, xs, mask=full)
odd = cbd.reg.vsub(xc, xs, mask=full)
rotated = cbd.reg.vselect(even, odd, cond_mask=even_mask)
```

以一对元素`u, v`为例，偶数位置取`u × cos + v × sin`，奇数位置取`v × cos − u × sin`。两个结果都舍入为BF16并写回原来的UB位置。随后对整组激活做MX量化，沿K每32个元素生成一个缩放因子，将量化数据和因子分别写入`gm_aq`和`gm_asc`。

#### 缩放因子如何连续写入UB

一个寄存器中只需写出`even_mask`选中的缩放因子。各批共用写入状态`scale_store`，本批选中的字节接在上一批之后。

| 时机 | 核函数中的操作 |
| --- | --- |
| 循环开始前 | `scale_store = reg.vsqueeze_and_storeunalign_init(scales)` |
| 每批产生缩放因子后 | `reg.vsqueeze_and_storeunalign(scales, 0, scale_bytes, scale_store, mask=even_mask)` |
| 循环结束后 | `reg.vsqueeze_and_storeunalign_finalize(scales, 0, scale_store)`将暂存的字节写入UB |

### 组内投影与结果分区

第一次投影读取本组的激活和权重。数据先从GM搬入L1，再按本次K分块搬到L0A和L0B。下面的`l1_a_tile`、`l1_b_tile`是一对操作数切片，各自的`mx_scale`指定与这段K对应的缩放因子。

```python
cbd.mem_copy(l0a, l1_a_tile, options=cbd.copy_options(mx_scale=l1_a_scale_tile))
cbd.mem_copy(l0b, l1_b_tile, options=cbd.copy_options(mx_scale=l1_b_scale_tile))
cbd.matmul(
    l0c, l0a, l0b, init=l1_k_tile_idx == 0 and l0_k_tile_idx == 0,
    unit_flag=cbd.UnitFlagMode.ENABLE_UPDATE if last else cbd.UnitFlagMode.ENABLE_KEEP, mx_mode=True,
)
```

第一次处理这个输出块时，两个K分块编号均为0，`init=True`，乘积成为累加的起始值。后续K分块的乘积继续加到同一块L0C中，直到`last`标记的最后一次乘加。

第一次投影的FP32结果仍需量化。核函数通过Fixpipe将L0C的结果按行分给配对的两个AIV，直接搬入各自的UB。每个AIV根据子核编号计算起始行，再确定本次需要处理的行数。

```python
cbd.mem_copy(ub_y, l0c.partition(dim=0), options=cbd.copy_options(unit_flag=cbd.UnitFlagMode.ENABLE_UPDATE))
ub_y = self.quant_y_ub_fp32.next_read()
row += cbd.get_subblock_id() * self.quant_y_recv_rows
valid_rows = max(0, min(self.quant_y_recv_rows, self.t - row))
```

每个AIV按自己的起始行`row`和实际Token数`self.t`确定有效行数。它先将接收的结果舍入为BF16，再进行MX量化，将有效数据和缩放因子分别写入`gm_yq`和`gm_ysc`。组0写入第0～1023列，组1写入第1024～2047列。写完后，同一个Token的两个组已经排列在同一行。

> [!NOTE]尾块的有效行数
> 处理最后一个行块时，两个AIV都调用`next_read()`取得各自的UB缓冲区。如果某个核的起始行已超出本例17个Token的范围，该核的`valid_rows`为0，跳过本次GM写回。

### 第二次投影与结果写回

`_mm2_run`需要读取同一个Token的两个组。AIV完成`gm_yq`和`gm_ysc`的写入后，核函数通过核间同步通知AIC开始第二次投影。AIC沿2048个元素的K维执行分块乘加，复用第一次投影的计算函数。此时结果已是最终输出，可以直接从L0C写到GM。

下面的`out_tile`是本次任务负责的输出切片。`l0c`的逻辑形状取自该切片，因此最后一个输出块也只写回有效范围。

```python
out_tile = gm_out[row:row_end, col:col_end]
l0c = cbd.from_tensor(self.mm_l0c[0].next_write(), layout=cbd.make_layout(out_tile.shape))
self._mm_run_tile(
    gm_yq[row:row_end, None], wob, gm_ysc[row:row_end, None], descale_wob,
    l0c, 0, 0, col, is_first_tile_on_core,
)
cbd.mem_copy(out_tile, l0c, options=cbd.copy_options(unit_flag=cbd.UnitFlagMode.ENABLE_UPDATE))
```

搬出时，L0C的FP32累加结果转换为目标Tensor的BF16。各个AIC写完自己的切片，就得到了应用接收的`(17, 5120)`输出。

## 验证与交付

### 验证计算结果和图模式

使用相同的七个输入，分别执行融合算子和独立的参考实现。参考实现依次执行逆RoPE、量化、第一次投影、再量化和第二次投影，并保留第一次投影后的BF16舍入。测试将两个BF16输出按16位整数查看，逐元素比较位模式。从算子仓根目录可运行本节的17个Token尾块用例。[测试代码](../../../../test/attention/attn_epilogue/test_attn_epilogue.py)

```bash
python3 -m pytest -q 'test/attention/attn_epilogue/test_attn_epilogue.py::test_attn_epilogue[ng2_nd_tail]'
```

同一测试文件的`ng1_nz_t16`用例使用一个分组和NZ权重，分别检查直接调用、NPU图重放和`torch.compile`的输出。

### 导出预编译程序

向PyTorch注册算子后，应用就可以从源码调用它。要把某些输入规格的设备程序预先编译进wheel，还需要为CANNBot-DSL的打包工具提供一个导出入口。

**选择导出入口**。算子在`packaging/native/operators.json`中登记的`export`值是`"attn_epilogue"`。`cbd.aot.export("attn_epilogue")`将`export_attn_epilogue()`注册为同名的导出函数。构建时，打包工具按该名称调用此函数。[算子构建清单](../../../../packaging/native/operators.json)

**按发布规格准备程序**。以两个分组、17个Token、ND格式的FP8权重为例。导出函数根据配置得出激活的shape为`(17, 16, 512)`，再构造两次投影的权重、缩放因子和位置编码表的规格。它把七个输入的shape、类型、格式以及目标核数传给与运行时共用的`_compile`。这一步只需规格，无需创建真实输入或执行投影。导出函数在开始时清空`_compile`的Python缓存，使每种待发布规格都向构建工具提交编译请求。

### 构建并使用预编译算子包

默认导出规格没有包含本节的17个Token用例。要复现这次部署，可在算子仓根目录准备以下JSON配置`profiles.json`。示例中的28是验证设备可用的AIC数量，部署到其他设备时，取目标执行流的`cbd.get_platform_info(stream=torch.npu.current_stream()).cube_core_num`。

```json
{
  "attn_epilogue": [
    {"ng": 2, "tokens": [17], "weight_format": "nd", "block_num": 28}
  ]
}
```

将配置传给构建工具。生成的wheel包含上述三个Python模块、AI Core二进制和产物清单。按构建输出的wheel路径安装即可。[预编译算子包构建说明](../../../../packaging/README.md)

```bash
CANNBOTDSL_DS41_PROFILES="$PWD/profiles.json" python3 packaging/native/build.py --ops=attn_epilogue
```

**安装后执行**。应用从`ops`导入公开函数，仍传入相同的七个Tensor。对于wheel已包含的规格，启用预编译二进制产物查找后，运行时的`_compile`可以取得预编译程序，再由`launch`使用本次数据执行投影。部署验证可设置`CANNBOTDSL_BINARY_MODE=require`，确保本例匹配到wheel中的产物。

```python
from ops.attn_epilogue import attn_epilogue

out = attn_epilogue(x, woa, wob, descale_woa, descale_wob, rope_sin, rope_cos)
```

#### 用已安装的wheel验证一次完整调用

以下示例使用两个分组和17个Token。输入和权重均取1，正弦取0，余弦取1，逆RoPE保持输入值。第一次投影的每个结果为4096，第二次投影对2048个这样的值求和。因此可以直接检查最终结果。

```python
import torch
import torch_npu
from ops.attn_epilogue import attn_epilogue

x = torch.ones((17, 16, 512), dtype=torch.bfloat16, device="npu")
sin = x.new_zeros((17, 64), dtype=torch.float32)
cos = torch.ones_like(sin)

# 按 FP8 E4M3 格式量化两组权重，同时取得每组的缩放因子。
woa, sa = torch_npu.npu_dynamic_mx_quant(x.new_ones((2 * 1024, 4096)), dst_type=292)
wob, sb = torch_npu.npu_dynamic_mx_quant(x.new_ones((5120, 2048)), dst_type=292)
woa = woa.reshape(2, 1024, 4096)
sa = sa.view(torch.float8_e8m0fnu).reshape(2, 1024, 64, 2)
sb = sb.view(torch.float8_e8m0fnu)

out = attn_epilogue(x, woa, wob, sa, sb, sin, cos)
expected = torch.full((17, 5120), 4096 * 2048, dtype=torch.bfloat16)
torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)
```
