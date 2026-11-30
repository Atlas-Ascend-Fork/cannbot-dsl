# Attention输出投影融合算子

<span id="两次投影分别计算什么"></span>

## 算子概述

Attention 输出中，每个 Token 都有多个注意力头（Head）。本算子先对各个 Head 做逆旋转位置编码（逆 RoPE），再做两次投影：第一次在每个分组内合并多个 Head，第二次将各组的结果投影到模型的输出维度。两次投影使用量化后的激活和权重进行矩阵乘法。

以 17 个 Token、两个本地分组为例。每个 Token 有 16 个 Head，每个 Head 有 512 个元素。每组的 8 个 Head 合起来是 4096 个元素，第一次投影把它们变成 1024 个元素。第二次投影读取两个组共 2048 个元素，得到 5120 个输出。因此，整个算子接收形状为 `(17, 16, 512)` 的 BF16 激活，返回形状为 `(17, 5120)` 的 BF16 结果。

下图沿着激活数据展示这两次投影。Vector 核负责逆 RoPE 和量化，Cube 核负责矩阵乘法。融合的关键在第一次投影完成时：Cube 将结果从 L0C 直接交给 Vector 的 UB，Vector 在片上完成舍入和量化，省去将完整中间结果写回 GM 再读入的搬运。

<figure class="guide-diagram" tabindex="0" aria-label="Attention 输出投影中 Vector 与 Cube 的计算顺序和数据流向">

![Vector 量化输入，Cube 完成组内投影，Vector 再次量化，最后由 Cube 合并各组并输出。](../figures/attention-output-projection.svg)

<figcaption>沿着一个输出块看数据流。两次矩阵乘法共用同一套核内分块乘加逻辑。</figcaption>
</figure>

实现分为三个文件。可以从 Python 接口开始读，先看它需要什么程序，再看 Host 怎样为这个程序划分任务，最后看设备怎样执行这些任务。

| 文件 | 主要职责 | 本节内容 |
| --- | --- | --- |
| [attn_epilogue.py](https://gitcode.com/cann/cannbot-dsl/blob/master/samples/attention/attn_epilogue/attn_epilogue.py) | 向应用提供算子，管理程序和本次调用的 Tensor | [算子接口](#算子接口) |
| [attn_epilogue_tiling.py](https://gitcode.com/cann/cannbot-dsl/blob/master/samples/attention/attn_epilogue/attn_epilogue_tiling.py) | 根据输入规格和可用核数，确定分块和缓冲区配置 | [分块设计](#分块设计) |
| [attn_epilogue_kernel.py](https://gitcode.com/cann/cannbot-dsl/blob/master/samples/attention/attn_epilogue/attn_epilogue_kernel.py) | 根据 Tiling 启动核函数，完成两次投影 | [核函数实现](#核函数实现) |

<span id="从-python-接口到核函数"></span>

<span id="operator-interface"></span>

## 算子接口

### 接收输入与返回结果

应用调用普通 Python 函数 `attn_epilogue`，传入激活、两次投影的权重、权重的缩放因子和逆 RoPE 的正弦、余弦表。该函数调用本文件注册的 PyTorch 自定义算子 `_attn_epilogue`，返回计算结果。

```python
from samples.attention.attn_epilogue.attn_epilogue import attn_epilogue

out = attn_epilogue(x, woa, wob, descale_woa, descale_wob, rope_sin, rope_cos)
```

::: details 本例七个输入的规格（ND 格式的 FP8 权重）

| 参数 | 本例的 shape | 内容 |
| --- | --- | --- |
| `x` | `(17, 16, 512)` | BF16 的 Attention 输出，依次按 Token、Head 和 Head 内的元素排列 |
| `woa`、`wob` | `(2, 1024, 4096)`、`(5120, 2048)` | 第一次和第二次投影的 FP8 权重。ND 权重的末维是归约维度 K |
| `descale_woa`、`descale_wob` | `(2, 1024, 64, 2)`、`(5120, 32, 2)` | 对应权重的 E8M0 缩放因子。沿 K 每 32 个元素共用一个因子，末维将相邻两个因子成对存放 |
| `rope_sin`、`rope_cos` | 均为 `(17, 64)` | FP32 的正弦表和余弦表，同一个 Token 的各个 Head 使用同一行 |

:::

### 准备程序与工作空间

`_attn_epilogue` 从实际输入读取 shape、元素类型和存储格式，并查询当前执行流可用的 Cube 核数。它用这些信息向 `_compile` 取得两项结果：可调用程序 `launch`，以及分配四个 GM 工作空间和最终输出所需的规格 `gm_specs`。

<figure class="guide-diagram" tabindex="0" aria-label="算子的编译和执行">

![准备程序时，输入规格经 Tiling 和编译得到可调用程序。每次执行时，程序接收七个输入、四块工作空间和一个输出。](../figures/attention-projection-calls.svg)

<figcaption>输入规格用于准备程序，输入数据和工作空间用于本次执行。</figcaption>
</figure>

`_compile` 先调用 `Tiling.select_kernel(shapes, dtypes, formats, block_num)` 取得核函数类和分块参数，再为输入、工作空间及输出构造 `TensorSpec`。随后，`cbd.compile(kernel_type(tiling).__call__, *specs)` 返回针对这些规格的程序。执行时，接口按 `gm_specs` 分配两对工作空间。`gm_aq` 和 `gm_asc` 保存第一次投影的量化激活及其缩放因子，`gm_yq` 和 `gm_ysc` 为第二次投影保存相应的数据。最终输出单独分配在 `gm_out` 中。

::: info 哪些工作可以复用
`_compile` 使用 Python 标准库的 `@cache`。输入规格、设备和可用 Cube 核数相同时，再次调用可以直接取回 `launch` 和 `gm_specs`，跳过 Tiling 计算和 `cbd.compile`。每次执行仍使用本次分配的工作空间和输出。
:::

<span id="图模式注册与预编译导出"></span>

### 注册算子与图模式调用

同一个 Python 接口既可以直接调用，也可以放进 `torch.compile` 编译的图中。以本节的 17 个 Token 为例，两种方式都返回形状为 `(17, 5120)` 的 BF16 Tensor。区别在于，构图时 PyTorch 需要先知道这个输出的规格，才能继续处理使用它的下一步计算。

**导入模块时，注册自定义算子。** 下面摘出本例 ND 权重对应的实现。可以从装饰器一直读到返回计算结果的语句。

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

`cannbotdsl::attn_epilogue` 是 PyTorch 识别这个算子的名称。`device_types="npu"` 将 NPU 输入关联到此实现，`mutates_args=()` 声明七个输入均保持原值，结果写入新分配的输出。导入模块使这个算子可被调用，实际计算发生在传入 Tensor 之后。

**直接调用时，执行 NPU 实现。** 调用方写 `attn_epilogue(x, ...)`。这个公开函数把七个参数原样传给已注册的 `_attn_epilogue`。PyTorch 根据输入设备进入上面的 NPU 实现，由 `launch` 启动核函数，返回包含投影数值的 `gm_out`。

**构图时，推导输出规格。** PyTorch 跟踪公开函数时，在图中保留一次对 `cannbotdsl::attn_epilogue` 的调用。为了让后续节点知道会收到什么样的 Tensor，样例在同一个算子上注册了下面的 FakeTensor 实现：

```python
@_attn_epilogue.register_fake
def _attn_epilogue_fake(x, woa, wob, descale_woa, descale_wob, rope_sin, rope_cos):
    return x.new_empty((x.shape[0], OUTPUT_DIM), dtype=torch.bfloat16)
```

行数取自输入 `x.shape[0]`，列数取自算子定义的 `OUTPUT_DIM=5120`，输出设备沿用 `x` 的设备。这些信息足以描述输出。构图时无需读取权重的数值，也无需执行两次矩阵乘法。[PyTorch 自定义算子的图模式支持](https://docs.pytorch.org/tutorials/advanced/python_custom_ops.html)

**执行图时，计算真实结果。** 样例测试将同一公开接口传给 `torch.compile`。下面的 `args` 是调用方准备好的七个 NPU Tensor：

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

`compiled(*args)` 首次调用时按输入构图并执行。构图使用前面的输出推导，执行则由 NPU 完成投影。测试把返回的真实 Tensor 与参考实现逐元素比较，以验证图中的计算结果。

<span id="如何分块"></span>

<span id="tiling-design"></span>

## 分块设计

### 确定矩阵和数据块的大小

`Tiling.select_kernel` 在 Host 上读取激活的 shape。第一维给出 Token 数 `t`，第二维是 Head 数，每 8 个 Head 组成一个本地分组。两次投影沿用相同的行数 M，矩阵的列数 N 和归约维度 K 则取决于本次投影：

| 投影 | M（行） | N（输出列） | K（每个输出的归约长度） |
| --- | --- | --- | --- |
| 第一次，每组独立计算 | 17 | 1024 | 4096 |
| 第二次，两组合并计算 | 17 | 5120 | 2048 |

Tiling 选择行块大小 `bm` 和列块大小 `bn`，使一个任务计算一个输出块。然后确定沿 K 每次把多少数据搬入 L1，以及从 L1 取多大一段送入 L0 做乘加。列块越宽，同一段 K 对应的权重越多，选择 K 分块时也要考虑 L0B 的容量。

### 为各个 Block 分配输出块

第一次投影要为每个组分别安排任务。`mm1_bns` 保存各组的列块大小。每组的任务数等于行块数乘以列块数，依次累加便得到各组的任务编号范围：

```python
m_tiles = _ceil_div(t, bm)
mm1_tile_offsets = [0]
for bn in mm1_bns:
    group_tiles = m_tiles * _ceil_div(MM1_OUTPUT_DIM, bn)
    mm1_tile_offsets.append(mm1_tile_offsets[-1] + group_tiles)
```

例如，组 1 的第一个任务编号是 `mm1_tile_offsets[1]`，结束边界是 `mm1_tile_offsets[2]`。Tiling 将这些边界与 Block 的任务范围一起交给核函数。核函数中的 `_mm1_get_tile_position` 用任务编号得到组号、起始行和起始列，从而找到属于该任务的数据。[多核并行与数据分块](../programming/model/tiling.md)

### 确定工作空间和核间交接的行数

同一份 Tiling 参数由两个文件使用。接口文件用 `m_align16` 确定 GM 工作空间的容量，核函数用 `quant_y_recv_rows` 确定第一次投影时每个 Vector 核从 Cube 接收多少行。

| 参数 | 如何确定 | 在哪里使用 |
| --- | --- | --- |
| `m_align16` | 将 Token 数向上补齐到 16 的整数倍，本例为 32 | 第一次量化时，每组在 GM 中预留 32 行。组 0 从第 0 行写起，组 1 从第 32 行写起，各写 17 行有效数据 |
| `quant_y_recv_rows` | 将第一次投影的行块 `bm` 平分给配对的两个 Vector 核 | 每个 Vector 核根据自己的编号确定起始行，再用实际 Token 数裁剪尾块 |

<span id="在-cube-和-vector-之间传递数据"></span>

<span id="kernel-implementation"></span>

## 核函数实现

### 启动混合核函数

`AttnEpilogueKernel` 在构造时保存 Tiling 参数。`__call__` 是 `@cbd.host` 入口，它接收接口文件传入的 Tensor，用 `self.block_num` 指定启动的 Block 数，执行 `@cbd.kernel` 定义的 `run`。

```python
@cbd.host
def __call__(self, x, woa, wob, descale_woa, descale_wob, rope_sin, rope_cos,
             gm_aq, gm_asc, gm_yq, gm_ysc, gm_out):
    self.run[self.block_num](
        x, woa, wob, descale_woa, descale_wob, rope_sin, rope_cos,
        gm_aq, gm_asc, gm_yq, gm_ysc, gm_out,
    )
```

`run` 用三个主要的 `@cbd.jit` 函数组织计算：`_rope_run_with_quant_a` 准备第一次投影的输入，`_mm1_run_with_quant_y` 完成组内投影并量化其结果，`_mm2_run` 完成第二次投影并写回输出。

### 逆 RoPE 与输入量化

核函数把输入行及对应的正弦、余弦值搬到 UB，在 SIMD 区域内处理每个 Head 的最后 64 个元素。相邻的偶数、奇数位置组成一对。代码中 `x` 是这 64 个元素所在的 FP32 寄存器，`partner` 保存配对元素的下标，`cr` 和 `sr` 分别保存余弦值和正弦值。

```python
xc = reg.vmul(x, cr, mask=full)
xs = reg.vmul(reg.vgather_reg(x, partner), sr, mask=full)
even = reg.vadd(xc, xs, mask=full)
odd = reg.vsub(xc, xs, mask=full)
rotated = reg.vselect(even, odd, cond_mask=even_mask)
```

以一对元素 `u, v` 为例，偶数位置取 `u × cos + v × sin`，奇数位置取 `v × cos − u × sin`。两个结果都舍入为 BF16 并写回原来的 UB 位置。随后对整组激活做 MX 量化，沿 K 每 32 个元素生成一个缩放因子，将量化数据和因子分别写入 `gm_aq` 和 `gm_asc`。

::: details 缩放因子如何连续写入 UB
一个寄存器中只需写出 `even_mask` 选中的缩放因子。各批共用写入状态 `scale_store`，本批选中的字节接在上一批之后。

| 时机 | 核函数中的操作 |
| --- | --- |
| 循环开始前 | `scale_store = reg.vsqueeze_and_storeunalign_init(scales)` |
| 每批产生缩放因子后 | `reg.vsqueeze_and_storeunalign(scales, 0, scale_bytes, scale_store, mask=even_mask)` |
| 循环结束后 | `reg.vsqueeze_and_storeunalign_finalize(scales, 0, scale_store)` 将暂存的字节写入 UB |

:::

### 组内投影与片上交接

第一次投影读取本组的激活和权重。数据先从 GM 搬入 L1，再按本次 K 分块搬到 L0A 和 L0B。下面的 `l1_a_tile`、`l1_b_tile` 是一对操作数切片，各自的 `mx_scale` 指定与这段 K 对应的缩放因子。

```python
cbd.mem_copy(l0a, l1_a_tile, options=cbd.copy_options(mx_scale=l1_a_scale_tile))
cbd.mem_copy(l0b, l1_b_tile, options=cbd.copy_options(mx_scale=l1_b_scale_tile))
cbd.matmul(
    l0c, l0a, l0b, init=l1_k_tile_idx == 0 and l0_k_tile_idx == 0,
    unit_flag=3 if last else 2, mx_mode=True,
)
```

第一次处理这个输出块时，两个 K 分块编号均为 0，`init=True`，乘积成为累加的起始值。后续 K 分块的乘积继续加到同一块 L0C 中，直到 `last` 标记的最后一次乘加。

第一次投影的 FP32 结果仍需量化。核函数通过 Fixpipe 将 L0C 的结果按行分给配对的两个 Vector 核，直接搬入各自的 UB。下面是交接中的关键操作：

```python
cbd.mem_copy(ub_y, l0c.partition(dim=0), options=cbd.copy_options(unit_flag=3))
ub_y = self.quant_y_ub_fp32.next_read()
row += cbd.get_subblock_id() * self.quant_y_recv_rows
valid_rows = max(0, min(self.quant_y_recv_rows, self.t - row))
```

每个 Vector 核按自己的起始行 `row` 和实际 Token 数 `self.t` 确定有效行数。它先将接收的结果舍入为 BF16，再进行 MX 量化，将有效数据和缩放因子分别写入 `gm_yq` 和 `gm_ysc`。组 0 写入第 0～1023 列，组 1 写入第 1024～2047 列。写完后，同一个 Token 的两个组已经排列在同一行。

::: info 尾块的缓冲区交接
两个 Vector 核都要领取各自的缓冲区。处理最后一个行块时，其中一侧可能已经超出 17 个 Token 的范围。该侧仍完成缓冲区交接，`valid_rows` 为 0，本次无需向 GM 写入数据。
:::

### 第二次投影与结果写回

`_mm2_run` 需要读取同一个 Token 的两个组。Vector 完成 `gm_yq` 和 `gm_ysc` 的写入后，核函数通过核间同步通知 Cube 开始第二次投影。Cube 沿 2048 个元素的 K 维执行分块乘加，复用第一次投影的计算函数。此时结果已是最终输出，可以直接从 L0C 写到 GM。

下面的 `out_tile` 是本次任务负责的输出切片。`l0c` 的逻辑形状取自该切片，因此最后一个输出块也只写回有效范围。

```python
out_tile = gm_out[row:row_end, col:col_end]
l0c = cbd.from_tensor(self.mm_l0c[0].next_write(), layout=cbd.make_layout(out_tile.shape))
self._mm_run_tile(
    gm_yq[row:row_end, None], wob, gm_ysc[row:row_end, None], descale_wob,
    l0c, 0, 0, col, is_first_tile_on_core,
)
cbd.mem_copy(out_tile, l0c, options=cbd.copy_options(unit_flag=3))
```

搬出时，L0C 的 FP32 累加结果转换为目标 Tensor 的 BF16。各个 Block 写完自己的切片，就得到了应用接收的 `(17, 5120)` 输出。

<span id="调用与验证"></span>

## 验证与交付

### 验证计算结果和图模式

使用相同的七个输入，分别执行融合算子和独立的参考实现。参考实现依次执行逆 RoPE、量化、第一次投影、再量化和第二次投影，并保留第一次投影后的 BF16 舍入。测试将两个 BF16 输出按 16 位整数查看，逐元素比较位模式。从算子仓根目录可运行本节的 17 个 Token 尾块用例。[测试代码](https://gitcode.com/cann/cannbot-dsl/blob/master/test/attention/attn_epilogue/test_attn_epilogue.py)

```bash
python3 -m pytest -q 'test/attention/attn_epilogue/test_attn_epilogue.py::test_attn_epilogue[ng2_nd_tail]'
```

同一测试文件的 `ng1_nz_t16` 用例使用一个分组和 NZ 权重，分别检查直接调用、NPU 图重放和 `torch.compile` 的输出。

### 导出预编译程序

向 PyTorch 注册算子后，应用就可以从源码调用它。要把某些输入规格的设备程序预先编译进 wheel，还需要为 CANNBot-DSL 的打包工具提供一个导出入口。

**选择导出入口。** 算子在 `packaging/native/operators.json` 中登记的 `export` 值是 `"attn_epilogue"`。接口文件用同名的 `@export("attn_epilogue")` 标记 `export_attn_epilogue()`。构建这个算子时，打包工具按该名称找到并调用导出函数。[算子构建清单](https://gitcode.com/cann/cannbot-dsl/blob/master/packaging/native/operators.json)

**按发布规格准备程序。** 以两个分组、17 个 Token、ND 格式的 FP8 权重为例。导出函数根据配置得出激活的 shape 为 `(17, 16, 512)`，再构造两次投影的权重、缩放因子和位置编码表的规格。它把七个输入的 shape、类型、格式以及目标核数传给与运行时共用的 `_compile`。这一步只需规格，无需创建真实输入或执行投影。导出函数在开始时清空 `_compile` 的 Python 缓存，使每种待发布规格都向构建工具提交编译请求。

<span id="构建和使用-native-算子包"></span>

### 构建并使用 Native 算子包

默认导出规格没有包含本节的 17 个 Token 用例。要复现这次部署，可在算子仓根目录准备以下 JSON 配置 `profiles.json`。示例中的 28 是验证设备可用的 Cube 核数，部署到其他设备时，取目标执行流的 `cbd.get_platform_info(stream=torch.npu.current_stream()).cube_core_num`。

```json
{
  "attn_epilogue": [
    {"ng": 2, "tokens": [17], "weight_format": "nd", "block_num": 28}
  ]
}
```

将配置传给构建工具。生成的 wheel 包含上述三个 Python 模块、AI Core 二进制和产物清单。按构建输出的 wheel 路径安装即可。[Native 构建说明](https://gitcode.com/cann/cannbot-dsl/blob/master/packaging/README.md)

```bash
CANNBOTDSL_DS41_PROFILES="$PWD/profiles.json" python3 packaging/native/build.py --operator attn_epilogue
```

**安装后执行。** 应用从 `ops` 导入公开函数，仍传入相同的七个 Tensor。对于 wheel 已包含的规格，启用 Native 产物匹配后，运行时的 `_compile` 可以取得预编译程序，再由 `launch` 使用本次数据执行投影。部署验证可设置 `CANNBOTDSL_NATIVE_BINARY_MODE=require`，确保本例匹配到 wheel 中的产物。

```python
from ops.attn_epilogue import attn_epilogue

out = attn_epilogue(x, woa, wob, descale_woa, descale_wob, rope_sin, rope_cos)
```

::: details 用已安装的 wheel 验证一次完整调用
以下示例使用两个分组和 17 个 Token。输入和权重均取 1，正弦取 0，余弦取 1，逆 RoPE 保持输入值。第一次投影的每个结果为 4096，第二次投影对 2048 个这样的值求和。因此可以直接检查最终结果。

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

:::
