# 矩阵数据搬运

使用`mem_copy(目的Tensor, 源Tensor)`指定搬运。矩阵计算前，先将输入从GM搬入L1，再将本次乘加需要的操作数从L1加载到L0A、L0B；计算结果保存在L0C中，最后搬出。

本节按常见搬运类型分别举例，完整支持范围见[mem_copy](../../../../api/data-movement/mem-copy.md)。以下`A`是矩阵乘法的左输入、`B`是右输入，GM中的形状分别为`(16, 32)`、`(32, 48)`，元素类型为`float16`。每个示例说明各自需要的输入与目标。

<span id="矩阵搬运能力说明"></span>
<span id="矩阵数据搬入"></span>

## GM到L1

### ND→ND：搬入连续数据

`gm_bias`是含48个`float32`元素的连续GM Tensor。下面在L1中分配相同形状的ND缓冲区并搬入，可用于准备矩阵乘加的Bias：

```python
import cannbotdsl as cbd

bias_l1 = cbd.Buffer(
    cbd.MemLoc.L1, cbd.dtypes.float32, cbd.make_layout((48,)), data_format="nd"
)
cbd.mem_copy(bias_l1, gm_bias)
```

<figure class="guide-diagram guide-diagram--asc" tabindex="0" aria-label="连续ND数据从GM搬入同形状的L1">

![连续ND数据从GM搬入同形状的L1](../../../figures/matrix-gm-l1-nd-layout.svg)

<figcaption>连续ND数据从GM搬入同形状的L1</figcaption>
</figure>

::: info 说明

| 属性 | 源Tensor `gm_bias` | 目的Tensor `bias_l1` |
| --- | --- | --- |
| 形状 `shape` | `(48,)` | `(48,)` |
| 数据类型 `dtype` | `float32` | `float32` |
| 存储位置 `memloc` | GM | L1 |
| 数据格式 `data_format` | `"nd"` | `"nd"` |
| 存储排布 `physical_layout` | 连续一维，`stride=(1,)` | 连续一维，`stride=(1,)` |

**自动处理：** 根据两端的`shape=(48,)`及连续ND布局，框架将48个元素搬入L1。
:::

### ND→NZ：搬入行连续矩阵

`gm_a`保存左矩阵A，形状为`(16, 32)`，步长为`(32, 1)`。L1 Buffer使用默认NZ布局，搬运时完成分形重排：

```python
a_l1 = cbd.Buffer(cbd.MemLoc.L1, cbd.dtypes.float16, cbd.make_layout((16, 32)))
cbd.mem_copy(a_l1, gm_a)
```

<figure class="guide-diagram guide-diagram--asc" tabindex="0" aria-label="行连续的GM矩阵搬入NZ L1，元素按分形重排">

![行连续的GM矩阵搬入NZ L1，元素按分形重排](../../../figures/matrix-gm-l1-nz-layout.svg)

<figcaption>行连续的GM矩阵搬入NZ L1，元素按分形重排</figcaption>
</figure>

::: info 说明

| 属性 | 源Tensor `gm_a` | 目的Tensor `a_l1` |
| --- | --- | --- |
| 形状 `shape` | `(16, 32)` | `(16, 32)` |
| 数据类型 `dtype` | `float16` | `float16` |
| 存储位置 `memloc` | GM | L1 |
| 数据格式 `data_format` | `"nd"` | `"nz"` |
| 存储排布 `physical_layout` | 按行连续，`stride=(32, 1)` | 1行2列16×16分形，分形间列主序 |

**自动处理：** 根据两端的`shape=(16, 32)`及ND、NZ布局，框架完成GM→L1搬运和ND→NZ转换。
:::

### DN→NZ：搬入列连续矩阵

列连续排列在这类搬运中称为DN，Tensor仍属于ND格式。下面的`gm_transposed`为形状`(32, 16)`、按行连续存放的GM Tensor；交换访问轴后，`gm_col`的形状为`(16, 32)`、步长为`(1, 16)`：

```python
gm_col = gm_transposed.permute(1, 0)
l1_col = cbd.Buffer(cbd.MemLoc.L1, cbd.dtypes.float16, cbd.make_layout((16, 32)))
cbd.mem_copy(l1_col, gm_col)
```

<figure class="guide-diagram guide-diagram--asc" tabindex="0" aria-label="列连续的GM源按相同坐标搬入NZ L1">

![列连续的GM源按相同坐标搬入NZ L1](../../../figures/matrix-gm-l1-dn-layout.svg)

<figcaption>列连续的GM源按相同坐标搬入NZ L1</figcaption>
</figure>

::: info 说明

| 属性 | 源Tensor `gm_col` | 目的Tensor `l1_col` |
| --- | --- | --- |
| 形状 `shape` | `(16, 32)` | `(16, 32)` |
| 数据类型 `dtype` | `float16` | `float16` |
| 存储位置 `memloc` | GM | L1 |
| 数据格式 `data_format` | `"nd"` | `"nz"` |
| 存储排布 `physical_layout` | 按列连续，`stride=(1, 16)` | 1行2列16×16分形，分形间列主序 |

**自动处理：** 根据源的`shape=(16, 32)`、列连续步长及目的NZ布局，框架完成DN→NZ搬运。
:::

### ND→ZN：使用交换轴的目标视图

`gm_b`保存右矩阵B，形状为`(32, 48)`、步长为`(48, 1)`。先分配形状`(48, 32)`的NZ缓冲区，再交换目标的访问轴，得到形状`(32, 48)`的ZN视图：

```python
b_l1_zn = cbd.Buffer(
    cbd.MemLoc.L1, cbd.dtypes.float16, cbd.make_layout((48, 32))
).permute(1, 0)
cbd.mem_copy(b_l1_zn, gm_b)
```

<figure class="guide-diagram guide-diagram--asc" tabindex="0" aria-label="GM的32行48列ND矩阵搬入逻辑形状相同的ZN L1目标。">

![GM的32行48列ND矩阵搬入逻辑形状相同的ZN L1目标。](../../../figures/matrix-gm-l1-zn-layout.svg)

<figcaption>通过目标视图描述ZN排布</figcaption>
</figure>

::: info 说明

| 属性 | 源Tensor `gm_b` | 目的Tensor `b_l1_zn` |
| --- | --- | --- |
| 形状 `shape` | `(32, 48)` | `(32, 48)` |
| 数据类型 `dtype` | `float16` | `float16` |
| 存储位置 `memloc` | GM | L1 |
| 数据格式 `data_format` | `"nd"` | `"zn"` |
| 存储排布 `physical_layout` | 按行连续，`stride=(48, 1)` | 2行3列16×16分形，分形间行主序 |

**自动处理：** 根据源的`shape=(32, 48)`和ND布局，以及目的同形状的ZN视图，框架将矩阵搬入L1并保存为Zn排布。
:::

### NZ→NZ：搬入已按分形排列的数据

`gm_packed`在GM中保存512个`float16`元素，数据已经按16行32列矩阵的NZ顺序排列。先用`make_tensor`声明这份存储的逻辑形状和格式，再搬入相同布局的L1 Buffer：

```python
gm_nz = cbd.make_tensor(
    gm_packed.ptr(0), cbd.make_layout((16, 32)), data_format="nz"
)
l1_nz = cbd.Buffer(cbd.MemLoc.L1, cbd.dtypes.float16, cbd.make_layout((16, 32)))
cbd.mem_copy(l1_nz, gm_nz)
```

<figure class="guide-diagram guide-diagram--asc" tabindex="0" aria-label="GM与L1具有相同NZ排布，搬运保留分形顺序">

![GM与L1具有相同NZ排布，搬运保留分形顺序](../../../figures/matrix-gm-l1-packed-layout.svg)

<figcaption>GM与L1具有相同NZ排布，搬运保留分形顺序</figcaption>
</figure>

::: info 说明

| 属性 | 源Tensor `gm_nz` | 目的Tensor `l1_nz` |
| --- | --- | --- |
| 形状 `shape` | `(16, 32)` | `(16, 32)` |
| 数据类型 `dtype` | `float16` | `float16` |
| 存储位置 `memloc` | GM | L1 |
| 数据格式 `data_format` | `"nz"` | `"nz"` |
| 存储排布 `physical_layout` | 1行2列16×16分形，分形间列主序 | 1行2列16×16分形，分形间列主序 |

**自动处理：** 根据两端相同的`shape=(16, 32)`和NZ布局，框架将已有分形数据搬入L1并保留其排布。
:::

## L1到L0A、L0B

L1保存已经搬入的输入数据，L0A、L0B保存本次乘加需要的操作数。L1中的一块数据可以分多次加载到L0。例如，L1保存A的16行64列，L0A每次取其中16行32列，前后两次完成K维的计算；具体数据流见[沿K维分段计算](./matrix-accumulation.md#沿k维分段计算)。

### L1→L0A：准备左矩阵

左矩阵A按`(M, K)=(16, 32)`组织。下面先准备NZ格式的L1输入，再将它加载到同形状的L0A：

```python
a_l1 = cbd.Buffer(cbd.MemLoc.L1, cbd.dtypes.float16, cbd.make_layout((16, 32)))
a_l0 = cbd.Buffer(cbd.MemLoc.L0A, cbd.dtypes.float16, cbd.make_layout((16, 32)))
cbd.mem_copy(a_l1, gm_a)
cbd.mem_copy(a_l0, a_l1)
```

<figure class="guide-diagram guide-diagram--asc" tabindex="0" aria-label="左矩阵从16行32列的NZ L1缓冲区加载到同形状的NZ L0A。">

![左矩阵从16行32列的NZ L1缓冲区加载到同形状的NZ L0A。](../../../figures/matrix-l1-l0a-layout.svg)

<figcaption>左矩阵的L1→L0A加载</figcaption>
</figure>

::: info 说明

| 属性 | 源Tensor `a_l1` | 目的Tensor `a_l0` |
| --- | --- | --- |
| 形状 `shape` | `(16, 32)` | `(16, 32)` |
| 数据类型 `dtype` | `float16` | `float16` |
| 存储位置 `memloc` | L1 | L0A |
| 数据格式 `data_format` | `"nz"` | `"nz"` |
| 存储排布 `physical_layout` | 1行2列16×16分形，分形间列主序 | 1行2列16×16分形，分形间列主序 |

**自动处理：** 根据两端的`shape=(16, 32)`及NZ布局，框架将左矩阵加载到L0A。
:::

### L1→L0B：准备右矩阵

右矩阵B在L1中按`(K, N)=(32, 48)`保存，L0B按`(N, K)=(48, 32)`声明。加载时使用交换访问轴后的L1源视图：

```python
b_l1 = cbd.Buffer(cbd.MemLoc.L1, cbd.dtypes.float16, cbd.make_layout((32, 48)))
b_l0 = cbd.Buffer(cbd.MemLoc.L0B, cbd.dtypes.float16, cbd.make_layout((48, 32)))
cbd.mem_copy(b_l1, gm_b)
cbd.mem_copy(b_l0, b_l1.permute(1, 0))
```

<figure class="guide-diagram guide-diagram--asc" tabindex="0" aria-label="L1中的右矩阵先交换访问轴得到ZN源视图，再加载到NZ布局的L0B。">

![L1中的右矩阵先交换访问轴得到ZN源视图，再加载到NZ布局的L0B。](../../../figures/matrix-l1-l0b-layout.svg)

<figcaption>右矩阵的L1源视图与L0B目标</figcaption>
</figure>

::: info 说明

| 属性 | 源Tensor `b_l1.permute(1, 0)` | 目的Tensor `b_l0` |
| --- | --- | --- |
| 形状 `shape` | `(48, 32)` | `(48, 32)` |
| 数据类型 `dtype` | `float16` | `float16` |
| 存储位置 `memloc` | L1 | L0B |
| 数据格式 `data_format` | `"zn"` | `"nz"` |
| 存储排布 `physical_layout` | 3行2列16×16分形，分形间行主序 | 3行2列16×16分形，分形间列主序 |

**自动处理：** 根据源视图和目的Tensor同为`(48, 32)`的形状，以及ZN、NZ布局，框架完成右矩阵的转置加载。
:::

<span id="矩阵数据搬出"></span>
<span id="保存矩阵结果"></span>

## L0C中的结果搬出

以下`acc`是已完成乘加的L0C Tensor，形状为`(16, 48)`，类型为`float32`，格式为NZ。Fixpipe负责将结果搬出，也可以在搬运过程中完成支持的类型转换或激活处理。

### L0C→GM：保存输出结果

`gm_out`为预先分配的`float32` GM Tensor，形状为`(16, 48)`、步长为`(48, 1)`：

```python
cbd.mem_copy(gm_out, acc)
```

<figure class="guide-diagram guide-diagram--asc" tabindex="0" aria-label="L0C的16行48列NZ结果写入GM中同形状的ND输出。">

![L0C的16行48列NZ结果写入GM中同形状的ND输出。](../../../figures/matrix-l0c-gm-layout.svg)

<figcaption>L0C→GM的NZ→ND搬出</figcaption>
</figure>

::: info 说明

| 属性 | 源Tensor `acc` | 目的Tensor `gm_out` |
| --- | --- | --- |
| 形状 `shape` | `(16, 48)` | `(16, 48)` |
| 数据类型 `dtype` | `float32` | `float32` |
| 存储位置 `memloc` | L0C | GM |
| 数据格式 `data_format` | `"nz"` | `"nd"` |
| 存储排布 `physical_layout` | 1行3列16×16分形，分形间列主序 | 按行连续，`stride=(48, 1)` |

**自动处理：** 根据源、目的的`shape=(16, 48)`及NZ、ND布局，框架完成L0C→GM搬运和NZ→ND转换。
:::

<span id="搬出时进行类型转换或relu"></span>

### 搬出时转换数据类型

`out_f16`为形状`(16, 48)`的连续ND GM Tensor，元素类型为`float16`。`convert`指定搬出时将累加结果转换为该类型：

```python
cbd.mem_copy(out_f16, acc.convert(cbd.dtypes.float16))
```

<figure class="guide-diagram guide-diagram--asc" tabindex="0" aria-label="NZ累加结果转换为float16，按行写入ND GM">

![NZ累加结果转换为float16，按行写入ND GM](../../../figures/matrix-l0c-gm-convert-layout.svg)

<figcaption>NZ累加结果转换为float16，按行写入ND GM</figcaption>
</figure>

::: info 说明

| 属性 | 源Tensor `acc` | 目的Tensor `out_f16` |
| --- | --- | --- |
| 形状 `shape` | `(16, 48)` | `(16, 48)` |
| 数据类型 `dtype` | `float32` | `float16` |
| 存储位置 `memloc` | L0C | GM |
| 数据格式 `data_format` | `"nz"` | `"nd"` |
| 存储排布 `physical_layout` | 1行3列16×16分形，分形间列主序 | 按行连续，`stride=(48, 1)` |

**自动处理：** 根据两端的`shape=(16, 48)`及布局，并按`convert(float16)`的要求，框架完成类型转换和NZ→ND搬出。
:::

### 搬出时执行ReLU

`out_relu`为形状`(16, 48)`的连续ND `float32` GM Tensor。`relu`指定搬出时将负值置为0：

```python
cbd.mem_copy(out_relu, acc.relu())
```

<figure class="guide-diagram guide-diagram--asc" tabindex="0" aria-label="NZ累加结果执行ReLU，按行写入ND GM">

![NZ累加结果执行ReLU，按行写入ND GM](../../../figures/matrix-l0c-gm-relu-layout.svg)

<figcaption>NZ累加结果执行ReLU，按行写入ND GM</figcaption>
</figure>

::: info 说明

| 属性 | 源Tensor `acc` | 目的Tensor `out_relu` |
| --- | --- | --- |
| 形状 `shape` | `(16, 48)` | `(16, 48)` |
| 数据类型 `dtype` | `float32` | `float32` |
| 存储位置 `memloc` | L0C | GM |
| 数据格式 `data_format` | `"nz"` | `"nd"` |
| 存储排布 `physical_layout` | 1行3列16×16分形，分形间列主序 | 按行连续，`stride=(48, 1)` |

**自动处理：** 根据两端的`shape=(16, 48)`及布局，并按`relu()`的要求，框架完成ReLU和NZ→ND搬出。
:::

### L0C→L1：为后续矩阵计算保存结果

L0C结果也可以搬入L1。下面分配NZ格式的`float16` L1目标，在搬出时完成类型转换：

```python
result_l1 = cbd.Buffer(cbd.MemLoc.L1, cbd.dtypes.float16, cbd.make_layout((16, 48)))
cbd.mem_copy(result_l1, acc.convert(cbd.dtypes.float16))
```

<figure class="guide-diagram guide-diagram--asc" tabindex="0" aria-label="L0C结果转换为float16并按NZ格式保存到L1">

![L0C结果转换为float16并按NZ格式保存到L1](../../../figures/matrix-l0c-l1-layout.svg)

<figcaption>L0C结果转换为float16并按NZ格式保存到L1</figcaption>
</figure>

::: info 说明

| 属性 | 源Tensor `acc` | 目的Tensor `result_l1` |
| --- | --- | --- |
| 形状 `shape` | `(16, 48)` | `(16, 48)` |
| 数据类型 `dtype` | `float32` | `float16` |
| 存储位置 `memloc` | L0C | L1 |
| 数据格式 `data_format` | `"nz"` | `"nz"` |
| 存储排布 `physical_layout` | 1行3列16×16累加分形 | 1行3列16×16输入分形 |

**自动处理：** 根据两端的`shape=(16, 48)`及NZ布局，并按类型转换要求，框架将结果搬入L1。
:::

::: warning 注意
当前L0C→L1搬运要求使用NZ目标，具体类型及随路功能组合见[mem_copy](../../../../api/data-movement/mem-copy.md)。
:::

结果需要交给Vector核继续处理时，可使用L0C→UB搬运，数据分区与交接见[Cube与Vector混合计算](../cube-and-mix.md)。
