# 片上存储与分形布局

<span id="逻辑矩阵与分形布局"></span>
<span id="矩阵数据的存储格式"></span>
<span id="compute-s8"></span>
<span id="compute-s9"></span>
<span id="cube-and-mix-s1"></span>
<span id="为什么cube需要分形格式"></span>
<span id="对齐与容量约束"></span>
<span id="nd输入与矩阵存储格式"></span>
<span id="布局与计算配置"></span>
<span id="矩阵分形存储格式"></span>
<span id="矩阵计算内存管理"></span>

矩阵计算使用L1保留输入数据，用L0A、L0B提供操作数，用L0C保存结果。本节从缓冲区申请出发，再介绍分形布局与搬运中的格式转换。

## 矩阵计算内存申请

在核函数中使用Buffer申请一块片上缓冲区，指定存储位置、数据类型和布局，返回用于访问该缓冲区的Tensor。本节使用固定块大小：A为16行32列，B为32行48列，结果为16行48列。

下面分别申请L1、L0A、L0B和L0C缓冲区。L1按输入矩阵的维度组织，右操作数在L0B中按`(N, K)`组织：

```python
import cannbotdsl as cbd

a_l1 = cbd.Buffer(cbd.MemLoc.L1, cbd.dtypes.float16, cbd.make_layout((16, 32)))
b_l1 = cbd.Buffer(cbd.MemLoc.L1, cbd.dtypes.float16, cbd.make_layout((32, 48)))
a_l0 = cbd.Buffer(cbd.MemLoc.L0A, cbd.dtypes.float16, cbd.make_layout((16, 32)))
b_l0 = cbd.Buffer(cbd.MemLoc.L0B, cbd.dtypes.float16, cbd.make_layout((48, 32)))
acc = cbd.Buffer(cbd.MemLoc.L0C, cbd.dtypes.float32, cbd.make_layout((16, 48)))
```

这些形状均满足本例的分形粒度，对应的存储占用如下：

| 缓冲区 | 存储位置 | 逻辑形状 | 数据类型 | 占用空间 |
| --- | --- | --- | --- | --- |
| `a_l1` | L1 | `(16, 32)` | `float16` | 1024字节 |
| `b_l1` | L1 | `(32, 48)` | `float16` | 3072字节 |
| `a_l0` | L0A | `(16, 32)` | `float16` | 1024字节 |
| `b_l0` | L0B | `(48, 32)` | `float16` | 3072字节 |
| `acc` | L0C | `(16, 48)` | `float32` | 3072字节 |

需要轮流使用多块同规格缓冲区时，使用RingBuffer。例如，为A输入保留两块L1缓冲区：

```python
a_buffers = cbd.RingBuffer(
    cbd.MemLoc.L1, cbd.dtypes.float16, cbd.make_layout((16, 32)), depth=2
)
a_write = a_buffers.next_write()
a_read = a_buffers.next_read()
```

`depth=2`共占用2048字节L1空间；`next_write()`、`next_read()`分别取得本次写入和读取的Tensor。取得Tensor后，再通过`mem_copy`或计算接口访问数据。

::: info 说明
本节声明的缓冲区容量在编译时确定。框架根据布局计算物理空间，并为各缓冲区安排满足要求的地址；开发者指定块大小和缓冲深度，控制各级存储的总占用。
:::

需要精细规划已有片上存储时，也可以先创建Tensor视图，再通过[make_buffer](../../../../api/data-structures/storage/buffer/make_buffer.md)或[make_ring_buffer](../../../../api/data-structures/storage/ring-buffer/make_ring_buffer.md)绑定缓冲区。

<span id="逻辑布局与物理布局"></span>

## 矩阵计算内存布局

矩阵的形状给出行数、列数，内存布局决定各元素的存放顺序。以按行连续存放的32行32列矩阵为例，一行包含32个元素，行步长为32。读取左上角16行16列的数据时，需要从前16行中各取前16个元素，这些数据在原存储中分成16段。

Cube按小矩阵读取和计算数据。将每个小矩阵内部的元素连续存放，可以按块加载所需操作数。这样的基本存储单元称为**分形（Fractal）**。算子选择的矩阵数据块通常包含多个分形。

对于L1中的`float16`输入，一个分形包含16行16列，占512字节。上面的32行32列矩阵包含2行2列共4个分形。分形格式进一步规定两种顺序：分形之间如何排列、每个分形内部的元素如何排列。

| 名称中的字母 | 描述的层次 | 排列顺序 |
| --- | --- | --- |
| 大写Z或N | 分形之间 | Z为行主序，N为列主序 |
| 小写z或n | 分形内部 | z为行主序，n为列主序 |

例如，Nz表示“分形之间按列主序、分形内部按行主序”。Tensor的`data_format`属性使用`"nz"`、`"zn"`分别表示Nz、Zn排列。

<span id="从nd格式到nz格式"></span>

## 关键分形格式

针对NPU架构版本3510，以数学表达式`C = A × B`中的矩阵坐标描述各存储空间：

| 矩阵 | 数学形状 | 存储位置 | 分形格式 | 分形形状（行数×列数，单位：元素） |
| --- | --- | --- | --- | --- |
| A | M×K | L0A | Nz | 16×K0 |
| B | K×N | L0B | Zn | K0×16 |
| C | M×N | L0C | Nz | 16×16 |

普通输入的`K0 = 32字节 ÷ 每个元素的字节数`，K0表示分形沿K轴的元素个数：

- A的`16×K0`表示16行，每行K0个元素。
- B的`K0×16`表示K0行，每行16个元素。
- C的`16×16`表示16行，每行16个元素。

例如，`float16`、`bfloat16`的每个元素占2字节，K0为16；`int8`每个元素占1字节，K0为32，此时A的分形为16行32列，B为32行16列。L0C中`float32`、`int32`累加结果的分形为16行16列，每个分形占1024字节。

### ND格式

ND是普通N维数据格式。本节的GM输入按行连续存放，例如形状`(16, 32)`的A矩阵步长为`(32, 1)`。下图以32行32列矩阵表示按行连续存放的顺序：

<figure class="guide-diagram guide-diagram--asc" tabindex="0" aria-label="ND矩阵从每行第一个元素向右连续存放，一行末尾接下一行首元素，图中省略部分中间行">

![ND矩阵的箭头沿每行从左向右，随后连接到下一行开头，虚线省略中间行。](../../../figures/matrix-nd-storage.svg)

<figcaption>ND的行连续存储顺序</figcaption>
</figure>

图中坐标从0开始，箭头表示存储中的接续顺序。进入矩阵计算通路前，通过搬运将输入组织为所需的分形格式。

### Nz格式

Nz的分形之间按列主序存放，每个分形内部按行主序存放。下图将32行32列的`float16`矩阵分为4个16×16分形，按照左上、左下、右上、右下的顺序依次存放：

<figure class="guide-diagram guide-diagram--asc" tabindex="0" aria-label="32行32列的float16矩阵分为四个16行16列的分形，NZ格式先存左列的两个分形，再存右列的两个分形">

![Nz的蓝色箭头表示每个分形内部的行主序，橙色箭头将分形按列主序依次连接；虚线省略中间行。](../../../figures/matrix-fractal-storage.svg)

<figcaption>Nz的块内元素顺序与分形接续顺序</figcaption>
</figure>

L1中的矩阵数据、L0A中的左操作数和L0C中的结果可采用Nz格式。不同存储位置、数据类型的分形大小需要分别确定。

### Zn格式

Zn的分形之间按行主序存放，每个分形内部按列主序存放。以右矩阵B的`(K, N)`坐标描述时，分形内的一列包含沿K轴参与乘积求和的数据。

<figure class="guide-diagram guide-diagram--asc" tabindex="0" aria-label="Zn格式先按行排列分形，再按列存放每个分形内部的元素">

![Zn的蓝色箭头表示每个分形内部的列主序，橙色箭头将分形按行主序依次连接；虚线省略中间列。](../../../figures/matrix-zn-storage.svg)

<figcaption>右矩阵的Zn分形排布</figcaption>
</figure>

前面声明的`b_l0`形状为`(48, 32)`，第0维是N、第1维是K。交换两个轴，可以得到按数学矩阵B的`(K, N)`方向访问的视图：

```python
b_kn = b_l0.permute(1, 0)
```

::: info 说明
**两个视图的下标对应关系**

- `b_l0`：`shape=(48, 32)`，`data_format="nz"`，按`b_l0[j, k]`访问。
- `b_kn`：`shape=(32, 48)`，`data_format="zn"`，按`b_kn[k, j]`访问。
- 两种下标指向同一元素，均对应数学矩阵的`B[k, j]`。两个视图共享存储，[完整示例](./matrix-multiply.md#cube矩阵计算示例)使用`b_l0`作为右操作数，K轴长度为32。
:::

更多格式的定义见[矩阵分形格式](../../../../api/compute/matrix/fractal-formats.md)。

<span id="搬运中的格式转换"></span>

## 格式转换

以20行28列的`float16`矩阵为例，从GM搬入默认NZ格式的L1 Buffer时，需要容纳2行2列共4个16×16分形，物理范围相当于32行32列。输入仍有20行28列有效数据。

<figure class="guide-diagram guide-diagram--asc" tabindex="0" aria-label="20行28列的ND矩阵搬入L1后按四个16行16列的NZ分形存放，物理容量覆盖32行32列">

![ND源按整行存放，NZ目的按分形排列；蓝色箭头表示块内顺序，橙色箭头连接分形，灰色为补齐预留空间。](../../../figures/matrix-nd2nz-conversion.svg)

<figcaption>GM到L1的ND→NZ格式转换</figcaption>
</figure>

下面的代码写在核函数中，`gm_tile`为形状`(20, 28)`、按行连续存放的`float16` GM Tensor：

```python
l1_tile = cbd.Buffer(
    cbd.MemLoc.L1, cbd.dtypes.float16, cbd.make_layout((20, 28))
)
cbd.mem_copy(l1_tile, gm_tile)
```

| 查看内容 | 本例的含义 |
| --- | --- |
| [layout](../../../../api/data-structures/tensor/properties/layouts.md) | 逻辑形状为`(20, 28)`，用于描述有效数据的坐标 |
| [physical_layout](../../../../api/data-structures/tensor/properties/layouts.md) | 4个16×16分形的排布，包含补齐所需空间 |
| [data_format](../../../../api/data-structures/tensor/properties/data-format.md) | `"nz"`，决定元素按NZ分形存放 |

本例的有效数据占1120字节，L1按4个分形分配2048字节。物理补齐不改变Tensor的逻辑形状。

::: info 说明
**GM的ND数据搬入L1的NZ缓冲区**

| 属性 | 源Tensor `gm_tile` | 目的Tensor `l1_tile` |
| --- | --- | --- |
| 形状 `shape` | `(20, 28)` | `(20, 28)` |
| 数据类型 `dtype` | `float16` | `float16` |
| 存储位置 `memloc` | GM | L1 |
| 数据格式 `data_format` | `"nd"` | `"nz"` |
| 存储排布 `physical_layout` | 按行连续，每行28个元素 | 2行2列16×16分形，共2048字节 |

**自动处理：** 根据两端的`shape=(20, 28)`及ND、NZ布局，框架完成GM→L1搬运和ND→NZ转换。
:::

::: warning 注意
从已有Tensor创建切片时，切片起点和物理步长仍需满足相应搬运与计算接口的要求。分形存储的补齐范围也应计入容量规划。
:::
