# UB与寄存器之间的数据访问

<span id="矢量计算特性"></span>
<span id="数据访问与计算组织"></span>
<span id="数据加载与类型转换"></span>
<span id="registers-对齐"></span>
<span id="vector-registers-s4"></span>

寄存器矢量计算通过加载、计算和存储处理UB中的数据。本节介绍连续、非对齐和跨步访问方式。

在3510架构上，一个矢量数据寄存器为256字节，普通连续加载可读取64个`float32`元素。DataBlock表示32字节的数据块，对应8个`float32`元素，用于描述相应访存接口的对齐和跨步单位。

<figure class="guide-diagram guide-diagram--asc" tabindex="0" aria-label="256字节寄存器包含8个32字节DataBlock，每个DataBlock保存8个float32元素">

![普通连续加载一次读取256字节；32字节DataBlock用于描述相应接口的地址对齐和步长。](../../../figures/vector-access-granularity.svg)

<figcaption>寄存器宽度与DataBlock</figcaption>
</figure>

Tensor的形状和步长描述UB中的数据排列。矢量加载还需要确定读取起点、访问范围和地址对齐。连续的数据可以按寄存器长度依次加载；带间隔或从非对齐位置开始的数据，需要相应的访存方式。

## 连续加载与存储


`vload`从UB连续读取数据到寄存器，`vstore`将掩码选中的寄存器元素写回UB。普通`vload`一次读取256字节，即64个`float32`元素。以下例子中的`src`和`dst`均为Buffer分配的连续UB Tensor，各含128个`float32`元素。

`vload`的第二个参数`offset`表示相对于输入Tensor起始位置的元素偏移量。下面设置`offset=64`，从`src`下标64的位置开始读取后64个元素，再写入`dst`的相同位置：

```python
import cannbotdsl as cbd
from cannbotdsl.ops import reg

with cbd.vf(mode="simd"):
    mask, _ = reg.update_mask(64, elem_bits=32)
    value = reg.vload(src, offset=64)
    reg.vstore(dst, 64, value, mask)
```

**实际访问起点的对齐要求**

每个`float32`元素占4字节，因此`offset=64`对应256字节偏移。普通`vload`、`vstore`的实际访问地址必须按32字节对齐。Buffer分配的UB起始地址已满足这一要求，增加偏移后也需要保持对齐：

| 元素偏移 | 对应的字节偏移 | 实际起点是否仍按32字节对齐 |
| --- | --- | --- |
| 0 | 0 | 是 |
| 1 | 4 | 否 |
| 8 | 32 | 是 |
| 64 | 256 | 是 |

::: warning 注意
`vload`增加元素偏移后的实际读取地址仍须按32字节对齐。对于起始地址已对齐的`float32` Tensor，元素偏移须为8的整数倍。`offset=1`对应4字节偏移，会因地址未对齐而触发设备执行异常。

需要从该位置读取时，使用`vload_unalign_init`和`vload_unalign`，示例见[非对齐访问](#非对齐访问)。
:::

## 非对齐访问


从已按32字节对齐的`float32`缓冲区下标1开始访问时，起点偏移4字节，需要使用非对齐加载或存储接口。

### 非对齐加载

从这个起点读取64个`float32`元素时，需要跨越多个32字节数据块。加载分两步进行：

1. 调用`vload_unalign_init`，暂存读取起点所在的32字节数据块。
2. 调用`vload_unalign`，将其中属于本次输入的部分与后续数据拼接，得到64个元素。

以下图为例，从字节偏移4开始读取256字节，输入由首块的后28字节、中间224字节和末块的前4字节组成。拼接由加载指令完成。

<figure class="guide-diagram guide-diagram--asc" tabindex="0" aria-label="从字节偏移4读取256字节，包括第一块的28字节、中间224字节和末块的4字节">

![从字节偏移4开始的256字节数据跨越32字节DataBlock边界，需将28字节、224字节和4字节拼接。](../../../figures/vector-unaligned-blocks.svg)

<figcaption>非对齐加载中的边界数据</figcaption>
</figure>

### 非对齐存储

非对齐存储也需要临时保存跨越数据块边界的数据：

1. `vstore_unalign`将数据写入UB，其中尚未写入的部分暂存在`ureg`中。
2. 最后调用`vstore_unalign_post`，将`ureg`中剩余的数据写入UB。

### 单次复制示例

下面将`src`下标1至64的64个元素复制到`dst`的相同位置。`src`和`dst`均为Buffer分配的连续UB Tensor，各含128个`float32`元素：

```python
dst_window = dst[1:,]

with cbd.vf(mode="simd"):
    reg.vload_unalign_init(src, 1)
    value = reg.vload_unalign(src, 1)

    ureg = reg.create_ustore_reg()
    reg.vstore_unalign(dst_window, value, ureg, count=64)
    reg.vstore_unalign_post(dst_window, 64, ureg)
```

| 步骤 | 本例的作用 |
| --- | --- |
| `vload_unalign_init(src, 1)` | 读取起点所在的32字节数据块，供后续加载拼接使用 |
| `vload_unalign(src, 1)` | 从同一起点连续读取64个`float32`元素 |
| `create_ustore_reg()` | 创建临时寄存器`ureg`，用于暂存尚未写入UB的数据 |
| `vstore_unalign(..., count=64)` | 从`dst_window`起点开始存储64个元素，其中尚未写入UB的数据暂存在`ureg`中 |
| `vstore_unalign_post(..., 64, ureg)` | 将`ureg`中尚未写入UB的数据写入UB |

`dst_window`从`dst`下标1开始，因此相对它偏移64个元素的位置，对应原`dst`下标65，即本次写入范围的结束位置。

<figure class="guide-diagram guide-diagram--asc guide-diagram--compact" tabindex="0" aria-label="从src下标1读取64个float32元素，通过非对齐存储及vstore_unalign_post写入dst下标1至64">

![非对齐访问的起点偏移4字节，复制范围为下标1至64；vstore_unalign和vstore_unalign_post使用同一个ureg。](../../../figures/vector-unaligned-access.svg)

<figcaption>非对齐加载与存储的数据范围</figcaption>
</figure>

::: warning 注意
上例未设置`post_update=True`，两次加载调用通过相同的Tensor和元素偏移指定读取起点。`vstore_unalign`与`vstore_unalign_post`使用同一个`ureg`。非对齐访问仍须按元素类型对齐，读写范围须位于已分配的UB空间内。
:::

### 连续复制的推荐写法

连续处理多个寄存器长度的数据时，使用`post_update=True`更新访问位置。初始化放在循环前，`vstore_unalign_post`放在全部存储操作之后。

以下`src`和`dst`是各含160个`float32`元素的连续UB Tensor。本例将`src`下标1至128的数据复制到`dst`的相同位置，每次处理64个元素：

```python
src_window = src[1:,]
dst_window = dst[1:,]

with cbd.vf(mode="simd"):
    reg.vload_unalign_init(src_window, 0)
    ureg = reg.create_ustore_reg()
    for i in cbd.range(2):
        value = reg.vload_unalign(src_window, 64, post_update=True)
        reg.vstore_unalign(dst_window, value, ureg, count=64, post_update=True)
    reg.vstore_unalign_post(dst_window, 0, ureg, post_update=True)
```

`src_window`和`dst_window`均从原Tensor的下标1开始。第一次复制原Tensor下标1至64的数据，第二次复制下标65至128的数据。

| 调用 | 本例中的参数含义 |
| --- | --- |
| `vload_unalign(..., 64, post_update=True)` | 从当前读取位置加载64个元素，然后将读取位置前移64个元素 |
| `vstore_unalign(..., count=64, post_update=True)` | 写入64个元素，并更新下一次存储的位置 |
| `vstore_unalign_post(..., 0, ureg, post_update=True)` | 将暂存数据写入UB；`0`表示相对于已更新的位置不再增加额外偏移 |

::: info 说明
显式指定读取起点的写法适合单次访问或彼此独立的访问。PostUpdate适合沿同一个Tensor连续访问：初始化后，后续调用沿更新后的地址继续加载或存储。两种写法的接口参数含义不同，具体见下文[PostUpdate模式](#postupdate模式)。
:::

## 按DataBlock跨步访问


DataBlock是32字节的数据块，相当于8个`float32`元素。数据在UB中按固定间隔存放时，可以用`vload_strided`将多个不相邻的DataBlock加载到一个寄存器。

例如，`src`含128个连续`float32`元素，共16个DataBlock；`dst`含64个`float32`元素。下面每隔一个DataBlock读取一块，共读取8块，连续写入`dst`：

```python
with cbd.vf(mode="simd"):
    mask = reg.create_mask(pattern="all", elem_bits=32)
    value = reg.vload_strided(src, 0, mask, block_stride=2, repeat_stride=0)
    reg.vstore(dst, 0, value, mask)
```

<figure class="guide-diagram guide-diagram--asc guide-diagram--compact" tabindex="0" aria-label="16个源DataBlock中选择第0、2至14块，连续存入寄存器并写入dst">

![block_stride为2时，读取第0、2、4至14个DataBlock，每块8个float32元素，输出连续保存这8块数据。](../../../figures/vector-datablock-stride.svg)

<figcaption>每隔一个DataBlock读取一块</figcaption>
</figure>

| 源DataBlock编号 | 源元素下标 | 写入`dst`的元素下标 |
| --- | --- | --- |
| 0 | 0至7 | 0至7 |
| 2 | 16至23 | 8至15 |
| 4 | 32至39 | 16至23 |
| … | … | … |
| 14 | 112至119 | 56至63 |

`block_stride=2`表示相邻两次读取的DataBlock起点相隔64字节。`repeat_stride=0`表示从`src`偏移0的位置开始读取。两个参数均以DataBlock为单位，`offset`仍以元素为单位。

::: info 说明
本例按完整DataBlock读取。需要以相应间隔写回数据时，可使用[vstore_strided](../../../../api/compute/vector/store/vstore-strided.md)。加载与存储的参数要求分别见对应API。
:::

## PostUpdate模式

<span id="访问后更新地址"></span>

PostUpdate模式在每次访问后更新下一次访问的位置。在CANNBot-DSL中，通过`post_update=True`启用。下面的`src`、`dst`均为容纳128个连续`float32`元素的UB Tensor，将每个元素乘以2：

```python
with cbd.vf(mode="simd"):
    full = reg.create_mask("all", elem_bits=32)
    for j in cbd.range(2):
        value = reg.vload(src, 64, post_update=True)
        result = reg.vmuls(value, 2.0, mask=full)
        reg.vstore(dst, j * 64, result, full)
```

这里`vload`中的64是每次访问后的地址增量，单位为元素。第一次从`src`起点读取，再前移64个元素；第二次从第64个元素开始读取。该访问位置由加载操作维护，`dst`仍通过`j * 64`确定写入位置。

| 调用方式 | 第一次读取起点 | 第二次读取起点 |
| --- | --- | --- |
| `vload(src, j * 64)`，`j`依次为0、1 | 第0个元素 | 第64个元素 |
| `vload(src, 64, post_update=True)`，连续调用两次 | 第0个元素 | 第64个元素 |

<figure class="guide-diagram guide-diagram--asc" tabindex="0" aria-label="普通偏移由循环计算0和64，PostUpdate每次读取后前移64个元素，两者访问相同的数据">

![两次加载分别读取0至63和64至127个元素；PostUpdate模式在加载后更新下一次起点。](../../../figures/vector-post-update.svg)

<figcaption>普通元素偏移与访问后更新</figcaption>
</figure>

::: warning 注意
`post_update=True`时，本例参数表示地址增量，首轮访问仍从Tensor起点开始。地址增量还须保持对齐，并保证每次访问的完整范围位于已分配存储内。地址更新与搬运绑定后是否改善性能，需要结合生成代码和设备耗时比较。
:::
