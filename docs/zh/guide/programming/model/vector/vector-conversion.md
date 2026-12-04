# 数据类型转换

本文档介绍数据类型转换，说明如何通过vload_unpack解包加载、vcast数值类型转换和vstore_pack打包存储，在寄存器容量内完成bfloat16与float32之间的转换计算，适用于需要进行矢量精度转换的开发者。

输入、计算和输出可以采用不同的数值类型。例如，输入以`bfloat16`保存，在`float32`中完成中间计算，再转换为`bfloat16`输出。需要同时考虑两个问题：数值如何转换，以及转换后的元素能否放入一个寄存器。

一个256字节寄存器能保存128个`bfloat16`元素，也能保存64个`float32`元素。因此，提高计算精度后，一次处理的元素数量也需要相应调整。下面介绍每次处理64个元素，以及将已加载的128个元素分两组转换的方式。

## 加载16位数据并按float32计算

某些计算需要使用比输入更高的中间精度。例如，将64个`bfloat16`输入转换为`float32`完成乘2，再将结果转换为`bfloat16`写回UB。

**解包加载**

`vload_unpack`可以在加载时调整元素的排列。`B16_TO_B32`表示读取64个16位元素，在每个元素后补16位零，使每个源元素分别占用一个32位位置；随后由`vcast`完成数值类型转换。

![vload_unpack在16位源元素之间补零，vcast再将源数值转换为float32。](../../../figures/vector-unpack-conversion.svg)

> [!NOTE]说明
> 图中的`x0`、`x1`、`x2`代表源元素。补零改变它们在寄存器中的排列，`vcast`改变数值的表示类型。例如，输入的`bfloat16`数值1.5经`vcast`转换后，得到`float32`数值1.5。

**转换、计算与写回**

以下`src`和`dst`均为含64个`bfloat16`元素的连续UB Tensor。`RoundingMode.RN`表示转回`bfloat16`时采用就近舍入：

```python
import cannbotdsl as cbd

with cbd.vf(mode="simd"):
    mask, _ = cbd.reg.update_mask(64, elem_bits=32)
    loaded = cbd.reg.vload_unpack(src, 0, unpack_mode=cbd.reg.UnpackMode.B16_TO_B32)
    value = cbd.reg.vcast(loaded, cbd.dtypes.float32, mask=mask)
    result = cbd.reg.vadd(value, value, mask=mask)
    rounded = cbd.reg.vcast(result, cbd.dtypes.bfloat16, mask=mask, rounding=cbd.reg.RoundingMode.RN)
    cbd.reg.vstore_pack(dst, 0, rounded, mask, pack_mode=cbd.reg.PackMode.B32_TO_B16)
```

下图标出输入、计算和输出分别使用的数据类型。

![输入与输出为bfloat16，计算使用float32，中间完成展开、类型转换及打包存储。](../../../figures/vector-conversion-flow.svg)

| 步骤 | 接口 | 作用 |
| --- | --- | --- |
| 解包加载 | `vload_unpack` | 读取64个16位元素，在每个元素后补16位零 |
| 转换数值类型 | `vcast` | 将加载结果转换为`float32` |
| 计算 | `vadd` | 在寄存器中完成逐元素运算 |
| 转回输出类型 | `vcast` | 按指定舍入模式转换为`bfloat16` |
| 打包存储 | `vstore_pack` | 取每个32位位置中的16位结果，连续写入UB |

> [!NOTE]说明
> `vload_unpack`改变数据在寄存器中的排列方式，数值类型转换由`vcast`完成。上述示例每次处理64个`bfloat16`元素，按64个`float32`元素计算。

### 转换时选择元素位置

普通`vload`一次可以加载128个`bfloat16`元素，但一个寄存器只能保存64个`float32`元素。要转换全部128个元素，可以通过`reg_layout`分别选择源寄存器中的偶数位置和奇数位置。

下面的`src`是含128个连续`bfloat16`元素的UB Tensor：

```python
with cbd.vf(mode="simd"):
    mask = cbd.reg.create_mask(pattern="all", elem_bits=16)
    source = cbd.reg.vload(src, 0)
    even = cbd.reg.vcast(source, cbd.dtypes.float32, mask=mask, reg_layout=cbd.RegLayout.ZERO)
    odd = cbd.reg.vcast(source, cbd.dtypes.float32, mask=mask, reg_layout=cbd.RegLayout.ONE)
```

| 结果 | 选择参数 | 源元素下标 | 结果中的元素数量 |
| --- | --- | --- | --- |
| `even` | `RegLayout.ZERO` | 0、2、4、…、126 | 64个`float32`元素 |
| `odd` | `RegLayout.ONE` | 1、3、5、…、127 | 64个`float32`元素 |

例如，源数据依次为10至137时，`even`的前两个值为`[10, 12]`，`odd`的前两个值为`[11, 13]`。本例掩码按源`bfloat16`元素设置为16位，分别控制参与转换的源元素。

![RegLayout.ZERO选择下标0、2等偶数位置，ONE选择下标1、3等奇数位置，转换结果分别对应代码中的even和odd。](../../../figures/vector-cast-element-selection.svg)

> [!NOTE]说明
> 上表解释`bfloat16`转`float32`的源位置选择。部分转为更窄类型的操作用`reg_layout`选择结果的存放位置。其他类型组合支持的位置、舍入和饱和参数见[vcast](../../../../api/simd/compute/vector/conversion/vcast.md)。

## 数值转换与位模式重解释

`vcast`转换数值的表示类型。例如，将`bfloat16`数值1.5转为`float32`，结果仍表示1.5。

`vreinterpret`保留原有位模式，只改变这些位按什么类型解释。它用于按整数方式检查浮点数据的位，或把以整数形式承载的数据恢复为原来的浮点类型。[按组归约与广播](./vector-arithmetic.md#按组归约与广播)使用后一种方式取得浮点系数。

| 操作 | 处理方式 | 典型用途 |
| --- | --- | --- |
| `vcast` | 转换数值，按目标类型应用相应舍入或饱和规则 | 使用较高精度计算，再转换为输出类型 |
| `vreinterpret` | 保留位模式，按另一种同位宽类型解释 | 位运算、读取以整数形式承载的浮点系数 |

同一数值的不同类型表示与同一组位的不同解释是两种操作。用于数值计算的转换，选择`vcast`。

### 相关计算接口

| 计算任务 | 接口示例 | 作用 |
| --- | --- | --- |
| 数值类型转换 | `vcast` | 在整数、浮点数等类型间转换数值 |

完整接口目录见[Reg矢量接口](../../../../api/simd/compute/vector/overview.md)。
