# 数据重排

<span id="常用计算与数据重排"></span>
<span id="registers-下一步"></span>
<span id="vector-registers-s8"></span>
<span id="元素顺序与计算对应关系"></span>

一些计算需要把特定位置的元素配对。例如，两组数据交替保存在UB中，但后续运算需要分别处理这两组数据；或者需要将相邻元素两两交换后再计算。此时需要调整元素的排列，使相应数据出现在后续运算要求的位置。

解交织加载在UB到寄存器的过程中分开交替存放的数据。按索引重排则在数据已进入寄存器后，为每个结果位置选择源元素。

## 加载交错排列的数据


**解交织加载**用于把交替排列的两组数据分开。例如，UB中依次保存`a0、b0、a1、b1……`，可以在加载时将所有`a`元素与所有`b`元素分别放入两个寄存器。

下面的`src`包含128个连续的`float32`元素：

```python
import cannbotdsl as cbd
from cannbotdsl.ops import reg

with cbd.vf(mode="simd"):
    even, odd = reg.vload_deinterleave(src, 0, width="b32")
```

`width="b32"`表示按32位元素分开数据，与本例的`float32`元素大小一致。

| 返回值 | 源元素下标 | 对应图中的数据 |
| --- | --- | --- |
| `even` | 0、2、…、126 | `a0、a1、…、a63` |
| `odd` | 1、3、…、127 | `b0、b1、…、b63` |

<figure class="guide-diagram guide-diagram--asc guide-diagram--compact" tabindex="0" aria-label="交错数据中的a元素加载到even，b元素加载到odd">

![输入的a元素对应代码中的even，b元素对应odd，每个结果包含64个float32元素。](../../../figures/vector-deinterleave-load.svg)

<figcaption>将交错数据分别加载</figcaption>
</figure>

::: info 说明
解交织加载分开两组元素，数值类型保持不变。计算后需要恢复交替顺序时，可使用[vstore_interleave](../../../../api/compute/vector/store/vstore-interleave.md)将两个寄存器交错写回UB。
:::

## 按索引重排寄存器数据

当所需顺序不能由奇偶位置表达时，`vgather_reg`可以为每个结果元素指定源元素的下标。例如，将相邻元素两两交换，输入`[10, 11, 12, 13, …]`配合索引`[1, 0, 3, 2, …]`得到`[11, 10, 13, 12, …]`。

以下`src`、`dst`各含64个`float32`元素；`index_ub`含64个`uint32`索引，依次为`[1, 0, 3, 2, …, 63, 62]`：

```python
with cbd.vf(mode="simd"):
    mask = reg.create_mask(pattern="all", elem_bits=32)
    source = reg.vload(src, 0)
    indices = reg.vload(index_ub, 0)
    swapped = reg.vgather_reg(source, indices)
    reg.vstore(dst, 0, swapped, mask)
```

这里`indices`保存源寄存器内的元素下标，取值范围为0至63。其他源类型对应的索引类型见[vgather_reg](../../../../api/compute/vector/reg_gather/vgather-reg.md)。

::: details 相关计算接口

| 计算任务 | 接口示例 | 作用 |
| --- | --- | --- |
| 数据重排 | `vinterleave`、`vgather_reg` | 交错排列元素或按索引选择源元素 |

完整接口目录见[Reg矢量接口](../../../../api/compute/vector/overview.md)。
:::

完成计算组织后，可进一步从UB读写、寄存器占用和循环结构三个方面分析性能，见[矢量计算优化](./vector-performance.md)。
