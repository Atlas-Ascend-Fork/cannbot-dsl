# 掩码与条件选择

<span id="比较、选择与重排"></span>
<span id="掩码控制与条件选择"></span>

掩码寄存器用各元素位置的真假值，控制一次操作中哪些位置参与计算或存储。掩码既可以表示前若干个有效元素，也可以保存比较结果。两者可以组合，例如只处理有效范围内大于0的元素。

<span id="vector-registers-s2"></span>
<span id="掩码与有效元素"></span>
<span id="掩码-处理非整除长度的标准做法"></span>
<span id="compute-s15"></span>
<span id="用掩码指定有效元素"></span>

<span id="掩码与分块计算"></span>

## 尾块处理

一个UB缓冲区可以保存多个寄存器长度的数据。例如，缓冲区容纳128个`float32`元素时，需要分两次加载，每次64个。若实际数据只有104个，第二次计算和写回只需选中其中的40个元素。

`update_mask`根据待处理数量生成当前掩码，一次最多选中一个寄存器能处理的元素，并返回剩余数量：

| 调用 | 本次选中的位置 | 返回的剩余数量 |
| --- | --- | --- |
| `update_mask(64, elem_bits=32)` | 前64个位置 | 0 |
| `update_mask(104, elem_bits=32)` | 前64个位置 | 40 |
| `update_mask(40, elem_bits=32)` | 前40个位置 | 0 |

### 分两次处理104个有效元素

以下核函数片段将输入乘以2。`src`和`dst`均为已分配128个连续`float32`元素的UB Tensor，输入的前104个元素有效。

| 数量 | 含义 |
| --- | --- |
| 128 | 每个UB缓冲区可以容纳的元素数量 |
| 104 | 本次需要计算的有效元素数量 |
| 64 | 每次普通`float32`加载和计算处理的元素数量 |

```python
import cannbotdsl as cbd
from cannbotdsl.ops import reg

with cbd.vf(mode="simd"):
    for offset in range(0, 128, 64):
        # 从本次起点向后，还有多少个有效元素
        remaining = 104 - offset
        mask, _ = reg.update_mask(remaining, elem_bits=32)
        value = reg.vload(src, offset)
        result = reg.vadd(value, value, mask=mask)
        reg.vstore(dst, offset, result, mask)
```

两次迭代分别从偏移量0和64开始。每次通过`104 - offset`计算尚未处理的数量，因此代码不再使用`update_mask`的第二个返回值：

| 次数 | `offset` | 传入的`remaining` | 本次计算并写回的元素 |
| --- | --- | --- | --- |
| 第一次 | 0 | 104 | 第0～63个，共64个 |
| 第二次 | 64 | 40 | 第64～103个，共40个 |

<figure class="guide-diagram guide-diagram--asc guide-diagram--compact" tabindex="0" aria-label="128个元素的UB缓冲区分两次加载，第一次64个元素有效，第二次40个元素有效">

![第一次处理64个有效元素，第二次只计算并写回40个有效元素。](../../../figures/vector-tail-mask.svg)

<figcaption>掩码限定最后一次计算的有效范围</figcaption>
</figure>

::: warning 数据加载的范围
第二次`vload(src, 64)`仍读取`src`下标64至127的64个元素，掩码只让其中40个元素参与计算和写回。因此，本例为输入缓冲区分配128个元素，结果只取前104个有效元素搬回GM。
:::

GM到UB的实际搬运长度由Tensor切片确定，块内计算的有效元素由掩码指定。

<span id="根据比较结果选择数据"></span>

## 比较与选择

逐元素比较生成的条件掩码可用于选择不同的数值。例如，为后续除法准备非零分母时，将输入中的0替换为1，其余数值保留。以下片段中的`src`和`dst`均为含64个连续`float32`元素的UB Tensor：

```python
with cbd.vf(mode="simd"):
    full = reg.create_mask("all", elem_bits=32)
    value = reg.vload(src, 0)
    ones = reg.vdups(1.0, cbd.dtypes.float32, mask=full)
    is_zero = reg.veqs(value, 0.0, mask=full)
    result = reg.vselect(ones, value, cond_mask=is_zero)
    reg.vstore(dst, 0, result, full)
```

`full`选中全部64个位置，用于比较和结果写回。`veqs`逐个比较输入元素是否等于0，生成条件掩码`is_zero`；`vselect`在条件为真的位置选择1，其余位置选择原值。例如，输入前四个元素为`[0, 2, 0, 4]`时，输出为`[1, 2, 1, 4]`。

常用的掩码生成方式如下：

| 生成方式 | 用途 |
| --- | --- |
| `create_mask("all", elem_bits=32)` | 选中一个寄存器中的全部32位元素位置 |
| `update_mask(count, elem_bits=32)` | 按本次待处理的数量选中前若干个位置 |
| `create_mask("vl16", elem_bits=32)` | 使用固定模式，选中前16个位置 |
| `veqs`、`vgt`等比较接口 | 根据逐元素比较结果生成条件掩码 |

完整的固定模式见[create_mask](../../../../api/compute/vector/reg_mask/create-mask.md)。循环中需要传递剩余计数时，还可以使用[mask_counter](../../../../api/compute/vector/reg_mask/mask-counter.md)。

<span id="组合多个条件"></span>

## 掩码逻辑运算

多个条件需要同时成立时，可以对条件掩码进行逻辑运算。例如，只处理有效范围内大于0的元素，需要将有效范围掩码与比较结果组合。

输入`src`和输出`dst`均为含64个连续`float32`元素的UB Tensor。假设输入元素为`src[i] = i - 12`，只保留前16个元素中的正数，其余位置写0：

```python
with cbd.vf(mode="simd"):
    full = reg.create_mask("all", elem_bits=32)
    valid = reg.create_mask("vl16", elem_bits=32)
    value = reg.vload(src, 0)
    positive = reg.vgts(value, 0.0, mask=full)
    selected = reg.mask_and(valid, positive, exec_mask=full)
    zeros = reg.vdups(0.0, cbd.dtypes.float32, mask=full)
    result = reg.vselect(value, zeros, cond_mask=selected)
    reg.vstore(dst, 0, result, full)
```

`valid`标记前16个位置，`positive`标记数值大于0的位置，`mask_and`取两者同时为真的位置。最终只有下标13、14、15处保留输入值1、2、3，其余输出为0。`exec_mask=full`指定掩码逻辑运算覆盖全部64个位置。

<figure class="guide-diagram guide-diagram--asc" tabindex="0" aria-label="有效范围为下标0至15，正数位于13至63，两者同时成立的位置为13至15">

![前16个有效元素与数值大于0两个条件取交集，得到下标13至15。](../../../figures/vector-mask-composition.svg)

<figcaption>组合有效范围与数据条件</figcaption>
</figure>

`mask_or`、`mask_not`等可用于表达其他条件组合。参与同一次掩码运算的掩码应使用一致的元素位宽。

<span id="未选中位置的处理"></span>

## 掩码合并模式（MaskMergeMode）

掩码合并模式规定未选中的寄存器位置如何取值。以`vdups`为例，`mode="zeroing"`将这些位置置0，`mode="merging"`保留`merge`中对应位置的值。以下代码写在VF内，`partial`选中前16个32位元素：

```python
full = reg.create_mask("all", elem_bits=32)
partial = reg.create_mask("vl16", elem_bits=32)
old = reg.vdups(7.0, cbd.dtypes.float32, mask=full)
zeroed = reg.vdups(2.0, cbd.dtypes.float32, mask=partial)
kept = reg.vdups(
    2.0, cbd.dtypes.float32, mask=partial, mode="merging", merge=old
)
```

| 结果 | 前16个位置 | 其余48个位置 |
| --- | --- | --- |
| `zeroed` | 2 | 默认`zeroing`模式，结果为0 |
| `kept` | 2 | `merging`模式，保留`old`中对应的7 |

::: info 说明
这里说明寄存器结果的处理。普通`vstore`的掩码决定哪些结果写入UB，未选中的UB位置保持原有数据。不同计算接口提供的模式不同，具体以相应API为准。
:::

::: details 相关计算接口

| 计算任务 | 接口示例 | 作用 |
| --- | --- | --- |
| 比较与选择 | `veq`、`vgt`、`vselect` | 比较产生条件掩码，按条件选择结果；示例见[比较与选择](vector-predication.md#根据比较结果选择数据) |
| 掩码操作 | `create_mask`、`update_mask`、`mask_and` | 设置及组合参与计算的元素范围 |

完整接口目录见[Reg矢量接口](../../../../api/compute/vector/overview.md)。
:::
