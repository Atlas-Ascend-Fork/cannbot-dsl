# 寄存器矢量计算编程

<span id="寄存器计算与掩码"></span>

<span id="矢量计算"></span>
<span id="ub与寄存器的读写示例"></span>
<span id="寄存器计算流程"></span>
<span id="compute-s2"></span>
<span id="矢量计算-reg-编程模型"></span>
<span id="compute-s13"></span>
<span id="为什么是寄存器而不是-ub"></span>
<span id="vf作用域"></span>
<span id="compute-s14"></span>
<span id="vector-registers-s0"></span>
<span id="registers-寄存器宽度与元素数量"></span>
<span id="vector-registers-s1"></span>
<span id="registers-lane模型"></span>
<span id="寄存器计算与vf"></span>
<span id="组织vf作用域"></span>
<span id="缓冲区依赖与vf内的访问顺序"></span>

SIMD矢量计算用一条指令对多个元素执行相同的运算。CANNBot-DSL采用基于寄存器的矢量编程方式：将UB中的输入加载到矢量寄存器，在寄存器中完成计算，再把结果写回UB。本节介绍这一过程的硬件基础、程序组织方式，以及缓冲区与寄存器之间的数据依赖。

## 为什么使用寄存器计算

一个算子通常包含多步运算。例如，`out[i] = x[i] × gain[i] × scale`需要先计算`x × gain`，再乘以系数`scale`。如果每一步都把中间结果写回UB，下一步就需要重新加载这份数据，增加UB读写。

矢量寄存器可以保存输入和中间结果。上例中，第一次乘法得到的`weighted`直接作为第二次乘法的输入，最终结果再写回UB。这样可以把连续的多步运算组织在一起，减少中间结果的存储和加载。

| 数据 | 在计算中的作用 | 存放位置 |
| --- | --- | --- |
| 输入 | 从设备内存搬入，供当前数据块计算使用 | GM、UB，加载后进入寄存器 |
| 中间结果 | 供后续矢量运算继续使用 | 当前矢量函数内的寄存器 |
| 输出 | 保存本次计算的结果，供后续阶段使用或搬出 | 从寄存器写回UB，再按需搬回GM |

::: info 说明
Tensor描述UB等存储空间中的数据，寄存器值表示一次矢量加载或计算得到的数据。开发者通过变量传递寄存器值，物理寄存器由工具链分配。
:::

## 硬件执行原理

### 存储与执行单元

Vector Core（矢量计算核，简称Vector核）内的UB用于保存数据块，SIMD Register File用于保存矢量操作数和中间结果。Reg矢量执行单元从寄存器读取操作数，执行运算后将结果写入寄存器；Reg搬运单元在UB与寄存器之间加载和存储数据。

<figure class="guide-diagram guide-diagram--asc" tabindex="0" aria-label="UB通过Reg搬运单元与寄存器交换数据，Reg矢量执行单元读取寄存器并写回计算结果，Aux Scalar负责地址与循环控制">

![UB、SIMD Register File、Reg矢量执行单元与Aux Scalar之间的执行关系。](../../../figures/vector-reg-execution.svg)

<figcaption>Vector核内的寄存器计算</figcaption>
</figure>

| 硬件单元 | 主要作用 |
| --- | --- |
| UB | 保存从GM搬入的输入，以及等待搬出的结果 |
| SIMD Register File | 保存参与矢量运算的数据和中间结果 |
| Reg搬运单元 | 完成UB与寄存器之间的数据交换 |
| Reg矢量执行单元 | 执行逐元素运算、归约、比较和选择等操作 |
| Aux Scalar | 完成矢量函数内部的地址计算、循环控制等标量操作 |

寄存器加载和存储不直接访问GM。处理GM中的数据时，先将数据搬入UB；计算结果先写回UB，再搬出到GM。Reg搬运与Reg计算属于PIPE_V流水，在没有数据依赖且执行资源允许时可以并行执行。

::: info 说明
核函数中的外层控制由Main Scalar执行，矢量函数内部的标量控制由Aux Scalar执行。CANNBot-DSL通过VF区域区分这两部分程序。
:::

### 寄存器的用途

矢量编程中，矢量数据寄存器保存数值，掩码寄存器控制哪些元素参与操作，非对齐寄存器暂存非对齐加载和存储所需的数据。

| 寄存器 | 用途 | 相关接口示例 |
| --- | --- | --- |
| 矢量数据寄存器 | 保存加载的数据、运算输入和计算结果 | `vload`加载数据，`vadd`产生计算结果 |
| 掩码寄存器 | 标记参与操作的元素位置，或保存逐元素比较的结果 | `create_mask`创建掩码，`veqs`生成比较结果 |
| 搬入非对齐寄存器 | 暂存非对齐加载中跨越边界的数据 | `vload_unalign_init`初始化，`vload_unalign`使用这些数据 |
| 搬出非对齐寄存器 | 暂存非对齐存储中尚未写入UB的数据 | `create_ustore_reg`创建，`vstore_unalign`与`vstore_unalign_post`配合使用 |

### 寄存器宽度与元素数量

在NPU架构版本3510上，一个矢量数据寄存器的宽度为256字节。`float32`每个元素占4字节，因此一个寄存器可以保存`256 ÷ 4 = 64`个元素。对连续的`float32`数据，下面的示例每次加载64个元素，循环也按64个元素向前推进。

元素类型不同时，一个寄存器能保存的元素数量也不同：

| 元素位宽 | 类型示例 | 每个寄存器的元素数量 |
| --- | --- | --- |
| 8位 | `int8`、`uint8`、FP8 | 256 |
| 16位 | `float16`、`bfloat16` | 128 |
| 32位 | `float32`、`int32` | 64 |
| 64位 | `int64`、`uint64` | 32 |

寄存器中的元素位置通常称为Lane。同一寄存器按不同位宽保存数据时，元素数量随之变化。

<figure class="guide-diagram guide-diagram--asc guide-diagram--compact" tabindex="0" aria-label="256字节寄存器可容纳64个float32元素或128个float16元素">

![同一256字节寄存器中的float32和float16元素数量不同。](../../../figures/vector-register-lanes.svg)

<figcaption>寄存器宽度与元素数量</figcaption>
</figure>

::: info 说明
[get_vf_len](../../../../api/execution/device/get-vf-len.md)可在核函数中查询矢量寄存器宽度，单位为字节。确定一次处理的元素数量时，还需结合元素类型及加载接口的具体用法。
:::

<span id="程序组织"></span>

## 编程模型

### VF内外的分工

矢量函数（Vector Function，VF）组织UB与寄存器之间的加载、寄存器计算和结果存储。CANNBot-DSL使用`with cbd.vf(mode="simd"):`声明这一计算区域。

| 程序位置 | 主要工作 | 使用的数据 |
| --- | --- | --- |
| 核函数中、VF区域外 | 确定数据块，分配或选取缓冲区，组织GM与UB之间的搬运 | Tensor、Buffer、RingBuffer |
| VF区域内 | 将UB数据加载到寄存器，完成运算，将结果写回UB | 寄存器值、掩码，以及用于访存的UB Tensor |

<figure class="guide-diagram guide-diagram--asc" tabindex="0" aria-label="核函数在VF外分配缓冲区并搬入数据，VF内加载、计算和存储，退出VF后搬出结果">

![核函数外层组织缓冲区和GM搬运，VF区域完成加载、寄存器运算和结果存储。](../../../figures/vector-vf-program-structure.svg)

<figcaption>核函数与VF的程序结构</figcaption>
</figure>

### 数据加载、计算与写回

下面将两个长度为64、元素类型为`float32`的GM Tensor逐元素相加。输入`src0`、`src1`和输出`dst`均为连续的一维Tensor，使用一个Block处理全部元素。

```python
import cannbotdsl as cbd
from cannbotdsl.ops import reg


@cbd.kernel
def add_kernel(src0, src1, dst):
    # 在VF外分配UB缓冲区，并将输入搬入UB
    a_ub = cbd.Buffer(cbd.MemLoc.UB, src0.dtype, cbd.make_layout((64,)))
    b_ub = cbd.Buffer(cbd.MemLoc.UB, src1.dtype, cbd.make_layout((64,)))
    out_ub = cbd.Buffer(cbd.MemLoc.UB, dst.dtype, cbd.make_layout((64,)))
    cbd.mem_copy(a_ub, src0)
    cbd.mem_copy(b_ub, src1)

    with cbd.vf(mode="simd"):
        # 32位元素的全部64个位置参与计算和写回
        mask = reg.create_mask("all", elem_bits=32)
        a = reg.vload(a_ub, 0)
        b = reg.vload(b_ub, 0)
        result = reg.vadd(a, b, mask=mask)
        reg.vstore(out_ub, 0, result, mask)

    # VF已将结果写入UB，再将它搬到GM输出
    cbd.mem_copy(dst, out_ub)
```

这个核函数将一次计算分为五个阶段：

| 阶段 | 数据变化 | 示例中的操作 |
| --- | --- | --- |
| 搬入 | GM输入进入UB缓冲区 | 两次`mem_copy` |
| 加载（Load） | UB中的输入进入寄存器 | `a`、`b`分别接收加载结果 |
| 计算（Compute） | 读取寄存器操作数，产生寄存器结果 | `vadd`逐元素计算`a + b` |
| 存储（Store） | 寄存器结果写入UB | `vstore`写入`out_ub` |
| 搬出 | UB结果写入GM输出 | 最后的`mem_copy` |

`vload`和`vstore`中的0是相对于Tensor起点的元素偏移。掩码（Mask）指定参与计算或存储的元素位置，`create_mask("all", elem_bits=32)`选中全部64个32位元素位置。

::: info 说明
Buffer和RingBuffer管理UB缓冲区，CANNBot-DSL根据缓冲区的实际读写关系生成搬运与VF计算之间的同步。本例中，VF读取输入前须完成搬入，结果搬出前须完成VF写入，开发者按上述数据流程组织代码即可。
:::

使用RingBuffer时，在VF外调用`next_read()`和`next_write()`取得本次使用的Tensor，再将这些Tensor用于VF中的加载或存储。完整的Host调用和运行方法见[SIMD矢量加法](../../../getting-started/add-simd.md)。

需要显式规划片上存储时，还可以通过`make_buffer`、`make_ring_buffer`将已有Tensor对应的存储交给缓冲区管理，后续仍通过Tensor描述实际读写。具体方式见[片上存储复用与流水](../../advanced/onchip-memory.md)。

<span id="vf作用域与缓冲区依赖"></span>
<span id="vf内部的ub读写顺序"></span>
<span id="vf中的数据访问"></span>

### 数据依赖与同步

连续两次运算使用同一个寄存器结果时，硬件保证先产生结果，再由后续指令读取。例如，`weighted = x × gain`之后再计算`weighted × scale`，中间结果通过寄存器直接传递。

通过UB传递中间结果涉及不同的读写操作，需要保证相应的访问顺序。应区分以下三种情况：

| 访问场景 | 依赖关系 | 处理方式 |
| --- | --- | --- |
| VF内部连续使用寄存器值 | 后一条指令使用前一条指令的结果 | 硬件保证寄存器依赖 |
| GM与UB搬运、VF计算之间使用同一缓冲区 | 计算等待搬入完成；搬出等待计算完成；复用等待上次访问完成 | 使用框架管理的Buffer、RingBuffer，CANNBot-DSL根据实际读写生成同步 |
| 同一VF内通过重叠的UB区域传递或覆盖数据 | 不同加载、存储操作之间存在读写或写写依赖 | 根据访问方向使用[vmem_bar](../../../../api/compute/vector/reg_sync/vmem-bar.md)控制顺序 |

例如，前一阶段计算出64个`float32`系数，保存在寄存器值`coefficients`中；后一阶段需要通过UB重新加载这些系数。`work`是容纳64个`float32`元素的UB Tensor，`mask`选中全部64个位置。以下片段写在同一VF内：

```python
reg.vstore(work, 0, coefficients, mask)
reg.vmem_bar(mode="vst_vld")
factors = reg.vload(work, 0)
```

`vmem_bar`建立UB存储到后续加载的顺序，保证读取到前一步写入的系数。能够直接使用寄存器结果的连续计算，可以直接传递该结果。

::: warning 注意
寄存器结果在当前VF内使用。需要在不同VF之间传递数据时，先将结果写入UB，再由后续VF加载。框架对缓冲区搬运与计算的自动同步，不替代同一VF内重叠UB访问所需的顺序控制。
:::

掌握VF的结构后，可从[UB与寄存器之间的数据访问](./vector-memory.md)开始，进一步了解掩码、归约与广播、类型转换和数据重排。
