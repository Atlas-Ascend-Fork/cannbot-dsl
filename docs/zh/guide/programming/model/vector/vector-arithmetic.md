# 逐元素计算、归约与广播

逐元素运算对各位置分别计算，例如相同位置的两个输入相加。归约将多个元素合并为一个结果，例如对一行求和。归约结果还可以广播到多个位置，继续参与逐元素运算。

例如，按每行元素的和做归一化时，先计算该行的和，再让各元素使用同一个求和结果。归约改变参与后续计算的数据数量，广播使同一个数值可供多个元素使用。两者都可以在寄存器中组织，不必为每一步写回UB。

## 标量参与逐元素计算

同一个系数用于所有元素时，可直接使用标量运算。例如，`src`和`dst`均包含64个连续的`float32`元素，下面计算`dst[i] = 2 × src[i] + 1`：

```python
import cannbotdsl as cbd

with cbd.vf(mode="simd"):
    full = cbd.reg.create_mask("all", elem_bits=32)
    value = cbd.reg.vload(src, 0)
    scaled = cbd.reg.vmuls(value, 2.0, mask=full)
    result = cbd.reg.vadds(scaled, 1.0, mask=full)
    cbd.reg.vstore(dst, 0, result, full)
```

这里系数2和偏置1直接作为标量传入。系数保存在UB中时，可以使用下面的广播加载，将读到的系数用于多个元素。

## 归约与广播

归约把一组数据合并成较少的结果，例如求和、求最大值。广播则把一个值复制到寄存器的多个位置，供各元素使用。

### 将一组数据求和

以下片段对UB Tensor `src`中的64个连续`float32`元素求和。`sum_ub`是逻辑形状为`(1,)`、元素类型为`float32`的UB Tensor，用于保存这个求和结果：

```python
with cbd.vf(mode="simd"):
    mask, _ = cbd.reg.update_mask(64, elem_bits=32)
    value = cbd.reg.vload(src, 0)
    total = cbd.reg.vreduce_sum(value, mask=mask)
    cbd.reg.vstore_first(sum_ub, 0, total)
```

`vreduce_sum`将选中元素的和保存在结果寄存器的第0个位置，`vstore_first`把该位置的值写入`sum_ub`。例如，输入的64个元素都为1时，保存的结果为64。

求和是一种归约操作。需要从一组元素中取得最大值或最小值时，可以分别使用[vreduce_max](../../../../api/simd/compute/vector/reduce/vreduce-max.md)和[vreduce_min](../../../../api/simd/compute/vector/reduce/vreduce-min.md)。各接口支持的类型与参数见对应API说明。

### 广播加载

`scale_ub`是逻辑形状为`(1,)`、元素类型为`float32`的UB Tensor，已保存系数3。下面将这个系数加载并广播到整个寄存器：

```python
with cbd.vf(mode="simd"):
    scale = cbd.reg.vload_broadcast(scale_ub, 0)
```

默认广播读取`scale_ub`的第0个元素，返回含64个`float32`元素的寄存器值，各位置均为3。

![单元素广播把UB中的一个系数复制到寄存器的所有元素位置。](../../../figures/vector-single-value-broadcast.svg)

> [!NOTE]说明
> 默认`vload_broadcast`只读取一个元素。上例的`float32`系数占4字节，读取地址须按4字节对齐，Tensor的逻辑形状可以为`(1,)`。该接口还支持重复一组数据等广播方式，具体读取范围和地址要求见[vload_broadcast](../../../../api/simd/compute/vector/load/vload-broadcast.md)。

## 按组归约与广播

一些算法为每组数据计算一个系数，再将该系数用于本组所有元素。以依次保存1至64的`float32` Tensor为例，每8个元素为一组，共8组；每组除以本组最大值。每组占32字节，正好是一个DataBlock。

以下`src`、`dst`是各含64个元素的连续UB Tensor，`scale_ub`是含8个`float32`元素的UB Tensor，用于暂存每组最大值：

本例的分组广播以无符号整数类型返回所加载的32位数据。使用`vreinterpret`按`float32`解释相同的位，即可取得已存储的浮点系数。

```python
with cbd.vf(mode="simd"):
    full = cbd.reg.create_mask("all", elem_bits=32)
    groups = cbd.reg.create_mask("vl8", elem_bits=32)
    value = cbd.reg.vload(src, 0)
    maxima = cbd.reg.vreduce_max_datablock(value, mask=full)
    cbd.reg.vstore(scale_ub, 0, maxima, groups)

    cbd.reg.vmem_bar(mode="vst_vld")
    raw_factors = cbd.reg.vload_broadcast(scale_ub, 0, mode="elem2datablock")
    factors = cbd.reg.vreinterpret(raw_factors, cbd.dtypes.float32)
    result = cbd.reg.vdiv(value, factors, mask=full)
    cbd.reg.vstore(dst, 0, result, full)
```

按DataBlock归约后，8个最大值依次保存在结果寄存器的前8个位置，用`groups`将它们写入`scale_ub`。广播加载把第0个系数用于第0～7个元素、第1个用于第8～15个元素，依此类推。

![每8个float32元素求最大值，得到8个系数；每个系数再广播给原数据组。](../../../figures/vector-group-reduce-broadcast.svg)

> [!NOTE]说明
> 本例的`elem2datablock`加载返回按无符号整数表示的寄存器值，`vreinterpret`将相同的32位数据按`float32`解释，保留已存储的系数。`vmem_bar`保证系数写入UB后再被广播加载。逐组缩放和量化计算也会使用类似的数据组织方式。

## 在寄存器中复用中间结果

下面计算`out[i] = x[i] × gain[i] × scale`。`x_ub`、`gain_ub`和`out_ub`均为含64个连续`float32`元素的UB Tensor；`scale_ub`是形状为`(1,)`的`float32` UB Tensor，保存系数3。

```python
import cannbotdsl as cbd

with cbd.vf(mode="simd"):
    mask, _ = cbd.reg.update_mask(64, elem_bits=32)
    x = cbd.reg.vload(x_ub, 0)
    gain = cbd.reg.vload(gain_ub, 0)
    scale = cbd.reg.vload_broadcast(scale_ub, 0)
    weighted = cbd.reg.vmul(x, gain, mask=mask)
    result = cbd.reg.vmul(weighted, scale, mask=mask)
    cbd.reg.vstore(out_ub, 0, result, mask)
```

`vload_broadcast`将系数复制到各个寄存器元素位置。第一次乘法的结果`weighted`直接参与第二次乘法，最终的`result`写回UB。

![两次乘法使用同一VF中的寄存器中间结果，最后将结果写回UB。](../../../figures/vector-compute-chain.svg)

> [!NOTE]说明
> 同一份输入或中间结果需要用于多个计算时，可以保存已加载的寄存器值，再传给后续接口。

### 相关计算接口

| 计算任务 | 接口示例 | 作用 |
| --- | --- | --- |
| 算术与数学函数 | `vadd`、`vmul`、`vexp`、`vsqrt` | 逐元素执行加法、乘法、指数或平方根等计算 |
| 标量运算 | `vadds`、`vmuls` | 将同一个标量加到或乘到各元素上 |
| 归约 | `vreduce_sum`、`vreduce_max` | 求和、求最大值 |
| 广播 | `vdup`、`vload_broadcast` | 将一个值复制到多个元素位置 |

完整接口目录见[Reg矢量接口](../../../../api/simd/compute/vector/overview.md)。
