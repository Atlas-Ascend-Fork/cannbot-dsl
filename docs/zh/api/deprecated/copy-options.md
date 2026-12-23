# copy_options（废弃）

> 本页保留`unit_flag`的旧版整数写法。新代码请参见[copy_options](../simd/data-movement/basic/copy-options.md)。

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

创建不可变的搬运配置，供[mem_copy](../simd/data-movement/basic/mem-copy.md)的`options`参数使用。

传入已有配置`base`时，仅覆盖显式指定的选项，其余选项继承自`base`，原配置保持不变。

## 函数原型

```python
copy_options(
    base: CopyOptions | None = None,
    *,
    engine: Literal["auto", "nddma"] | None = ...,
    dst_subblock: int | ScalarValue | None = ...,
    unit_flag: int | ScalarValue = ...,
    mx_scale: Tensor | None = ...,
    l2_cache_ctl: int | ScalarValue = ...,
    atomic: str = ...,
    atomic_add: bool | ScalarValue = ...,
    pad_val: object = ...,
    channel_split: bool | None = ...,
    pre_allocation: bool = ...,
) -> CopyOptions
```

除`base`外，参数均须以关键字传入。对于须以关键字传入的参数，未指定时，有`base`则继承对应选项，没有`base`则使用参数说明中的默认值。显式传入`None`会覆盖原值，仅适用于类型允许`None`的参数。`ScalarValue`表示标量值，例如从Tensor中读取的单个元素；具体类型要求见参数说明。

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `base` | 输入 | 可选，已有的`CopyOptions`配置。默认值为`None`，表示从默认配置创建；传入配置时，在其基础上覆盖创建新配置，原配置不变。 |
| `engine` | 输入 | 可选，选择搬运方式，支持`"auto"`、`"nddma"`或`None`，未指定且无`base`时，默认值为`None`。<br>`None`与`"auto"`一样，表示GM→UB使用普通DMA；其他方向的搬运行为由源、目标位置及Tensor布局和视图变换决定，见[搬运方向说明](../simd/data-movement/overview.md#搬运方向说明)。<br>`"nddma"`显式选择将多维数据从Global Memory（GM）搬运到Unified Buffer（UB），用法和支持范围见[NDDMA](../simd/data-movement/vector/gm-to-ub.md#nddma)。|
| `dst_subblock` | 输入 | 可选，启用单目标模式时，用于指示目标UB `Tensor`所在的`sub_block_id` 。<br>未指定且无`base`时，默认值为`None`，表示不显式指定，默认选择AIV0；取值为0或1，取值为0时写入AIV0，为1时写入AIV1。与双目标分区搬运的关系见[L0C Buffer到UB双目标模式](../simd/data-movement/matrix/store-features/feature-dual-destination.md)。 |
| `unit_flag` | 输入 | 可选，控制`Mmad`和`Fixpipe`指令细粒度并行，接受整型标量。未指定且无`base`时，默认值为`0`。取值说明如下：<br> `0`：默认值，不启用unitFlag；<br>`1`：无效值；<br>`2`启用unitFlag，硬件执行完指令后，不改变L0C Buffer内存块的单元标志位；<br>`3`启用unitFlag，硬件执行完指令后，改变L0C Buffer内存块的单元标志位。<br> 启用时，对应的`matmul`也须启用UnitFlag；计算与搬出如何配合见[UnitFlag特性说明](../simd/compute/matrix/mmad-features/key-features-unit-flag.md)。|
| `mx_scale` | 输入 | 可选，MX矩阵计算过程中所需的左/右矩阵对应的量化系数`Tensor`。<br>未指定且无`base`时，默认值为`None`，表示只搬运左/右矩阵，不传入对应的量化`Tensor`；传入时，将量化`Tensor`搬入对应的L0A_MX/L0B_MX。被传入`mem_copy(dst, src, options=copy_options(mx_scale=scale))`使用时，`src`是左/右矩阵，数据类型须为`float8_e4m3fn`、`float8_e5m2`或`fp4x2_e2m1`；`mx_scale`是对应的量化矩阵，数据类型须为`float8_e8m0`。类型、布局和形状要求见[MX量化矩阵](../simd/data-movement/matrix/load/l1-to-l0a-l0b.md#mx-量化矩阵)。 |
| `l2_cache_ctl` | 输入 | 可选，读写GM时的L2 Cache管理策略。<br>未指定且无`base`时，默认值为`0`，各方向的可用策略`id`及含义见[L2 Cache策略](#l2-cache-策略)。 |
| `atomic` | 输入 | 可选，原子写入模式，支持`"none"`、`"add"`、`"min"`、`"max"`，未指定且无`base`时，默认值为`"none"`。用于UB或L0C Buffer向GM搬运时的写入操作；不能与`atomic_add`同时指定。 |
| `atomic_add` | 输入 | 可选，是否将源`Tensor`的数据，原子累加到目标`Tensor`的原值上。<br>未指定且无`base`时，默认值为`False`，表示覆盖写入；可传入布尔值，仅UB→GM、L0C Buffer→GM支持启用：<br> 1. UB→GM要求源、目标元素类型相同，可为`int8`、`int16`、`int32`、`bfloat16`、`float16`或`float32`；<br> 2. L0C Buffer→GM要求源为`float32`或`int32`，目标与源同类型，或为`float16`、`bfloat16`、`int8`。L0C Buffer→GM支持ND和NZ布局的原子累加。 |
| `pad_val` | 输入 | 可选，普通GM→UB/L1 Buffer搬运时，对齐补齐使用的值。未指定且无`base`时，默认值为`"first"`，表示使用首元素，也可指定常量或运行时标量。与`Tensor.pad`同时使用时，两者的常量填充值和编码必须一致。 |
| `channel_split` | 输入 | 可选，控制L0C Buffer→GM/UB/L1 Buffer搬出时，是否把16×16的FP32源分形拆成两个16×8的目标分形。未指定且无`base`时，默认值为`None`；显式设置时源、目标元素类型须为`float32`，L0C Buffer→GM/UB要求目标采用NZ布局。各取值见[FP32 Channel Split](../simd/data-movement/matrix/store-features/feature-fp32-channel-split.md)。 |
| `pre_allocation` | 输入 | 是否允许GM到L1 Buffer的单源、单目标搬运在前序同步完成前预读。省略时继承`base`，新配置默认为`False`。仅`dav-9201`支持设为`True`；Ascend 950系列产品使用`False`。 |

<a id="l2-cache-策略"></a>**`l2_cache_ctl`取值说明**

读写GM时的L2 Cache管理策略的含义如下：

| <span style="white-space: nowrap;">策略</span> | 读取GM时的含义 | 写入GM时的含义 |
| --- | --- | --- |
| `0` | 启用L2 Cache，并且将分配的Cache Line标记为高替换优先级。 | 同左。 |
| `1` | 启用L2 Cache，并且将分配的Cache Line标记为低替换优先级。 | 同左。 |
| `2` | 启用L2 Cache。已存入L2 Cache中的数据可能被替换，若需确保特定数据始终保留在L2 Cache中，可采用驻留模式。<br>• 注意，被标记为驻留模式的Cache Line只能被其他同样被标记为驻留模式的Cache Line替换。 | 同左。 |
| `4` | 不启用L2 Cache，每次都直接从GM中读取，并且保持已有Cache Line的状态不变。 | 不启用L2 Cache，若L2 Cache中已有同地址缓存会被保留并标记为Clean，标记为Clean的Cache Line被移出L2 Cache时会被直接丢弃。 |
| `5` | 不启用L2 Cache，若L2 Cache中已有同地址缓存会被保留并标记为Clean，标记为Clean的Cache Line被移出L2 Cache时会被直接丢弃。 | 不支持。 |
| `6` | 不启用L2 Cache，若L2 Cache中已有同地址缓存，会被直接丢弃。 | 不支持。 |

读取时：GM→UB（含NDDMA）可用`0`、`1`、`2`、`4`、`5`、`6`；GM→L1 Buffer可用`0`、`1`、`2`、`4`；写出时：UB→GM、L0C Buffer→GM可用`0`、`1`、`2`、`4`；其他方向只能使用常量`0`。传入运行时整型标量时，其值必须在对应搬运方向的数据范围内。

## 返回值说明

返回新的`CopyOptions`对象。

## 约束说明

配置对象可以复用，所选选项须同时适用于本次搬运方向和Tensor布局。

## 调用示例

- <a id="nddma-二维典型场景"></a>[NDDMA二维典型场景](../simd/data-movement/vector/gm-to-ub.md#nddma-二维典型场景)
- <a id="mx-缩放因子示例"></a>[MX缩放因子示例](../simd/data-movement/matrix/load/l1-to-l0a-l0b.md#mx-缩放因子示例)
- <a id="单目标与双目标搬运示例"></a>[单目标与双目标搬运示例](../simd/data-movement/matrix/store-features/feature-dual-destination.md#单目标与双目标搬运示例)
- <a id="fp32-通道拆分示例"></a>[FP32 Channel Split示例](../simd/data-movement/matrix/store-features/feature-fp32-channel-split.md#fp32-通道拆分示例)
