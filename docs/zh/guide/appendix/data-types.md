# 浮点数据类型

## 常用浮点格式

Tensor 的元素类型由 `dtype` 指定。下表列出算子输入和累加结果中常见的浮点格式。

| 格式 | CANNBot-DSL 类型 | 每个元素的位宽 | 数值表示 |
| --- | --- | --- | --- |
| FP32 | `cbd.dtypes.float32` | 32 位 | 8 位指数、23 位尾数 |
| FP16 | `cbd.dtypes.float16` | 16 位 | 5 位指数、10 位尾数 |
| BF16 | `cbd.dtypes.bfloat16` | 16 位 | 8 位指数、7 位尾数 |

FP16 和 BF16 占用相同的存储空间。BF16 的指数范围更大，FP16 在同一数量级内能表示更细的数值差异。矩阵乘法可以使用 FP16 或 BF16 输入，以 FP32 累加部分和。支持的类型组合见[矩阵乘加](../programming/model/matrix/matrix-multiply.md#输入类型与累加类型)。

<span id="精度影响因素"></span>
<span id="低精度计算接口一览"></span>
<span id="data-types-s0"></span>
<span id="data-types-s1"></span>
<span id="数值格式总览"></span>
<span id="data-types-s2"></span>
<span id="data-types-s3"></span>
<span id="data-types-s4"></span>
<span id="data-types-s5"></span>
<span id="data-types-s6"></span>
<span id="data-types-s7"></span>
<span id="非规格化数处理-ftz"></span>
<span id="累加顺序"></span>
<span id="选型决策"></span>
<span id="data-types-s8"></span>
<span id="速查"></span>
<span id="data-types-s9"></span>
<span id="data-types-s10"></span>
<span id="选择计算格式"></span>
<span id="hif8与fp8输入"></span>
<span id="搬出时进行转换"></span>

## 低精度浮点格式

下表中的 E 和 M 分别表示指数和尾数的位数。例如，E4M3 表示 4 位指数、3 位尾数。

| 格式 | CANNBot-DSL 类型 | 存储方式与用途 |
| --- | --- | --- |
| FP8 | `float8_e4m3fn`、`float8_e5m2` | 每个元素占 1 字节。E5M2 的数值范围更大，E4M3 的尾数多 1 位 |
| HiF8 | `hifloat8` | 每个元素占 1 字节，使用 HiF8 编码 |
| FP4 | `fp4x2_e2m1`、`fp4x2_e1m2` | 每个元素占 4 位，两个元素打包到 1 字节 |
| E8M0 | `float8_e8m0` | 每个元素占 1 字节，用作 MX 格式的共享缩放因子 |

这些类型均定义在 `cbd.dtypes` 中。HF32 是矩阵乘加的计算模式，使用该模式时，输入 Tensor 仍以 FP32 存储。

<span id="混合量化-mxa8w4"></span>
<span id="随路量化与反量化"></span>
<span id="怎么把scale搬进去"></span>
<span id="hif8-不需要scale的8位浮点"></span>
<span id="数据与缩放因子"></span>
<span id="mx微缩放-块量化及其布局"></span>
<span id="缩放因子搬运"></span>
<span id="mx缩放粒度"></span>
<span id="scale的逻辑形状"></span>
<span id="scale在片上的位置与分形布局"></span>
<span id="低精度计算与量化"></span>
<span id="mx数据与缩放因子"></span>
<span id="逻辑分组与接口布局"></span>
<span id="将数据与缩放因子传给cube"></span>
<span id="混合位宽计算的阶段安排"></span>
<span id="验证量化结果"></span>

## MX数据格式

### 低精度元素与共享缩放因子

微缩放（Microscaling，MX）用一组低精度元素和一个共享缩放因子表示数据。MXFP8 的元素采用 FP8 格式，MXFP4 的元素采用 FP4 格式。两者都以 32 个元素为一组，使用 E8M0 格式的缩放因子。一个元素参与计算时的数值等于其低精度值乘以所在组的缩放因子。

<figure class="guide-diagram guide-diagram--asc">

![一组 32 个元素共享缩放因子 0.5。低精度值 2 和 4 分别表示数值 1 和 2。](../figures/mx-shared-scale.svg)

<figcaption>同一组内的元素使用同一个缩放因子</figcaption>
</figure>

### MX矩阵乘法

计算 $A_{M \times K} B_{K \times N}$ 的一个输出元素时，取 A 的一行和 B 的一列，沿 K 维将对应元素相乘后求和。A 的这一行每 32 列共享一个缩放因子，B 的这一列每 32 行也共享一个缩放因子。

以 K 为 64 为例，两组各计算一个部分和，再相加得到输出元素。下图中 A、B 的低精度值均为 1，只有缩放因子随组变化。

<figure class="guide-diagram guide-diagram--asc">

![K 为 64 时，前 32 对元素的缩放因子为 0.5 和 1，部分和为 16；后 32 对为 2 和 1，部分和为 64。相加得到 80。](../figures/mx-group-dot-product.svg)

<figcaption>A 的一行与 B 的一列沿 K 维分组计算</figcaption>
</figure>

### 准备数据与缩放因子

算子分别准备 A、B 的低精度数据和缩放因子。以上例为例，A 的每一行需要两个因子，B 的每一列也需要两个因子。下表采用 CANNBot-DSL 示例在 GM 中准备系数 Tensor 的方式，`i` 为 A 的行下标，`j` 为 B 的列下标。

| K 维范围 | A 的系数 Tensor（形状为 `(M, 2)`） | B 的系数 Tensor（形状为 `(N, 2)`） |
| --- | --- | --- |
| 0～31 | `scale_a[i, 0]`，用于 A 第 i 行的前 32 列 | `scale_b[j, 0]`，用于 B 第 j 列的前 32 行 |
| 32～63 | `scale_a[i, 1]`，用于同一行的后 32 列 | `scale_b[j, 1]`，用于同一列的后 32 行 |

数据和缩放因子分别从 GM 搬入 L1。将 A 从 L1 搬入 L0A 时，为 A 指定配套的缩放因子；将 B 搬入 L0B 时，为 B 指定配套的缩放因子。

<figure class="guide-diagram guide-diagram--asc">

![数据和缩放因子分别从 GM 搬入 L1，再配对搬入 L0A 或 L0B。](../figures/mx-scale-transfer.svg)

<figcaption>MX 矩阵操作数与缩放因子的搬运</figcaption>
</figure>

::: info 说明
调用 `mem_copy` 时，通过 `copy_options(mx_scale=...)` 指定 L1 中配套的系数 Tensor，框架根据数据和系数的布局生成搬运参数。矩阵乘加通过 `mx_mode=True` 启用 MX 计算。系数 Tensor 的准备、搬运及结果验证见 [matmul（MX 模式）调用示例](../../api/compute/matrix/matmul-mx.md#调用示例)。
:::
