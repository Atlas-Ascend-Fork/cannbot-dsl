# 矩阵乘加

<span id="compute-s1"></span>
<span id="矩阵操作数与累加结果"></span>
<span id="计算语义"></span>
<span id="准备操作数并完成计算"></span>
<span id="compute-s11"></span>
<span id="矩阵计算配置"></span>
<span id="compute-s12"></span>
<span id="cube-and-mix-s3"></span>
<span id="准备数据并执行一次乘法"></span>
<span id="精度与计算模式"></span>
<span id="搬运与矩阵计算的同步"></span>
<span id="矩阵乘法示例"></span>
<span id="矩阵计算能力说明"></span>

操作数准备到L0A、L0B后，使用`matmul`执行矩阵乘加。本节介绍计算范围、累加与Bias初始化，以及同步和完整示例。

## 矩阵形状与计算结果

矩阵乘法按以下关系定义：

$$
C_{M\times N}=A_{M\times K}B_{K\times N},\qquad
C[i,j]=\sum_{k=0}^{K-1}A[i,k]B[k,j].
$$

M为输出行数，N为输出列数，K为归约轴的长度。计算一个输出元素时，取A的一行和B的一列，沿K轴将对应元素相乘并求和。

<figure class="guide-diagram guide-diagram--asc" tabindex="0" aria-label="A的一行与B的一列沿K轴相乘并求和，得到C中的一个元素">

![输入A为16行32列、B为32行48列，沿长度为32的K轴归约后输出C为16行48列。](../../../figures/matrix-reduction-axis.svg)

<figcaption>矩阵乘法中的输出维度与K归约轴</figcaption>
</figure>

例如，A、B的所有元素均为1，K为32时，每个输出元素均为32。

::: info 说明
`matmul`根据左右操作数的视图确定M、N、K，并结合目的Tensor布局生成矩阵乘加操作。调用时无需额外传入这三个尺寸，算子代码通过Tensor定义本次计算的数据块。
:::

## 初始化与累加

`matmul`既可以计算一个新的输出块，也可以在L0C已有结果上继续累加。不传入Bias时：

| 配置 | 计算 |
| --- | --- |
| `init=True` | 从0开始，得到本次输入矩阵的乘积 |
| `init=False` | 将本次乘积加到L0C已有结果 |

例如，K共64个元素，分两次各处理32个。`a_first`、`a_second`为形状`(16, 32)`的L0A操作数；`b_first`、`b_second`为形状`(48, 32)`的L0B操作数：

```python
import cannbotdsl as cbd

acc = cbd.matmul(acc, a_first, b_first, init=True)
acc = cbd.matmul(acc, a_second, b_second, init=False)
```

令`a_first`、`a_second`、`b_first`、`b_second`中的元素全部为1：

1. 第一次调用使用`a_first`、`b_first`，沿长度为32的K轴计算，并从0开始累加，`acc`中的每个元素变为32。
2. 第二次调用使用`a_second`、`b_second`，又得到每个元素均为32的乘积，并加到已有`acc`上，`acc`中的每个元素变为64。

`matmul` 返回表示本次结果的 Tensor。上例将它保存为 `acc`，两次调用使用同一块 L0C 缓冲区。第二次 `matmul` 直接在第一次的部分和上累加，两次调用之间无需手动插入同步。完成两段 K 的计算后，`acc` 中就是形状为 `(16, 48)` 的最终结果。

## Bias初始化

需要计算`A × B + Bias`时，将长度为N的Bias向量搬入BiasTable Buffer（`MemLoc.BIAS`），并在第一次乘加时传给`matmul`。Bias的第`j`个值加到输出的第`j`列，所有输出行共用同一组N个偏置值。图中以K=32、矩阵输入元素全为1、Bias各项为2为例，输出各项为34。


<figure class="guide-diagram guide-diagram--asc" tabindex="0" aria-label="48个偏置值分别对应48列，16个输出行共用同一组Bias。">

![48个偏置值分别对应48列，16个输出行共用同一组Bias。](../../../figures/matrix-bias-broadcast.svg)

<figcaption>Bias按列对应，沿输出行复用</figcaption>
</figure>

下面的`gm_bias`包含48个`float32`元素，`a_l0`、`b_l0`已按本节形状准备好：

```python
bias_l1 = cbd.Buffer(
    cbd.MemLoc.L1, cbd.dtypes.float32, cbd.make_layout((48,)), data_format="nd"
)
bias_buf = cbd.Buffer(cbd.MemLoc.BIAS, cbd.dtypes.float32, cbd.make_layout((48,)))
cbd.mem_copy(bias_l1, gm_bias)
cbd.mem_copy(bias_buf, bias_l1)
acc = cbd.matmul(acc, a_l0, b_l0, bias=bias_buf, init=True)
```

::: info 说明
**Bias从GM搬入L1**

| 属性 | 源Tensor `gm_bias` | 目的Tensor `bias_l1` |
| --- | --- | --- |
| 形状 `shape` | `(48,)` | `(48,)` |
| 数据类型 `dtype` | `float32` | `float32` |
| 存储位置 `memloc` | GM | L1 |
| 数据格式 `data_format` | `"nd"` | `"nd"` |
| 存储排布 `physical_layout` | 48个元素连续存放 | 48个元素连续存放 |

**自动处理：** 根据两端的`shape=(48,)`及连续ND布局，框架完成Bias的GM→L1搬运。
:::

::: info 说明
**Bias从L1加载到BIAS**

| 属性 | 源Tensor `bias_l1` | 目的Tensor `bias_buf` |
| --- | --- | --- |
| 形状 `shape` | `(48,)` | `(48,)` |
| 数据类型 `dtype` | `float32` | `float32` |
| 存储位置 `memloc` | L1 | BIAS |
| 数据格式 `data_format` | `"nd"` | `"nd"` |
| 存储排布 `physical_layout` | 48个元素连续存放 | 48个元素连续存放 |

**自动处理：** 根据两端的`shape=(48,)`及连续ND布局，框架将48个偏置值加载到BIAS，供本次乘加初始化使用。
:::

若矩阵输入均为1、K为32，Bias各项均为2，则输出各项为34。沿K维继续计算时，后续乘加使用已有累加值，Bias的组合要求见[matmul](../../../../api/compute/matrix/matmul.md#初始化与累加)。

## 输入类型与累加类型

输入类型决定乘法的数据精度，累加类型决定部分和的保存方式。常见组合包括：

| 左右输入的数据类型 | L0C累加数据类型 |
| --- | --- |
| 均为`float16` | `float32` |
| 均为`bfloat16` | `float32` |
| 均为`int8` | `int32` |

最终输出类型还可以在搬出时转换。更多组合、HF32及矩阵计算配置见[matmul](../../../../api/compute/matrix/matmul.md)。使用 MX 格式时，还需为左右操作数分别准备[共享缩放因子](../../../appendix/data-types.md#mx数据格式)。

## 矩阵计算的同步

搬运与计算由不同的硬件单元执行。一次矩阵计算包含以下依赖：

| 后续操作 | 需要完成的前置访问 |
| --- | --- |
| 从L1加载到L0A、L0B | 输入已写入对应L1缓冲区 |
| 执行矩阵乘加 | 操作数已加载到L0A、L0B |
| 搬出L0C结果 | 本次矩阵乘加已写入结果 |
| 覆盖并复用输入或结果缓冲区 | 此前对该缓冲区的读取已完成 |

::: info 说明
使用框架管理的Buffer、RingBuffer时，CANNBot-DSL根据实际Tensor读写关系生成这些同步。因此开发者通过Tensor指定每次访问的区域，并安排搬运、计算和缓冲区复用的顺序即可。
:::

## Cube矩阵计算示例

下面计算`C = A @ B`：输入A、B是连续ND格式的`float16` GM Tensor，形状分别为`(16, 32)`、`(32, 48)`；输出为形状`(16, 48)`的`float32` GM Tensor。

```python
import cannbotdsl as cbd

@cbd.kernel
def matmul_tile(a, b, out):
    a_l1 = cbd.Buffer(cbd.MemLoc.L1, a.dtype, cbd.make_layout((16, 32)))
    b_l1 = cbd.Buffer(cbd.MemLoc.L1, b.dtype, cbd.make_layout((32, 48)))
    a_l0 = cbd.Buffer(cbd.MemLoc.L0A, a.dtype, cbd.make_layout((16, 32)))
    b_l0 = cbd.Buffer(cbd.MemLoc.L0B, b.dtype, cbd.make_layout((48, 32)))
    acc = cbd.Buffer(cbd.MemLoc.L0C, cbd.dtypes.float32, cbd.make_layout((16, 48)))

    # 1. 将A、B从GM搬入L1。
    cbd.mem_copy(a_l1, a)
    cbd.mem_copy(b_l1, b)

    # 2. 加载L0操作数，右输入按(N, K)组织。
    cbd.mem_copy(a_l0, a_l1)
    cbd.mem_copy(b_l0, b_l1.permute(1, 0))

    # 3. 初始化L0C，计算矩阵乘法。
    acc = cbd.matmul(acc, a_l0, b_l0, init=True)

    # 4. 将结果搬回GM。
    cbd.mem_copy(out, acc)

@cbd.host
def run(a, b, out):
    matmul_tile[1](a, b, out)
```

本例L1中的B按`(K, N)`保存，L0B按`(N, K)`声明。`b_l1.permute(1, 0)`将L1数据按`(N, K)`的坐标访问，供后续`mem_copy`加载到L0B；这一视图操作不移动数据。整个核函数计算的结果为`A @ B`。

掌握单次矩阵乘加后，可继续阅读[矩阵计算进阶](./matrix-accumulation.md)，学习输出任务划分、核内L1/L0分块与K维累加。
