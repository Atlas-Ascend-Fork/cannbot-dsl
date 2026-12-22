# L1 Buffer→L0A Buffer/L0B Buffer

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

将L1 Buffer矩阵加载到L0A Buffer或L0B Buffer，作为矩阵乘的左、右操作数。通过交换源视图的轴顺序可在搬入时转置；MX搬运可同时加载对应的缩放因子。

L0B Buffer的一个512字节分形可容纳64×16个4位元素、32×16个8位元素、16×16个16位元素或8×16个32位元素。

## 函数原型

```python
mem_copy(
    dst: Tensor | tuple[Tensor, ...] | list[Tensor],
    src: Tensor | tuple[Tensor, ...] | list[Tensor],
    options: CopyOptions | None = None,
) -> None
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `dst` | 输出 | L0A Buffer或L0B Buffer目标Tensor，分别对应左、右操作数。数据目标的元素类型须与源矩阵一致。 |
| `src` | 输入 | L1 Buffer源矩阵Tensor。普通加载直接传源视图；转置加载使用`src.permute(1, 0)`，使参与搬运的源视图与目标逻辑轴匹配。 |
| `options` | 输入 | 可选，默认值为`None`。普通矩阵搬入时省略。MX矩阵使用`copy_options(mx_scale=scale)`，传入与源数据配套的L1 Buffer缩放因子Tensor。数据搬入L0A Buffer时加载ScaleA，搬入L0B Buffer时加载ScaleB，见[MX缩放因子搬运](#mx-量化矩阵)。配置选项见[copy_options参数说明](../../basic/copy-options.md#参数说明)。 |

### 矩阵转置加载

以矩阵乘 $C=A\times B$ 为例，左矩阵 $A$ 的形状为 $(M,K)$，右矩阵 $B$ 的形状为 $(K,N)$。L0A Buffer按 $(M,K)$ 描述左操作数，L0B Buffer按 $(N,K)$ 描述右操作数。L1 Buffer源视图的轴顺序与目标一致时直接搬入，需要交换两轴时，先用`permute(1, 0)`创建源视图，再调用`mem_copy`。

- **搬入L0A Buffer**。L1 Buffer存放 $A$ 时直接搬入，存放 $A^\mathsf{T}$ 时交换两轴。
- **搬入L0B Buffer**。L1 Buffer存放 $B^\mathsf{T}$ 时直接搬入，存放 $B$ 时交换两轴。

下图展示右矩阵从 $(K,N)$ 的L1 Buffer源视图交换两轴后，按 $(N,K)$ 搬入L0B Buffer。`permute`只改变视图，实际数据搬运由`mem_copy`完成。

![右矩阵从L1 Buffer转置加载到L0B Buffer](../../../../../guide/figures/matrix-l1-l0b-layout.svg)

<a id="mx-量化矩阵"></a>

### MX缩放因子搬运

通过`copy_options(mx_scale=scale)`传入与矩阵配套的L1 Buffer缩放因子Tensor。左矩阵搬入L0A Buffer时，ScaleA同时搬入L0A_MX。右矩阵搬入L0B Buffer时，ScaleB同时搬入L0B_MX。

$M$和$N$分别为左右矩阵的非归约轴长度，$K$为归约轴长度，$S$为缩放因子在归约轴上的长度。

| 缩放因子类型 | 沿归约轴的对应关系 | ScaleA的逻辑形状 | ScaleB的逻辑形状 |
| --- | --- | --- | --- |
| `fp8_e8m0` | 每64个数据元素对应两个缩放因子，$S=2\lceil K/64\rceil$。 | $(M,S)$ | $(S,N)$ |
| `hif4_scale`（用于`hif4x2`） | 每64个数据元素对应一个缩放因子，$S=\lceil K/64\rceil$。 | $(M,S)$ | $(N,S)$ |

下图展示`fp8_e8m0`类型的ScaleA在L0A_MX中的物理排布。沿 $M$ 轴取16个元素、沿缩放因子轴取2个元素，组成一个32字节分形。

![ScaleA在L0A_MX Buffer中的分形排布](../../../../figures/scalea_l0a_fractal.svg)

### 支持的数据类型

搬入L0A或L0B时，源矩阵和目的矩阵的元素类型须一致。

| 搬运场景 | 支持的元素类型 |
| --- | --- |
| 普通矩阵搬入L0A或L0B | `int8`、`uint8`、`int16`、`uint16`、`int32`、`uint32`、`float16`、`bfloat16`、`float32`、`hifloat8`、`float8_e4m3fn`、`float8_e5m2`、`int4x2`、`fp4x2_e2m1`、`fp4x2_e1m2` |
| L0B二维分形转置重复搬运 | `int8`、`uint8`、`int32`、`uint32`、`float16`、`bfloat16`、`float32`、`hifloat8`、`float8_e4m3fn`、`float8_e5m2`、`int4x2`、`fp4x2_e2m1`、`fp4x2_e1m2` |
| MX搬入L0A或L0B | 矩阵元素支持`float8_e4m3fn`、`float8_e5m2`、`fp4x2_e2m1`、`fp4x2_e1m2`。配套的缩放系数使用`float8_e8m0`。 |

## 返回值说明

返回`None`。搬运结果写入`dst`。

## 约束说明

- L1源起点须按32字节对齐，L0A、L0B目标起点须按512字节对齐。
- 除GEMV左操作数搬入场景外，源和目标均须采用NZ或ZN分形布局。GEMV左操作数的搬入要求见[GEMV特性说明](../../../compute/matrix/mmad-features/key-features-gemv.md)。

## 调用示例

<a id="l1-l0-transpose-matmul-example"></a>

### 矩阵转置加载

演示L1 Buffer→L0A Buffer/L0B Buffer转置加载和L1 Buffer→BIAS偏置加载，再执行带偏置的矩阵乘。结果与Host的`a_t.T @ b + bias`比较；`float16`偏置在加载到BIAS时转换为`float32`。

```python
import cannbotdsl as cbd
import torch
import torch_npu

M, K, N = 32, 64, 48

@cbd.kernel
def transpose_matmul_kernel(a_t, b, bias, out):
    l1_a = cbd.Buffer(cbd.MemLoc.L1, cbd.dtypes.float16, cbd.make_layout((K, M)))
    l1_b = cbd.Buffer(cbd.MemLoc.L1, cbd.dtypes.float16, cbd.make_layout((K, N)))
    l0a = cbd.Buffer(cbd.MemLoc.L0A, cbd.dtypes.float16, cbd.make_layout((M, K)))
    l0b = cbd.Buffer(cbd.MemLoc.L0B, cbd.dtypes.float16, cbd.make_layout((N, K)))
    l0c = cbd.Buffer(cbd.MemLoc.L0C, cbd.dtypes.float32, cbd.make_layout((M, N)))
    l1_bias = cbd.Buffer(cbd.MemLoc.L1, cbd.dtypes.float16, cbd.make_layout((N,)), data_format="nd")
    bias_table = cbd.Buffer(cbd.MemLoc.BIAS, cbd.dtypes.float32, cbd.make_layout((N,)))
    cbd.mem_copy(l1_bias, bias)
    cbd.mem_copy(bias_table, l1_bias)
    cbd.mem_copy(l1_a, a_t)
    cbd.mem_copy(l1_b, b)
    cbd.mem_copy(l0a, l1_a.permute(1, 0))
    cbd.mem_copy(l0b, l1_b.permute(1, 0))
    cbd.matmul(l0c, l0a, l0b, bias=bias_table, init=True)
    cbd.mem_copy(out, l0c)

@cbd.host
def launch(a_t, b, bias, out):
    transpose_matmul_kernel[1](a_t, b, bias, out)

def main():
    a_t_cpu = ((torch.arange(K * M).reshape(K, M) % 7) - 3).to(torch.float16)
    b_cpu = ((torch.arange(K * N).reshape(K, N) % 5) - 2).to(torch.float16)
    a_t, b = a_t_cpu.to("npu:0"), b_cpu.to("npu:0")
    out = torch.empty((M, N), dtype=torch.float32, device="npu:0")
    bias_cpu = (torch.arange(N) % 11 - 5).to(torch.float16)
    bias = bias_cpu.to("npu:0")
    launch(a_t, b, bias, out)
    torch.npu.synchronize()
    reference = a_t_cpu.float().t() @ b_cpu.float() + bias_cpu.float()
    torch.testing.assert_close(out.cpu(), reference, rtol=0, atol=0)
    print("L1->L0A/L0B transpose matmul with bias passed")

if __name__ == "__main__":
    main()
```

预期结果：

```text
L1->L0A/L0B transpose matmul with bias passed
```

输出与`a_t_cpu.float().t() @ b_cpu.float() + bias_cpu.float()`完全一致。

<a id="mx-缩放因子示例"></a>

### MX缩放因子搬运

以下示例将MXFP8矩阵和缩放因子先搬入L1 Buffer，再将左右矩阵分别搬入L0A Buffer和L0B Buffer，同时将缩放因子分别搬入L0A_MX和L0B_MX。执行MX矩阵乘后，在Host侧校验结果。

这里 $M=N=K=128$，所以 $S=4$。Host侧以`int8`保存FP8和E8M0的原始字节，L1 Buffer中的Tensor则声明为相应的实际数据类型。

```python
import cannbotdsl as cbd
import torch
import torch_npu


M = N = K = 128
S = 2 * ((K + 63) // 64)
FP8 = cbd.dtypes.float8_e4m3fn
E8M0 = cbd.dtypes.float8_e8m0


@cbd.kernel
def mx_copy_kernel(a, b, sa,
                   sb, out):
    l1a = cbd.RingBuffer(cbd.MemLoc.L1, FP8, cbd.make_layout((M, K)),
                        depth=1, data_format="nz").next_write()
    l1b = cbd.RingBuffer(cbd.MemLoc.L1, FP8, cbd.make_layout((N, K)),
                        depth=1).next_write()
    l1sa = cbd.RingBuffer(cbd.MemLoc.L1, E8M0, cbd.make_layout((S, M)),
                         depth=1).next_write().permute(1, 0)
    l1sb = cbd.RingBuffer(cbd.MemLoc.L1, E8M0, cbd.make_layout((S, N)),
                         depth=1).next_write()
    l0a = cbd.RingBuffer(cbd.MemLoc.L0A, FP8, cbd.make_layout((M, K)),
                        depth=1, data_format="nz").next_write()
    l0b = cbd.RingBuffer(cbd.MemLoc.L0B, FP8, cbd.make_layout((N, K)),
                        depth=1).next_write()
    l0c = cbd.RingBuffer(cbd.MemLoc.L0C, cbd.dtypes.float32,
                        cbd.make_layout((M, N)), depth=1,
                        data_format="nz").next_write()

    cbd.mem_copy(l1a, a.view(dtype=FP8))
    cbd.mem_copy(l1b, b.view(dtype=FP8))
    cbd.mem_copy(l1sa, sa.view(dtype=E8M0))
    cbd.mem_copy(l1sb, sb.view(dtype=E8M0).permute(0, 2, 1).flatten(0, 1))
    cbd.mem_copy(l0a, l1a, options=cbd.copy_options(mx_scale=l1sa))
    cbd.mem_copy(l0b, l1b, options=cbd.copy_options(mx_scale=l1sb))
    result = cbd.matmul(l0c, l0a, l0b, init=True, mx_mode=True)
    cbd.mem_copy(out, result)


@cbd.host
def mx_copy(a, b, sa,
            sb, out):
    mx_copy_kernel[1](a, b, sa, sb, out)


def main():
    torch.manual_seed(0)
    a8 = (torch.randn(M, K) * 0.3).clamp(-1, 1).to(torch.float8_e4m3fn)
    b8 = (torch.randn(N, K) * 0.3).clamp(-1, 1).to(torch.float8_e4m3fn)
    a = a8.view(torch.int8).to("npu:0")
    b = b8.view(torch.int8).to("npu:0")
    # e8m0 编码 127 表示缩放因子 1。
    sa = torch.full((M, S), 127, dtype=torch.int8, device="npu:0")
    sb = torch.full((S // 2, N, 2), 127, dtype=torch.int8, device="npu:0")
    out = torch.zeros((M, N), dtype=torch.float32, device="npu:0")
    mx_copy(a, b, sa, sb, out)
    torch.npu.synchronize()
    reference = a8.float() @ b8.float().t()
    error = (out.cpu() - reference).abs().max()
    assert error < 0.2 * reference.abs().max()
    print("mx_scale example passed")


if __name__ == "__main__":
    main()
```

预期结果：

```text
mx_scale example passed
```

使用单位缩放因子的MX矩阵乘与FP8参考结果在示例设定的误差范围内一致。
