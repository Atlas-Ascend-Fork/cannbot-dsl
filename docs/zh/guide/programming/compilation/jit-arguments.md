# 参数规格与形状

<span id="参数规格与动态形状"></span>

<span id="配置与运行时参数"></span>
<span id="参数规格类型"></span>
<span id="用-dim-描述动态stride"></span>
<span id="核函数中的动态形状"></span>
<span id="动态shape在kernel里怎么用"></span>
<span id="jit-arguments-s0"></span>
<span id="两种调用路径"></span>
<span id="jit-arguments-s1"></span>
<span id="路径一-直接调用-即时编译"></span>
<span id="路径二-提前编译-得到可复用的程序"></span>
<span id="jit-arguments-s2"></span>
<span id="tensorspec"></span>
<span id="datastruct-成组传递配置"></span>
<span id="jit-arguments-s5"></span>
<span id="决策清单"></span>
<span id="jit-arguments-s6"></span>
<span id="下一步"></span>
<span id="jit-arguments-s7"></span>
<span id="类型与容量限制"></span>
<span id="dim-给动态维度命名"></span>

编译前，可以用 `TensorSpec` 声明程序接受的Tensor形状、元素类型和 `stride`。例如，一维输入可以固定为1000个元素，也可以在1至1024个元素之间变化。

## Tensor与参数规格

实际Tensor保存本次计算的数据，参数规格描述程序能够接受怎样的输入。显式编译时提供规格，执行时提供实际Tensor。

| 内容 | 实际Tensor | TensorSpec |
| --- | --- | --- |
| 形状 | 本次输入的实际维度长度 | 固定长度，或允许变化的维度 |
| 元素类型 | 实际元素的数据类型 | 程序要求的数据类型 |
| `stride` | 本次输入的 `stride`，例如 `(1,)` | 程序接受的 `stride` |
| 元素数值 | 本次参与计算的数据 | 不包含元素数值 |

<span id="列表与结构化参数"></span>

::: details 单个Tensor参数与Tensor列表参数
若Host入口分别接收输入和输出两个Tensor，显式编译时为每个参数各传一个 `TensorSpec`。当一个参数接收一整个Tensor列表时，使用 `TensorListSpec` 描述列表中每个Tensor的规格和列表长度。

```python
element = cbd.TensorSpec((64,), cbd.dtypes.float32)
xs_spec = cbd.TensorListSpec(element, length=2)
```

这里 `64` 是每个Tensor的元素个数，`2` 是列表中的Tensor个数。Host入口用 `xs: cbd.TensorList` 接收这个列表。完整调用示例见 [TensorListSpec](../../../api/compilation/host/specs/tensor_list_spec.md)。
:::

<span id="声明固定形状"></span>
<span id="声明静态shape"></span>
<span id="声明动态维度"></span>
<span id="声明动态shape"></span>

## 静态shape与动态shape

以一维连续的 `float32` Tensor 为例，省略 `stride` 时，框架推导出的值为 `(1,)`。

| 形状声明 | `TensorSpec` 中的shape | 程序接受的输入长度 |
| --- | --- | --- |
| 静态shape | `(1000,)` | 固定为1000 |
| 动态shape | `(N,)`，其中 `N = cbd.Dim("N", min=1, max=1024)` | 同一程序可接受1至1024之间的任一整数长度 |

<span id="使复制实现接受不同长度"></span>

## 同一核函数如何处理静态和动态shape

本例将输入Tensor复制到相同形状的输出Tensor。核函数根据输入的实际长度确定需要处理多少个数据块，每块最多128个元素。

```python
import cannbotdsl as cbd


@cbd.kernel
def copy_blocks(x: cbd.Tensor, out: cbd.Tensor):
    buf = cbd.Buffer(cbd.MemLoc.UB, x.dtype, cbd.make_layout((128,)))
    blocks = (x.shape[0] + 127) // 128
    for t in cbd.range(blocks):
        src = cbd.tile_slice(x, (128,), (t,))
        dst = cbd.tile_slice(out, (128,), (t,))
        active = buf[:src.shape[0],]
        cbd.mem_copy(active, src)
        cbd.mem_copy(dst, active)


@cbd.host
def run_copy(x: cbd.Tensor, out: cbd.Tensor):
    copy_blocks[1](x, out)
```

长度为1000时，核函数处理8个数据块，最后一块包含104个元素。`tile_slice`给出每块的实际形状，UB切片`active`使用相同的有效长度。

<span id="编译并传入实际数据"></span>

::: info 静态shape与动态shape如何确定块数
以下三种调用方式使用同一个Host入口。假设 `x` 和 `out` 都是长度为1000、连续存储的一维 `float32` NPU Tensor。

**静态shape**

- **直接调用Host入口**。执行 `run_copy(x, out)` 时，框架按实际Tensor的shape `(1000,)` 等条件匹配程序。已有匹配产物时直接使用，默认配置下未命中时按该规格编译。
- **显式编译**。用 `(1000,)` 声明固定长度。输入 `x` 和输出 `out` 的规格相同，编译时为两者传入同一个 `fixed_spec`。

```python
fixed_spec = cbd.TensorSpec((1000,), cbd.dtypes.float32)
program = cbd.compile(run_copy, fixed_spec, fixed_spec)
program(x, out)
```

按静态shape编译时，框架将 `x.shape[0]` 作为常量1000，编译时即可将 `(1000 + 127) // 128` 算成8，这称为常量折叠。

**动态shape**

用 `Dim` 声明长度范围为1至1024，再用这个维度声明输入和输出的规格。

```python
length = cbd.Dim("N", min=1, max=1024)
dynamic_spec = cbd.TensorSpec((length,), cbd.dtypes.float32)
program = cbd.compile(run_copy, dynamic_spec, dynamic_spec)
program(x, out)
```

这里的 `x.shape[0]` 在执行时才确定，因此编译时无法把块数 `(x.shape[0] + 127) // 128` 折叠成常量。每次执行时，核函数按实际长度计算 `blocks`，循环次数随之确定。同一份程序处理长度 1000 的输入时循环 8 次，处理长度 64 的输入时循环 1 次。
:::

<span id="描述非连续输入"></span>

## 用 stride 声明二维输入的行间距

二维 Tensor 每行有 128 个元素。连续存储时，相邻两行的起点相隔 128 个元素，`stride` 为 `(128, 1)`。如果两行之间还留有 128 个元素的空间，`stride` 就是 `(256, 1)`。下面用动态维度 `S` 表示行间距，使同一个规格能接收这两种输入。

```python
rows = cbd.Dim("M", min=1)
row_stride = cbd.Dim("S", min=128)
spec_2d = cbd.TensorSpec(
    (rows, 128), cbd.dtypes.float32, stride=(row_stride, 1)
)
```

本例固定每行128列，`stride[1]` 为1。执行时从实际Tensor取得行数和 `stride[0]`。核函数的访问和搬运须支持这些输入排列，二维搬运示例见[多维数据分块与搬运](../model/data-organization/multidimensional-layout.md)。
