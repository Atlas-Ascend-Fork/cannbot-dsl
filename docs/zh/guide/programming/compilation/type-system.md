# 编译期与运行时

<span id="什么是编译期值-什么是运行期值"></span>
<span id="什么是编译期值-什么是运行时值"></span>
<span id="规则一-运行期值不能进只接受编译期值的接口"></span>
<span id="规则一-运行时值不能进只接受编译期值的接口"></span>
<span id="规则二-运行期值不能决定片上资源的物理容量"></span>
<span id="规则二-运行时值不能决定片上资源的物理容量"></span>
<span id="type-system-s0"></span>
<span id="type-system-s3"></span>
<span id="type-system-s2"></span>
<span id="control-flow-s0"></span>
<span id="type-system-s1"></span>
<span id="三类值"></span>
<span id="片上容量与有效长度"></span>
<span id="类成员与核函数参数"></span>
<span id="type-system-s5"></span>
<span id="数值转换与按字节重新解释"></span>
<span id="type-system-s7"></span>
<span id="数值转换"></span>
<span id="type-system-s9"></span>
<span id="排查速查"></span>
<span id="type-system-s4"></span>
<span id="边界规则"></span>
<span id="type-system-s6"></span>
<span id="python能力的可用范围"></span>
<span id="global-与-nonlocal"></span>
<span id="functools-lru-cache"></span>
<span id="type-system-s10"></span>
<span id="下一步"></span>
<span id="示例中的打印方式"></span>
<span id="python调用代码与设备控制流"></span>
<span id="规则三-类型在控制流里必须保持一致"></span>
<span id="规则四-控制流内创建的资源不能带出"></span>
<span id="用运行时数据控制本次计算"></span>
<span id="编译期配置、运行时标量与tensor"></span>
<span id="传递配置与中间结果"></span>
<span id="编译期配置与运行时数据"></span>
<span id="配置与数据分别何时使用"></span>
<span id="用固定配置选择实现"></span>
<span id="对象配置与本次调用的数据"></span>
<span id="组织固定配置与本次输入"></span>

下面的核函数将一维 Tensor `x` 复制到输出 `out`，每块最多复制 128 个元素。块数 `blocks` 由输入长度 `x.shape[0]` 决定。这个长度可以在编译时固定，也可以由调用方在运行时传入。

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

<span id="编译期值与运行时值"></span>

<span id="与参数规格的关系"></span>

<span id="复制示例中的两类值"></span>

## 输入长度与块数何时确定

同一个 `run_copy` 可以按静态 shape 或动态 shape 编译。下面分别为输入和输出指定相同的规格。

```python
fixed = cbd.TensorSpec((1000,), cbd.dtypes.float32)
fixed_program = cbd.compile(run_copy, fixed, fixed)

n = cbd.Dim("N", min=1, max=1024)
dynamic = cbd.TensorSpec((n,), cbd.dtypes.float32)
dynamic_program = cbd.compile(run_copy, dynamic, dynamic)
```

| 编译时声明的 shape | 核函数何时取得 `x.shape[0]` | `blocks` 如何确定 |
| --- | --- | --- |
| 静态 shape（固定为 `(1000,)`） | 编译时已知长度为 1000 | 框架在编译时将 `(1000 + 127) // 128` 算成 8 |
| 动态 shape（`(n,)`） | 执行时从本次输入取得长度 | 核函数在运行时计算块数。同一程序传入长度 1000 时处理 8 块，传入长度 64 时处理 1 块 |

两种程序的元素类型都是 `float32`，UB 缓冲区都容纳 128 个元素，这些在编译时就已确定。要复制的元素值则在每次执行时从 `x` 读取。

<figure class="guide-diagram guide-diagram--asc">

![编译期值用于生成程序，运行时值由编译后的程序接收和处理。](../../figures/dsl-configuration-and-data.svg)

<figcaption>编译期值与运行时值</figcaption>
</figure>

## 声明编译期常量参数

上例的块大小 128 写在核函数中。如果希望调用方选择块大小，可以把它改成参数 `block_size`，用 `cbd.Constexpr[int]` 声明它的值在编译时确定。

```python
import cannbotdsl as cbd


@cbd.kernel
def copy_configured(
    x: cbd.Tensor, out: cbd.Tensor, block_size: cbd.Constexpr[int]
):
    buf = cbd.Buffer(
        cbd.MemLoc.UB, x.dtype, cbd.make_layout((block_size,))
    )
    blocks = (x.shape[0] + block_size - 1) // block_size
    for t in cbd.range(blocks):
        src = cbd.tile_slice(x, (block_size,), (t,))
        dst = cbd.tile_slice(out, (block_size,), (t,))
        active = buf[:src.shape[0],]
        cbd.mem_copy(active, src)
        cbd.mem_copy(dst, active)


@cbd.host
def run_configured(
    x: cbd.Tensor, out: cbd.Tensor, block_size: cbd.Constexpr[int]
):
    copy_configured[1](x, out, block_size)
```

`block_size`须为正整数。它决定缓冲区容量和每次处理的数据量。假设 `x` 和 `out` 是形状相同的一维 `float32` NPU Tensor，调用 Host 入口时可指定块大小为 128。

```python
run_configured(x, out, 128)
```

框架按`block_size=128`生成相应程序。改为256时，缓冲区容量和分块方式随之变化，需要使用与该配置匹配的编译结果。

::: info 说明
`Constexpr[int]`用于参数注解，调用时传入普通整数，例如128。运行时整数参数则使用`cbd.dtypes.int32`等数据类型注解，其数值在每次执行时传入。两种参数的用途不同：前者参与生成程序，后者供生成的程序执行计算。
:::

## 显式选择编译期控制流

根据编译期值选择实现或展开循环时，使用以下写法：

| 用途 | 写法 | 处理方式 |
| --- | --- | --- |
| 编译期分支 | `if cbd.const_expr(condition):` | 在编译时选择分支 |
| 编译期计数循环 | `for i in cbd.range_constexpr(4):` | 在编译时展开4次迭代 |
| 编译期条件循环 | `while cbd.const_expr(condition):` | 编译时判断条件。条件为真就展开一次循环体，再判断更新后的条件 |

例如，`block_size` 是编译期参数，可以用 `if cbd.const_expr(block_size == 128):` 为不同块大小选择实现。前面的分块复制示例使用动态 shape 时，块数 `blocks` 由本次输入的长度决定，因此用 `for t in cbd.range(blocks):` 在运行时遍历数据块。

普通控制流的写法与约束见[控制流](./staging.md)。
