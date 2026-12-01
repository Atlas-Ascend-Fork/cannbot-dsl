# 控制流

<span id="分支"></span>
<span id="编译期分支-const-expr"></span>
<span id="code-generation-s3"></span>
<span id="control-flow-s0"></span>
<span id="control-flow-s1"></span>
<span id="支持的写法"></span>
<span id="control-flow-s2"></span>
<span id="核心对照表"></span>
<span id="control-flow-s3"></span>
<span id="control-flow-s9"></span>
<span id="control-flow-s8"></span>
<span id="control-flow-s5"></span>
<span id="典型违规与改法"></span>
<span id="control-flow-s7"></span>
<span id="下一步"></span>
<span id="根据固定配置选择分支"></span>
<span id="根据固定配置选择实现"></span>
<span id="运行时索引与数据范围"></span>
<span id="条件表达式与-min-max"></span>
<span id="根据条件重复处理"></span>
<span id="根据输入数据选择分支"></span>
<span id="运行时分支"></span>
<span id="按输入决定循环结束位置"></span>
<span id="循环"></span>
<span id="分支与循环"></span>
<span id="control-flow-s4"></span>
<span id="control-flow-s11"></span>
<span id="while"></span>
<span id="control-flow-s12"></span>
<span id="for-else-while-else"></span>
<span id="control-flow-s10"></span>
<span id="常见的-for-写法"></span>
<span id="按数据块循环"></span>
<span id="设备控制流的六条约束"></span>
<span id="变量与资源的使用要求"></span>

<span id="支持的语法与表达式"></span>

<span id="装饰器与执行位置"></span>

## Python语法与内置函数

以下Python语法和内置函数均可直接用于`@host`、`@kernel`及其调用的`@jit`函数，无需从`cannbotdsl`导入。三个装饰器支持相同的控制流写法；Host函数中的控制流在Host执行，核函数中的控制流在Device执行，`@jit`辅助函数随调用方确定。

| 用途 | 支持的Python写法 |
| --- | --- |
| 条件分支 | `if`、`elif`、`else` |
| 循环 | `for ... in range(...)`、`while`，以及循环的`else`子句 |
| 固定序列迭代 | `for item in (a, b)`、`for item in [a, b]` |
| 条件判断 | `and`、`or`、`not`、比较运算及链式比较 |
| 条件表达式 | `x if condition else y` |
| 条件汇总 | `any((a, b))`、`all((a, b))` |
| 数值选择 | `min(a, b)`、`max(a, b)` |

写法沿用Python，但运行时控制流的类型、作用域和提前退出有额外要求。本页先通过例子说明处理方式，再列出约束及修正方法。

<span id="分支示例"></span>

## 执行时判断与编译时选择

### 执行时判断条件

下面的辅助函数从核函数中调用。`flag`是执行时传入的布尔参数，函数根据它的值返回1或0：

```python
import cannbotdsl as cbd


@cbd.jit
def choose_runtime(flag: cbd.dtypes.bool):
    if flag:
        value = 1
    else:
        value = 0
    return value
```

框架为两个分支生成代码。本次执行传入`True`时返回1，下次传入`False`时返回0，可以使用同一个编译结果。

<span id="编译期控制流"></span>

### 编译时选择分支

需要根据编译期常量决定生成哪段代码时，使用`cbd.const_expr`。下面将参数声明为`Constexpr[bool]`，并在编译时选择分支：

```python
@cbd.jit
def choose_compiletime(enabled: cbd.Constexpr[bool]):
    if cbd.const_expr(enabled):
        value = 1
    else:
        value = 0
    return value
```

按`enabled=True`编译时，只生成返回1的实现；按`False`编译时，只生成返回0的实现。编译期参数的传递方法见[编译期与运行时](./type-system.md#声明编译期常量参数)。

<figure class="guide-diagram guide-diagram--asc">

![运行时分支在编译时保留两条路径，执行时根据条件选择；编译期分支在编译时选择，只生成选中的路径。](../../figures/control-flow-stages.svg)

<figcaption>两种分支的处理时机</figcaption>
</figure>

::: info 与普通Python的区别
普通Python允许在`if True:`中直接`return`。DSL中的普通`if`按运行时分支处理，即使条件写成`True`，也不允许在分支内`return`。条件在编译时已知、并且需要在分支内返回时，写成`if cbd.const_expr(True):`。
:::

<span id="循环示例"></span>

## 循环形式与Python的区别

::: info 适用范围
下表中的DSL行为指`@host`、`@kernel`及其调用的`@jit`函数体内的写法。装饰器外的普通Python调用代码仍遵循Python语义，例如`range(3, 0, -1)`依次取得3、2、1。
:::

| 写法 | 处理方式 | 与普通Python的区别 |
| --- | --- | --- |
| `for i in range(start, stop, step)` | 生成运行时计数循环，范围可使用运行时整数 | 在上述DSL函数体内，步长`step`必须大于0 |
| `for i in cbd.range(...)` | 生成运行时计数循环，可设置`unroll=N`或`unroll_full=True` | 框架扩展，需导入`cannbotdsl`；不能在普通Python函数中独立使用 |
| `for i in cbd.range_constexpr(...)` | 编译时遍历整数范围并展开循环 | 范围须在编译时确定，沿用Python `range`的正、负步长规则 |
| `for item in (a, b)`或固定列表 | 编译时遍历已确定的序列 | 不能将运行时Tensor作为待遍历序列 |
| `while condition` | 执行时反复判断条件 | 不能通过`break`、`continue`、`return`或`raise`提前退出运行时控制流 |
| `while cbd.const_expr(condition)` | 编译时逐次判断并展开循环 | 每次判断都须在编译时确定 |

例如，以下两种写法都将0、1、2、3相加，得到6：

```python
# 生成循环，循环次数为4。
total = 0
for i in range(4):
    total = total + i

# 编译时展开4次迭代。
total = 0
for i in cbd.range_constexpr(4):
    total = total + i
```

第二种写法在生成程序时依次处理4次循环体，相当于依次生成加0、加1、加2、加3的计算。第一种写法先生成循环，再由编译器进行循环优化。

::: info 循环展开选项
`cbd.range(4, unroll=2)`向编译器请求每组展开2次迭代；`cbd.range(4, unroll_full=True)`请求展开全部4次迭代。需要在生成程序时逐次执行循环体，则使用上例中的`cbd.range_constexpr(4)`。
:::


::: warning 避免在编译期展开大循环
`cbd.range_constexpr(n)` 要求 `n` 在编译时已知。框架在编译时逐次执行循环体。若每次迭代都生成搬运或计算操作，迭代次数越多，生成的代码就越多，编译可能长时间没有响应。

遍历大量数据块时，即使块数在编译时已知，也建议写成 `for t in cbd.range(blocks):`，让核函数在运行时循环处理。仅在迭代次数较少且需要按迭代展开代码时使用 `cbd.range_constexpr`。
:::

<span id="使用约束与示例"></span>

## 使用约束

在`@host`、`@kernel`及其调用的`@jit`函数中编写运行时分支和循环时，需要遵守以下要求。框架在编译时检查这些要求。

| 场景 | 要求 | 常用写法 |
| --- | --- | --- |
| 分支结束后使用变量 | 每条可能路径都须给出确定值 | 在分支前初始化，或在`if`、`else`中分别赋值 |
| 跨分支或循环更新变量 | 数据类型和容器结构须兼容 | 保持变量类型、容器种类和元素数量一致 |
| 分支外使用Tensor视图 | 运行时分支内新建的局部视图不能直接带出 | 将后续共用的视图定义在分支外 |
| 循环后保留迭代中的值 | 运行时循环变量只能在循环体内使用 | 在循环前初始化另一个变量，在循环中更新它 |
| 提前结束处理 | 不能用`break`、`continue`、`return`、`raise`跳出运行时控制流 | 将结束条件写入循环范围或条件，返回结果写在函数体最外层 |
| 使用编译期条件 | `const_expr`的条件须在编译时确定 | 根据运行时数据判断时，使用普通`if`或`while` |

下方代码片段写在核函数或由核函数调用的`@jit`函数内；`flag`为运行时布尔参数，`out`为包含至少一个`int64`元素的输出Tensor。错误写法与修正可按需要展开查看。

::: info 编译期循环中的提前退出
编译期循环支持`break`结束循环，也支持`continue`跳过本次迭代。根据编译期条件控制这些操作时，使用`if cbd.const_expr(...)`。例如：

```python
for i in cbd.range_constexpr(4):
    if cbd.const_expr(i == 2):
        break
    out[0] = i
```

本例处理0和1两次迭代，在`i == 2`时结束编译期循环。
:::



<span id="分支后使用的变量须有确定值"></span>

:::: details 分支后使用的变量须有确定值

**错误写法**：只在`flag`为真时定义`value`，但分支结束后总会使用它。

```python
if flag:
    value = 1
out[0] = value
```

**修正**：在分支前给出初始值，或在`else`分支中赋值。

```python
value = 0
if flag:
    value = 1
out[0] = value
```

::::

<span id="跨分支传递的类型和结构须兼容"></span>

:::: details 跨分支传递的类型和结构须兼容

**错误写法**：同一变量在一条路径中是`int64`，在另一条路径中变成`float32`。

```python
value = cbd.dtypes.int64(0)
if flag:
    value = cbd.dtypes.float32(1.0)
out[0] = value
```

**修正**：本例将分支内赋值改为`value = cbd.dtypes.int64(1)`。

变量为容器时，还须保持容器类型、嵌套结构和元素数量一致。例如，分支前为`(0,)`，分支内不能改成`[1]`；本例应改为`(1,)`。

::::

<span id="局部tensor和循环变量不能带出作用域"></span>

:::: details 局部Tensor和循环变量不能带出作用域

**错误写法**：即使两个分支都创建同名Tensor视图，也不能直接将它带出分支。

```python
if flag:
    local = out[:1,]
else:
    local = out[:1,]
local[0] = 1
```

**修正**：在分支外创建后续操作需要使用的视图。

```python
local = out[:1,]
if flag:
    local[0] = 1
else:
    local[0] = 0
```

运行时计数循环的变量`i`也只能在循环体中使用。需要保留某次迭代的值时，先在循环前初始化另一个变量，再在循环中更新它。

::::

<span id="运行时控制流不支持提前退出"></span>

:::: details 运行时控制流不支持提前退出

**错误写法**：普通Python支持下列写法，DSL运行时循环不支持。

```python
for i in range(4):
    if i == 2:
        break
    out[0] = i
```

**修正**：本例将终点直接改为2，循环只处理0和1。

```python
for i in range(2):
    out[0] = i
```

在运行时分支或循环内使用`continue`、`return`、`raise`也受此限制。函数体最外层可以使用`return`，前面的两个辅助函数均采用这种写法。


::::

<span id="运行时值不能用作编译期条件"></span>

:::: details 运行时值不能用作编译期条件

**错误写法**：`flag`在执行时传入，不能通过`const_expr`将其变成编译期常量。

```python
if cbd.const_expr(flag):
    out[0] = 1
```

**修正**：根据运行时条件选择写入时，直接使用`if flag:`。

::::

## 条件汇总与数值选择

`min`、`max`可分别传入多个候选值，或传入一个非空元组、列表。只有一个候选值时，使用`min((a,))`或`max((a,))`。

涉及运行时数据时，支持的写法与要求如下：

| 写法 | 支持的例子 | 与普通Python的区别 |
| --- | --- | --- |
| `any`、`all` | `any((x[0] > 0, x[1] > 0))` | 直接在调用处用元组或列表列出条件；不支持`any(v > 0 for v in values)`等生成器写法 |
| `min`、`max` | `max(x[0], x[1])`、`max((x[0], x[1]))` | 比较单个整数或浮点数；不支持`key=`、`default=` |

本表的`x`为至少包含两个元素的数值Tensor。`any`、`all`汇总列出的条件，`min`、`max`选择列出的候选值。


::: warning 运行时整数与浮点数比较
`a`为运行时整数时，`a < 2.5`和`max(a, 2.5)`会在编译时因类型不匹配被拒绝。先用`value = cbd.dtypes.float32(a)`转换，再写`value < 2.5`或`max(value, 2.5)`。
:::
