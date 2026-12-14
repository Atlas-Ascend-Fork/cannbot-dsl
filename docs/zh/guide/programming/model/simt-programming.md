# 线程架构与核函数

SIMT 采用网格（Grid）、线程块（Thread Block）和线程（Thread）三级结构。纯 SIMT 编程时，Host 配置网格和线程块。SIMD 与 SIMT 混合编程时，核函数在 SIMT 区域入口指定线程数。两种方式都通过线程编号分配任务。

## 线程、线程块与网格

| 层次 | 含义 | CANNBot-DSL接口 |
| --- | --- | --- |
| 线程（Thread） | 独立计算下标、读取数据并保存局部值 | `simt.thread_idx()`取得块内线程坐标 |
| 线程块（Thread Block，简称Block） | 一组可通过UB和屏障协作的线程 | `simt.thread_dim()`取得各维线程数 |
| 网格（Grid） | 一次启动的线程块集合 | `simt.block_idx()`取得块坐标，`simt.grid_dim()`取得各维块数 |

![Grid包含多个Block，每个示例Block含128个线程，按32个线程划分Warp。](./figures/simt-thread-hierarchy.svg)

同一个Grid中的线程块采用相同的线程布局。三维配置下，总线程数为Grid各维块数与Block各维线程数的乘积。

线程块是程序中的逻辑工作单位，AIV 是执行它的硬件资源。Block编号用于划分任务，不表示一个永久绑定的物理核编号；也不能据此确定其他Block已经执行完成。

> [!NOTE]说明
> 线程块中的线程通过UB共享数据。不同Block的共享缓冲区不能直接当作同一块内存使用；跨Block交换数据需通过GM及相应同步协议组织。

## 根据线程编号定位数据

一维网格中，全局元素下标按下式计算。接口返回的第0个分量表示x方向：

```python
i = cbd.simt.block_idx()[0] * cbd.simt.thread_dim()[0] + cbd.simt.thread_idx()[0]
```

例如，250个元素使用2个线程块，每块128个线程。第0块的下标为0～127，第1块的下标为128～255，其中128～249对应有效数据。

![Block 0处理0至127，Block 1处理128至249，下标250至255不访问数据。](./figures/simt-thread-indices.svg)

> [!CAUTION]注意
> 线程配置决定启动多少线程，Tensor形状决定可访问的数据范围。程序通过`if i < count:`保护最后一个线程块中的无效下标；框架不会将普通下标访问自动改成尾块切片。

## 让线程循环处理多个元素

一个线程可以处理多个数据位置。以下沿用一维Grid，将起始下标设为当前线程的全局编号，循环步长设为整个Grid的线程总数，称为网格跨步循环（Grid-stride Loop）：

```python
start = cbd.simt.block_idx()[0] * cbd.simt.thread_dim()[0] + cbd.simt.thread_idx()[0]
step = cbd.simt.grid_dim()[0] * cbd.simt.thread_dim()[0]
for i in range(start, count, step):
    dst[i] = src[i]
```

`src`和`dst`为各含`count`个元素的一维GM Tensor。例如，`count=1000`，配置2个Block、每块128个线程时，共有256个线程：

| 全局线程编号 | 处理的元素下标 |
| --- | --- |
| 0 | 0、256、512、768 |
| 1 | 1、257、513、769 |
| 231 | 231、487、743、999 |
| 232 | 232、488、744 |

![256个线程跨步处理1000个元素](./figures/simt-grid-stride.svg)

循环的终点参数`count`限制可访问的下标范围。此外，固定一个Block负责的数据块后，也可以用块内线程编号作为起点、块内线程数作为步长，分配该块内部的元素；UB分块计算采用这种方式。

## 定义与启动纯SIMT核函数

以下核函数复制250个`float32`元素。输入`src`和输出`dst`均为形状`(250,)`的连续GM Tensor。

```python
import cannbotdsl as cbd

@cbd.kernel
def copy_elements(src: cbd.Tensor, dst: cbd.Tensor):
    with cbd.vf(mode="simt"):
        i = cbd.simt.block_idx()[0] * cbd.simt.thread_dim()[0] + cbd.simt.thread_idx()[0]
        if i < 250:
            dst[i] = src[i]

@cbd.host
def run_copy(src: cbd.Tensor, dst: cbd.Tensor):
    copy_elements[cbd.dim3(2), cbd.dim3(128)](src, dst)
```

方括号中的`dim3(2)`指定2个线程块，`dim3(128)`指定每块128个线程；圆括号中的`src`、`dst`是传给核函数的数据。纯SIMT区域不填写`thread`，其线程配置来自Host启动。

> [!NOTE]说明
> `@host`入口负责组织启动，框架将SIMT区域编译为逐线程执行的设备代码。Tensor下标按线程计算出的地址读写，局部变量分别属于当前线程。

## 配置多维线程

`dim3`可以表示一至三维布局，省略的维度默认为1，各维均须为正的32位无符号整数。下面复制一个16行32列的连续GM矩阵，输入`src`和输出`dst`的形状均为`(16, 32)`：

```python
@cbd.kernel
def copy_matrix(src: cbd.Tensor, dst: cbd.Tensor):
    with cbd.vf(mode="simt"):
        row = cbd.simt.block_idx()[1] * cbd.simt.thread_dim()[1] + cbd.simt.thread_idx()[1]
        col = cbd.simt.block_idx()[0] * cbd.simt.thread_dim()[0] + cbd.simt.thread_idx()[0]
        if row < 16 and col < 32:
            dst[row, col] = src[row, col]

@cbd.host
def run_matrix(src: cbd.Tensor, dst: cbd.Tensor):
    copy_matrix[cbd.dim3(2, 2), cbd.dim3(16, 8)](src, dst)
```

线程坐标的x方向对应列、y方向对应行。每块包含16×8个线程，处理8行16列；Grid为2×2个Block，共覆盖16行32列。

| 配置 | x方向（列） | y方向（行） |
| --- | --- | --- |
| 每个Block的线程数 | 16 | 8 |
| Grid中的Block数 | 2 | 2 |
| 覆盖的数据范围 | 32列 | 16行 |

对于多维Block，x坐标变化最快，线程的线性编号为`x + block_x × (y + block_y × z)`。例如上面的Block为`(16, 8)`，线程`(0, 0)`的线性编号为0，`(0, 1)`为16，`(15, 1)`为31；这32个线程构成第一个Warp。线程坐标的维数不要求与Tensor维数相同。

当前纯SIMT启动要求每块线程总数为1～1024。可选的第三项`dyn_ub_buf`指定动态共享内存字节数，须为非负整数，省略时为0。

## 在 SIMT 区域中指定线程数

SIMD 与 SIMT 混合编程时，Host 指定启动的 Block 数量。下例通过 `thread=128` 指定每个 Block 中有 128 个线程执行 SIMT 区域的代码。

```python
with cbd.vf(mode="simt", thread=128):
    i = cbd.simt.thread_idx()[0]
    dst[i] = shared[i]
```

这里的`shared`是外层Kernel准备的128元素UB Tensor，`dst`是本Block对应的GM输出。SIMT区域处理当前Block的数据，不另行创建一套由Host指定的网格。完整的数据准备、计算与写回见[SIMD与SIMT混合编程](../advanced/simd-simt-mixing.md)。

| 方式 | Host启动 | SIMT区域 |
| --- | --- | --- |
| 纯 SIMT 编程 | `kernel[dim3(grid), dim3(block)](...)` | `vf(mode="simt")` |
| SIMD 与 SIMT 混合编程 | `kernel[block_count](...)` | `vf(mode="simt", thread=N)` |

> [!NOTE]说明
> 纯 SIMT 核函数的线程数由 Host 指定，调用 `vf` 时省略 `thread`。SIMD 与 SIMT 混合编程时，`thread=N` 仅作用于当前 SIMT 区域，区域外的标量代码仍由标量计算单元执行。

`vf`标记计算区域，循环使用常规控制流和`cbd.range`；循环展开由`cbd.range(..., unroll=N)`配置。

## 下标与数值类型

线程坐标描述线程的位置，Tensor下标描述元素的位置。计算大Tensor的元素偏移时，应选择能够表示整个范围的整数类型，并在乘法等运算前完成必要的类型转换。

例如，`src`是长度足以覆盖访问范围的一维GM Tensor，`block_base`是当前Block的数据起点：

```python
i = cbd.dtypes.int64(block_base) + cbd.dtypes.int64(cbd.simt.thread_idx()[0])
value = src[i]
```

上述转换用于扩展地址计算范围，不改变`src`的数据类型。每个线程内部的算术表达式仍按其数值类型执行；需要转换数值时使用`simt.cast`，按相同位宽解释比特时使用`simt.bitcast`。
