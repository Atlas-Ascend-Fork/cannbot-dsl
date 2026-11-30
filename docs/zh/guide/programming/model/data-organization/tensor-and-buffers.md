<span id="数据组织与存储管理"></span>

# Tensor与缓冲区

核函数通过Tensor描述和访问数据，使用Buffer和RingBuffer管理片上缓冲区。本节先介绍Tensor的形状、步长和存储位置，再使用Buffer分配计算所需的存储。

::: info 阅读提示

先使用Tensor描述数据、通过Buffer分配缓冲区，再学习[Tensor切片与数据搬运](./tile-and-copy.md)。随后将分块搬运推广到矩阵数据，再学习RingBuffer的循环复用。

:::

<span id="data-and-layout-s0"></span>
<span id="data-and-layout-s2"></span>
<span id="tensor与布局"></span>

## Tensor与存储位置

Tensor描述核函数访问的数据，包括形状、元素类型和存储位置。它既可以表示全局内存（Global Memory，GM）中的输入、输出，也可以表示片上缓冲区中的数据。

| 对象 | 作用 | 访问数据的方式 |
| --- | --- | --- |
| Tensor | 描述和访问数据 | 通过Tensor访问数据，并进行搬运或计算 |
| Buffer | 管理一块片上缓冲区 | 本节通过分配存储的方式创建，返回Tensor |
| RingBuffer | 管理可循环复用的片上缓冲区 | 通过`next_write()`、`next_read()`取得本次使用的Tensor |

<figure class="guide-diagram guide-diagram--asc" tabindex="0" aria-label="Buffer、RingBuffer返回Tensor，搬运和计算通过Tensor访问缓冲区">

![Buffer直接返回Tensor；RingBuffer通过读写接口返回本次选中缓冲区的Tensor。](../../../figures/tensor-buffer-relationship.svg)

<figcaption>Buffer、RingBuffer与Tensor的关系；图中“返回”和“访问”表示对象关系</figcaption>
</figure>

例如，一个形状为`(2, 3)`、元素类型为`float32`的Tensor，表示两行三列的浮点数据。以下属性用于描述这些数据：

| 属性 | 含义 |
| --- | --- |
| [shape](../../../../api/data-structures/tensor/properties/shape-and-rank.md) | 各维度的长度，例如`(2, 3)` |
| [dtype](../../../../api/data-structures/tensor/properties/dtype.md) | 每个元素的数据类型，例如`float32` |
| [memloc](../../../../api/data-structures/tensor/properties/memloc.md) | 数据所在的存储空间 |
| [rank](../../../../api/data-structures/tensor/properties/shape-and-rank.md) | Tensor的维数，例如形状为`(2, 3)`时为2 |

<span id="data-and-layout-s1"></span>

<span id="形状、跨度与坐标"></span>

### 形状、步长与坐标

- **形状（Shape）**

  形状给出各维度的长度。例如，`(2, 3)`表示两行三列。

- **步长（Stride）**

  步长表示沿某一维移动一个位置时，在存储中跨过的元素数量，单位为元素。连续排列的两行三列数据，其步长为`(3, 1)`：移动到下一行跨过3个元素，移动到下一列跨过1个元素。

  如果每行数据之间留有空隙，步长可以是`(8, 1)`。此时每行仍有3个元素，但两行的起始位置相隔8个元素。两种数据的形状同为`(2, 3)`，步长由各自的数据排列决定。

- **坐标（Coord）**

  坐标指定某个元素的位置，下标从0开始。对于形状为`(2, 3)`的二维Tensor，坐标`(1, 2)`表示第2行、第3列的元素。

  <figure class="guide-diagram guide-diagram--asc" tabindex="0" aria-label="二维Tensor的形状、步长与元素偏移对应关系">

  ![形状为两行三列、步长为8和1的Tensor，访问存储偏移0、1、2及8、9、10。](../../../figures/tensor-shape-stride.svg)

  <figcaption>Tensor形状与步长</figcaption>
  </figure>

  图中坐标`(1, 2)`对应的元素，距Tensor起始位置`1 × 8 + 2 × 1 = 10`个元素。

- **布局（Layout）**

  布局由形状和步长组成。使用[make_layout](../../../../api/data-structures/tensor/make_layout.md)创建布局时，省略`stride`会按行主序生成连续步长：

  ```python
  import cannbotdsl as cbd

  layout = cbd.make_layout((2, 3))
  pitched_layout = cbd.make_layout((2, 3), stride=(8, 1))
  ```

  第一个布局的步长为`(3, 1)`，第二个为`(8, 1)`。

### 存储位置

Tensor中的数据可以位于GM或片上存储。

- GM用于保存算子的输入、输出和工作空间。
- 片上存储位于芯片内部，用于暂存计算所需的数据块和中间结果。矢量计算常用UB（Unified Buffer，统一缓冲区）；矩阵计算还会使用L1、L0A、L0B和L0C等存储空间。

`MemLoc`用于指定存储位置。下表列出本章涉及的主要取值：

| 存储位置 | 用途 |
| --- | --- |
| `MemLoc.GM` | 保存输入、输出和工作空间 |
| `MemLoc.UB` | 暂存矢量计算使用的数据 |
| `MemLoc.L1` | 暂存矩阵输入数据，供后续计算复用 |
| `MemLoc.L0A`、`MemLoc.L0B` | 分别保存矩阵乘法的两个输入 |
| `MemLoc.L0C` | 保存矩阵乘加的结果 |
| `MemLoc.BIAS` | 保存矩阵偏置数据 |

完整取值及存储用途见[Tensor.memloc](../../../../api/data-structures/tensor/properties/memloc.md)。

::: info Tensor视图与数据搬运
Tensor切片与原Tensor共享存储，通过切片写入会修改原存储中的对应元素。`mem_copy`则将源Tensor的数据写入目的Tensor。下一节将通过分块搬运示例说明两者如何配合。
:::

<span id="buffer"></span>

## 分配片上缓冲区

使用[Buffer](../../../../api/data-structures/storage/buffer/overview.md)分配片上缓冲区，返回的Tensor用于访问这块存储：

```python
x_ub = cbd.Buffer(
    cbd.MemLoc.UB, cbd.dtypes.float32, cbd.make_layout((128,))
)
```

这里在UB中为128个`float32`元素分配存储，占用512字节。`x_ub`表示这128个元素，后续搬运和计算使用该Tensor。

缓冲区容量由分配时的元素类型和布局确定。后续通过切片使用其中一部分数据时，底层分配的存储保持不变。

::: info 地址对齐

片上存储有相应的地址对齐要求。以UB为例，起始地址需要32字节对齐；使用Buffer分配时，CANNBot-DSL框架会按要求安排地址。切片和自定义布局还需满足所用搬运、计算接口的访问要求。

:::
