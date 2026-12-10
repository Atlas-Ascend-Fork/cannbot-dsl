# GM→UB

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

<span id="搬运说明"></span>

将GM源Tensor中的数据搬入UB，供矢量计算使用。DMA支持连续或规则分块搬运和对齐填充；显式选择NDDMA时，可按各维步长搬运，并在搬运时完成多维填充、转置或广播。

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
| `dst` | 输出 | UB目标Tensor，元素类型与源相同。单目标传入一个Tensor；[多目标搬运](#gm-ub-multi-destination)传入非空tuple或list，每个UB视图接收同一份数据。目标行步长的单位为元素。 |
| `src` | 输入 | GM源Tensor。DMA也支持`int64`和`uint64`。[多源搬运](#gm-ub-multi-source)传入来自同一底层GM分配的非空视图序列，沿第0维拼接到一个UB目标。 |
| `options` | 输入 | 可选，默认值为`None`。搬运方式由`engine`指定，见[DMA](#dma)和[NDDMA](#nddma)。读取GM的`l2_cache_ctl`可取0、1、2、4、5、6，默认值为0。DMA的`pad_val`与源视图的逻辑填充用法见[Compact模式的填充](#compact-模式的填充)和[Normal模式的填充](#normal-模式的填充)。配置对象由[copy_options](../basic/copy-options.md#参数说明)创建。 |

GM→UB默认使用DMA。DMA支持Compact和Normal两种UB存放方式，也支持多源或多目标搬运。需要按多维视图进行搬运时，可在`options`中将`engine`设为`"nddma"`，显式选择NDDMA。

### DMA

分区搬入仅支持DMA单源单目标。使用[partition](../../data-structures/tensor-types/tensor/partition.md)选取GM源分区，UB目标须能容纳该分区。

<a id="compact-模式的填充"></a>

#### Compact模式的填充

各数据块在UB中紧凑排列，左右逻辑填充量必须为0。整次搬运只在最后一个数据块之后补齐至32字节边界。末尾补齐不改变目标Tensor的逻辑形状。

默认用首元素补齐。需要用常量补齐时，通过`copy_options`的`pad_val`设置填充值。

![Compact模式32字节补齐示意图](../../../figures/gm2ub_compact_padding.svg)

<a id="normal-模式的填充"></a>

#### Normal模式的填充

各数据块按目标行步长分别存放，每块补齐至32字节边界。目标行步长换算为字节后须为32的整数倍，并覆盖左右填充和对齐后的整块写入范围。

- **无需左右逻辑填充时**，每块默认用该块的首元素补齐，也可通过`pad_val`指定常量。
- **需要左右逻辑填充时**，通过源`Tensor.pad`指定填充宽度和值，目标逻辑形状须包含新增元素。框架自动设置底层填充值，左右逻辑填充和右侧对齐补齐使用同一常量。同时指定`pad_val`时，两处填充值及其编码须一致。

DMA只支持在一个连续块轴上做常量填充，每侧填充量最多32字节。

![Normal模式32字节补齐示意图](../../../figures/gm2ub_normal_padding.svg)

<a id="gm-ub-multi-source"></a>

#### 多源搬运

`src`传入多个ND GM视图的tuple或list时，按传入顺序沿第0维拼接，写入一个ND UB目标。

- 各源的数据类型和维数须相同，除第0维外其余维度的长度须一致。目标的数据类型须与源一致，逻辑范围须覆盖拼接结果。
- 各源须来自同一底层GM存储，按传入顺序等间隔访问。实际搬运区间取决于各源视图的布局和存储位置。不支持使用独立分配的多个GM Buffer。
- 源、目标布局须满足Compact或Normal模式的条件，UB须预留实际对齐写入所需的空间。
- 使用DMA，可指定`l2_cache_ctl`，不能组合NDDMA、填充、分区或原子累加。

<a id="gm-ub-multi-destination"></a>

#### 多目标搬运

`dst`传入多个ND UB视图时，每个目标都接收同一份ND GM源数据。

- 各目标的存储位置、数据类型、逻辑布局和物理布局须一致。源与目标的数据类型须相同，搬运时不做随路类型转换。
- 各目标须来自同一底层存储，按传入顺序等间隔访问。不支持使用独立分配的多个Tensor。
- 仅支持默认搬运配置和`l2_cache_ctl`。不支持NDDMA，也不能组合填充、分区、原子累加或缩放。

### NDDMA

使用`copy_options(engine="nddma")`启用NDDMA。NDDMA支持1～5维搬运，各维的元素个数及源、目标步长由相应Tensor的形状和布局确定。

源、目标的维数和元素类型须相同。支持8位、16位和32位整数，以及`hifloat8`、`float16`、`bfloat16`和`float32`。不支持64位整数。搬运保留存储格式，不执行ND→NZ或DN→NZ转换。

- **转置**可通过[`Tensor.permute`](../../data-structures/tensor-types/tensor/permute.md)调整源视图的轴顺序。
- **切片**可通过`Tensor[...]`或[`tile_slice`](../../data-structures/tensor-types/tensor-compute/tile-slice.md)选取源数据区域。
- **填充**通过[Tensor.pad](../../data-structures/tensor-types/tensor/pad.md)指定宽度、方式和值。多轴填充和边界值填充须显式选择NDDMA。`mode="constant"`使用给定的`value`，`mode="replicate"`使用边界值。
- **广播**通过将源Tensor的某一维步长设为0实现，搬运沿该维重复读取同一位置。

这些操作用于描述源视图，数据在调用`mem_copy`时搬运。

### 支持的数据类型

源和目的Tensor的元素类型须相同。

| 元素类型 | 普通DMA | NDDMA |
| --- | :---: | :---: |
| `int8`、`uint8`、`int16`、`uint16`、`int32`、`uint32` | 支持 | 支持 |
| `float16`、`bfloat16`、`float32`、`hifloat8` | 支持 | 支持 |
| `int64`、`uint64`、`float64` | 支持 | 不支持 |
| `float8_e4m3fn`、`float8_e5m2`、`float8_e8m0` | 支持 | 不支持 |
| `int4x2`、`fp4x2_e2m1`、`fp4x2_e1m2` | 支持 | 不支持 |

## 返回值说明

返回`None`。搬运结果写入`dst`。

## 约束说明

显式逻辑填充计入UB目标形状，DMA对齐产生的尾部补齐只占用存储空间。目标须容纳实际写入的全部字节。

## 调用示例

### Compact与Normal搬运 {#gm→ub-搬运示例}

使用 `(3, 5)` 的`float16`输入，演示Compact、Normal模式及常量填充，并校验有效输出。Compact行步长为5，Normal行步长为16；左右填充使用`Tensor.pad`。

```python
import cannbotdsl as cbd
import torch
import torch_npu

def run(case):
    padded = case == "normal_pad"
    compact = case.startswith("compact")
    shape = (3, 8) if padded else (3, 5)
    @cbd.kernel
    def kernel(src, dst):
        if cbd.const_expr(compact):
            ub = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.float16, cbd.make_layout(shape))
        else:
            ub = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.float16,
                cbd.make_layout(shape, stride=(16, 1)),
                physical_layout=cbd.make_layout((3, 16), stride=(16, 1)))
        if cbd.const_expr(padded):
            cbd.mem_copy(ub, src.pad((2, 1), value=-7))
        elif cbd.const_expr(case.endswith("const")):
            cbd.mem_copy(ub, src, options=cbd.copy_options(pad_val=-7))
        else:
            cbd.mem_copy(ub, src)
        cbd.mem_copy(dst, ub)
    @cbd.host
    def launch(src, dst):
        kernel[1](src, dst)
    x = torch.arange(15, dtype=torch.float16).reshape(3, 5)
    out = torch.empty(shape, dtype=torch.float16, device="npu:0")
    launch(x.to("npu:0"), out)
    torch.npu.synchronize()
    expected = torch.nn.functional.pad(x, (2, 1), value=-7) if padded else x
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)
    print(case, "passed")

def main():
    for case in ("compact_first", "compact_const", "normal_first", "normal_const", "normal_pad"):
        run(case)


if __name__ == "__main__":
    main()
```

预期结果：

```text
compact_first passed
compact_const passed
normal_first passed
normal_const passed
normal_pad passed
```

<a id="gm-multi-ub-example"></a>

### 多源搬运 {#多源搬运-1}

从同一GM Tensor中选取第0～7行和第16～23行，按顺序拼接搬入目标，并写回校验。

```python
import cannbotdsl as cbd
import torch
import torch_npu

@cbd.kernel
def copy_kernel(src, out):
    ub = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.float16, cbd.make_layout((16, 32)))
    first = src[0:8, 0:32]
    second = src[16:24, 0:32]
    cbd.mem_copy(ub, (first, second))
    if cbd.get_subblock_id() == 0:
        cbd.mem_copy(out, ub)

@cbd.host
def launch(src, out):
    copy_kernel[1](src, out)

def main():
    x = torch.arange(32 * 32, dtype=torch.float16).reshape(32, 32)
    src = x.to("npu:0")
    out = torch.empty((16, 32), dtype=torch.float16, device="npu:0")
    launch(src, out)
    torch.npu.synchronize()
    reference = torch.cat((x[0:8], x[16:24]), dim=0)
    torch.testing.assert_close(out.cpu(), reference, rtol=0, atol=0)
    print("multi-source GM->ub passed")

if __name__ == "__main__":
    main()
```

预期结果：

```text
multi-source GM->ub passed
```

<a id="gm-multi-dst-ub-example"></a>

### 多目标搬运 {#多目标搬运-1}

将同一个 `(16, 32)` GM矩阵复制到同一底层存储的两个目标视图，分别写回并校验。

```python
import cannbotdsl as cbd
import torch
import torch_npu

@cbd.kernel
def copy_kernel(src, out0, out1):
    storage = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.float16,
                        cbd.make_layout((32, 32)), data_format="nd")
    dst0 = storage[0:16, 0:32]
    dst1 = storage[16:32, 0:32]
    cbd.mem_copy((dst0, dst1), src)
    cbd.mem_copy(out0, dst0)
    cbd.mem_copy(out1, dst1)

@cbd.host
def launch(src, out0, out1):
    copy_kernel[1](src, out0, out1)

def main():
    x = torch.arange(512, dtype=torch.float16).reshape(16, 32)
    src = x.to("npu:0")
    out0 = torch.empty_like(src)
    out1 = torch.empty_like(src)
    launch(src, out0, out1)
    torch.npu.synchronize()
    reference = x
    torch.testing.assert_close(out0.cpu(), reference, rtol=0, atol=0)
    torch.testing.assert_close(out1.cpu(), reference, rtol=0, atol=0)
    print("multi-destination GM->ub passed")

if __name__ == "__main__":
    main()
```

预期结果：

```text
multi-destination GM->ub passed
```

两个目标均校验通过。

<a id="nddma-二维典型场景"></a>

### NDDMA二维典型场景

以2维的例子，介绍几个典型使用场景示例。

**常量填充（`constant`）**

输入为 `(4, 3)`，左补2列、右补1列、上补2行、下补3行，得到 `(9, 6)`。`src.pad((2, 1, 2, 3), value=88)` 中的填充宽度从最后一维开始，按左右、上下排列；绿色区域填入88。

![NDDMA二维常量填充示意图](../../../figures/nddma_2d_constant.svg)

**边界值填充（`replicate`）**

形状和填充宽度与上一场景相同，使用`src.pad((2, 1, 2, 3), mode="replicate")`。绿色区域复制最近的边界元素，例如左上角为0，右下角为11。

![NDDMA二维边界值填充示意图](../../../figures/nddma_2d_replicate.svg)

**转置（`transpose`）**

`src.permute(1, 0)` 将 `(4, 3)` 输入转置后写入连续的 `(3, 4)` UB。输出第一行为 `[0, 3, 6, 9]`。

![NDDMA二维转置示意图](../../../figures/nddma_2d_transpose.svg)

**切片（`slice`）**

`src[0:3, 0:3]` 从 `(5, 4)` 输入中选取左上角 `(3, 3)` 区域，连续写入UB。源行步长保留为4，目标行步长为3；输出为 `[[0, 1, 2], [4, 5, 6], [8, 9, 10]]`。

![NDDMA二维切片示意图](../../../figures/nddma_2d_slice.svg)

**广播（`broadcast`）**

GM中存放一行`[0, 1, 2]`。Host侧通过PyTorch的`src.expand(4, 3)`创建行步长为0的GM视图，Kernel将该视图直接作为NDDMA的源。NDDMA重复读取同一行4次，写入连续的`(4, 3)` UB，与图中的`loop1_src_stride=0`对应。

![NDDMA二维广播示意图](../../../figures/nddma_2d_broadcast.svg)

以下脚本通过直接调用 `@cbd.host`依次运行五个场景，将UB结果写回GM，并逐元素校验：

```python
import cannbotdsl as cbd
import torch
import torch_npu


SHAPES = {
    "constant": ((4, 3), (9, 6)),
    "replicate": ((4, 3), (9, 6)),
    "transpose": ((4, 3), (3, 4)),
    "slice": ((5, 4), (3, 3)),
    "broadcast": ((1, 3), (4, 3)),
}


def run_case(case):
    input_shape, output_shape = SHAPES[case]

    @cbd.kernel
    def copy_kernel(src, dst):
        ub = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.uint8,
                       layout=cbd.make_layout(output_shape))
        if cbd.const_expr(case == "constant"):
            source = src.pad((2, 1, 2, 3), value=88)
        elif cbd.const_expr(case == "replicate"):
            source = src.pad((2, 1, 2, 3), mode="replicate")
        elif cbd.const_expr(case == "transpose"):
            source = src.permute(1, 0)
        elif cbd.const_expr(case == "slice"):
            source = src[0:3, 0:3]
        else:
            source = src
        cbd.mem_copy(ub, source, options=cbd.copy_options(engine="nddma"))
        cbd.mem_copy(dst, ub)

    @cbd.host
    def copy(src, dst):
        copy_kernel[1](src, dst)

    rows, columns = input_shape
    x = torch.arange(rows * columns, dtype=torch.int32).to(torch.uint8).reshape(input_shape)
    if case == "constant":
        expected = torch.full(output_shape, 88, dtype=torch.uint8)
        expected[2:6, 2:5] = x
    elif case == "replicate":
        row = torch.arange(-2, 7).clamp(0, 3)
        column = torch.arange(-2, 4).clamp(0, 2)
        expected = x[row[:, None], column[None, :]]
    elif case == "transpose":
        expected = x.t()
    elif case == "slice":
        expected = x[:3, :3]
    else:
        expected = x.expand(4, 3)
    out = torch.empty(output_shape, dtype=torch.uint8, device="npu:0")
    src = x.to("npu:0")
    if case == "broadcast":
        src = src.expand(4, 3)  # torch.Tensor view: row stride is zero.
    copy(src, out)
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)
    print(f"{case} passed")


def main():
    for case in SHAPES:
        run_case(case)


if __name__ == "__main__":
    main()
```

预期结果：

```text
constant passed
replicate passed
transpose passed
slice passed
broadcast passed
```

各模式均在打印前逐元素校验二维结果。
