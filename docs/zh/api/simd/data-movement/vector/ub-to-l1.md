# UB→L1 Buffer

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

将UB中的数据按已有物理排布搬入L1 Buffer，供矩阵侧使用。可搬入单个Tensor，也可将同一UB分配中的多个ND视图沿第0维拼接到ND L1 Buffer目标。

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
| `dst` | 输出 | L1 Buffer目标Tensor，元素类型与源一致。ND目标须显式声明`data_format="nd"`。单源搬运可通过[`dst.partition(dim=..., part_id=...)`](../../data-structures/tensor-types/tensor/partition.md)指定目标分区，布局要求见[约束说明](#约束说明)。 |
| `src` | 输入 | 单源搬运时，传入一个UB Tensor，源和目标须采用相同的布局（ND、NZ或ZN）。多源搬运时，各源Tensor须为同一块UB存储中的ND视图。 |
| `options` | 输入 | 可选，默认值为`None`。通常省略。片上搬运的`l2_cache_ctl`须为常量0。多源拼接使用默认搬运配置。配置对象由[copy_options](../basic/copy-options.md#参数说明)创建。 |

### 单源搬运

- **ND→ND**。连续数据可整段搬运，存在规则间隔时按块复制。行步长从本行起点算到下一行起点，块间空隙从本块末尾算到下一块起点。例如，每行连续8个FP32元素、行步长为16个元素时，块长和块间空隙均为32字节。创建L1 Buffer目标时，须显式指定`data_format="nd"`。
- **NZ→NZ**。源数据须已按NZ存放，目标布局须与源匹配。搬运保持原有分形顺序，仅修改`data_format`无法将ND数据重排为NZ。
- **ZN→ZN**。不分区时，仅支持整块Buffer搬运，源和目标的物理形状和步长须在编译时确定且一致，数据须连续存放。分区搬运仅支持`float8_e8m0`类型的缩放因子。

### 多源搬运

`src`传入多个ND UB视图时，按传入顺序沿第0维拼接，写入一个ND L1 Buffer目标。

- 各源视图须来自同一块UB存储，且起始地址按传入顺序等间距排列。
- 各源的数据类型和维数须相同。
- 除第0维外，各源对应维度的长度须一致。

### 支持的数据类型

源和目的Tensor的元素类型须相同。多源拼接时，各源分段也须使用相同类型。

| 支持的元素类型 |
| --- |
| `int8`、`uint8`、`int16`、`uint16`、`int32`、`uint32` |
| `float16`、`bfloat16`、`float32`、`float64` |
| `hifloat8`、`float8_e4m3fn`、`float8_e5m2`、`float8_e8m0` |

## 返回值说明

返回`None`。搬运结果写入`dst`。

## 约束说明

- ND目标不支持分区搬运。NZ、ZN分区搬运时，源和目标Tensor的布局须一致。
- ZN分区搬运仅支持`float8_e8m0`类型的缩放因子，源和目标的K维长度须一致，且仅支持沿第0维分区，`alignment`须为16的整数倍。
- 分块搬运时，起点按32字节对齐，块长和块间空隙以32字节为单位。
- 多源搬运时，单条指令的块数为1～4095，块长为1～65535个32字节块，源、目标块间空隙各为0～65535个32字节块。运行时确定的间隔也须在此范围内。

## 调用示例

<a id="ub→l1-搬运示例"></a>

<a id="ub-l1-copy-example"></a>

### 单源搬运

将`(16, 16)`的`float16`数据经UB搬入L1 Buffer，再写回校验。L1 Buffer目标显式设置`data_format="nd"`，执行ND→ND搬运。

```python
import cannbotdsl as cbd
import torch
import torch_npu


@cbd.kernel
def copy_kernel(src, out):
    shape = (16, 16)
    ub_src = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.float16, cbd.make_layout(shape))
    l1 = cbd.Buffer(cbd.MemLoc.L1, cbd.dtypes.float16,
                   cbd.make_layout(shape), data_format="nd")
    ub_out = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.float16, cbd.make_layout(shape))
    cbd.mem_copy(ub_src, src)
    cbd.mem_copy(l1, ub_src)
    cbd.mem_copy(ub_out, l1)
    if cbd.get_subblock_id() == 0:
        cbd.mem_copy(out, ub_out)


@cbd.host
def launch(src, out):
    copy_kernel[1](src, out)


def main():
    expected = torch.arange(256, dtype=torch.float16).reshape(16, 16)
    src = expected.to("npu:0")
    out = torch.empty_like(src)
    launch(src, out)
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)
    print("UB->L1 example passed")


if __name__ == "__main__":
    main()
```

预期结果：

```text
UB->L1 example passed
```

输出与输入逐元素一致。

<a id="ub-l1-multi-source-example"></a>

### 多源搬运

从同一ND UB中选取第0～7行和第16～23行，依次写入`(16, 32)`的ND L1 Buffer，再写回校验拼接结果。

```python
import cannbotdsl as cbd
import torch
import torch_npu


@cbd.kernel
def copy_kernel(src, out):
    shape = (32, 32)
    ub_src = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.float16, cbd.make_layout(shape))
    l1 = cbd.Buffer(cbd.MemLoc.L1, cbd.dtypes.float16,
                   cbd.make_layout((16, 32)), data_format="nd")
    ub_out = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.float16, cbd.make_layout((16, 32)))
    cbd.mem_copy(ub_src, src)
    # Two ND views share one UB allocation and have equal start intervals.
    first = ub_src[0:8, 0:32]
    second = ub_src[16:24, 0:32]
    cbd.mem_copy(l1, (first, second))
    cbd.mem_copy(ub_out, l1)
    if cbd.get_subblock_id() == 0:
        cbd.mem_copy(out, ub_out)


@cbd.host
def launch(src, out):
    copy_kernel[1](src, out)


def main():
    expected = torch.arange(1024, dtype=torch.float16).reshape(32, 32)
    src = expected.to("npu:0")
    out = torch.empty((16, 32), dtype=torch.float16, device="npu:0")
    launch(src, out)
    torch.npu.synchronize()
    reference = torch.cat((expected[0:8], expected[16:24]), dim=0)
    torch.testing.assert_close(out.cpu(), reference, rtol=0, atol=0)
    print("multi-source UB->L1 example passed")


if __name__ == "__main__":
    main()
```

预期结果：

```text
multi-source UB->L1 example passed
```

输出前8行等于输入第0～7行，后8行等于输入第16～23行。
