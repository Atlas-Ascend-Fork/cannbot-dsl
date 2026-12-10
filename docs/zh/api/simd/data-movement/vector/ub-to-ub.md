# UB→UB

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

<span id="搬运说明"></span>

在UB内将源Tensor的有效数据复制到目标Tensor。紧凑布局可连续复制，有固定行间距时可按各自视图的起点和步长跨行复制。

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
| `dst` | 输出 | UB目标Tensor，须能容纳视图选定的数据块，且与源具有相同的元素类型和存储格式。 |
| `src` | 输入 | UB源Tensor。切片可给出源起点和复制范围。该通路也支持`int64`、`uint64`原值复制。 |
| `options` | 输入 | 可选，默认值为`None`。通常省略。源、目标布局决定寻址方式；该通路没有GM缓存策略、NDDMA、原子写回或格式转换选项。配置对象由[copy_options](../basic/copy-options.md#参数说明)创建。 |

### 支持的数据类型

源和目的Tensor的元素类型须相同。

| 支持的元素类型 |
| --- |
| `int8`、`uint8`、`int16`、`uint16`、`int32`、`uint32`、`int64`、`uint64` |
| `float16`、`bfloat16`、`float32`、`float64` |
| `hifloat8`、`float8_e4m3fn`、`float8_e5m2`、`float8_e8m0` |
| `int4x2`、`fp4x2_e2m1`、`fp4x2_e1m2` |

## 返回值说明

返回`None`。搬运结果写入`dst`。

## 约束说明

- 源、目标的物理排布须相容。二维视图须有共同的连续轴，不能用不满足此条件的视图完成转置。
- 按32字节块搬运时，两端起点、块长和块间间隔须满足32字节粒度。此要求针对物理块长，逻辑行可以只占块的一部分。

## 调用示例

以下示例在两个独立的FP32 UB缓冲区之间复制4行、每行8个元素，并在Host侧校验整个目标，包括视图以外的元素。

```python
import cannbotdsl as cbd
import torch
import torch_npu


@cbd.kernel
def copy_window(src, initial, out):
    first = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.float32, cbd.make_layout((6, 32)))
    second = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.float32, cbd.make_layout((6, 40)))
    cbd.mem_copy(first, src)
    cbd.mem_copy(second, initial)
    cbd.mem_copy(second[1:5, 16:24], first[1:5, 8:16])
    cbd.mem_copy(out, second)

@cbd.host
def launch(src, initial, out):
    copy_window[1](src, initial, out)


def main():
    values = torch.arange(192, dtype=torch.float32).reshape(6, 32)
    initial = torch.full((6, 40), -1, dtype=torch.float32)
    out = torch.empty_like(initial, device="npu:0")
    launch(values.to("npu:0"), initial.to("npu:0"), out)
    torch.npu.synchronize()
    expected = initial.clone()
    expected[1:5, 16:24] = values[1:5, 8:16]
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)
    print("UB->UB example passed")


if __name__ == "__main__":
    main()
```

预期结果：

```text
UB->UB example passed
```

每行复制32字节，源行步长为128字节，目标行步长为160字节。目标中第1～4行的第16～23列被更新，其余位置保持初值。
