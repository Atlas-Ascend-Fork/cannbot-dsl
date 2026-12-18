# cube_fill_l1

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

在AIC上用指定值填充L1缓冲区。每次以DataBlock为单位写入，一个DataBlock为32字节。

## 函数原型

```python
cbd.ops.memcpy.cube_fill_l1(
    l1_buf: Tensor,
    value: int | float | ScalarValue,
    *,
    value_dtype: DType | None = None,
    offset_elems: int | ScalarValue = 0,
    repeat: int | ScalarValue = 1,
    blk_num: int | ScalarValue = 1,
    dst_gap: int | ScalarValue = 0,
) -> None
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `l1_buf` | 输出 | 待填充的L1 Tensor。 |
| `value` | 输入 | 填充值。 |
| `value_dtype` | 输入 | 填充值类型，可选`cbd.dtypes.uint32`、`cbd.dtypes.float16`或`cbd.dtypes.bfloat16`。默认按标量类型推导，Python整数按`uint32`位模式处理，Python浮点数按`float16`处理。 |
| `offset_elems` | 输入 | 从目标起点跳过的元素数，非负，默认为0。 |
| `repeat` | 输入 | 填充次数，取值为1～32767，默认为1。 |
| `blk_num` | 输入 | 每次连续填充的DataBlock数，取值为1～32767，默认为1。 |
| `dst_gap` | 输入 | 相邻两次填充之间跳过的DataBlock数，取值为0～32767，默认为0。 |

## 返回值说明

无返回值。

## 约束说明

- `cube_fill_l1`的目标类型支持`int16`、`uint16`、`float16`、`bfloat16`、`int32`、`uint32`和`float32`。使用`bfloat16`填充值时，目标也须为`bfloat16`。
- 填充范围和间隔不得超出目标缓冲区。`offset_elems`以元素为单位，`blk_num`和`dst_gap`以DataBlock为单位。
- 填充浮点数时注意区分数值与位模式。例如，向`float16`目标写入数值1时，可使用`1.0`。传入整数`1`时，低16位为`0x0001`，与`float16`的数值1对应的`0x3C00`不同。

## 调用示例

将L1中的32个`float16`元素填为1.5。每个DataBlock容纳16个元素，因此设置`blk_num=2`。

```python
import torch
import torch_npu
import cannbotdsl as cbd


@cbd.kernel
def fill_kernel(out: cbd.Tensor):
    layout = cbd.make_layout((1, 32))
    data = cbd.Buffer(cbd.MemLoc.L1, cbd.dtypes.float16, layout, data_format="nd")
    buf = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.float16, layout)
    cbd.ops.memcpy.cube_fill_l1(data, 1.5, blk_num=2)
    # 将填充结果搬到 AIV0 的 UB，再写回 GM。
    cbd.mem_copy(buf, data, options=cbd.copy_options(dst_subblock=0))
    if cbd.get_subblock_id() == 0:
        cbd.mem_copy(out, buf)


@cbd.host
def run(out):
    fill_kernel[1](out)


out = torch.empty((1, 32), dtype=torch.float16, device="npu")
run(out)
assert out.cpu().tolist() == [[1.5] * 32]
```
