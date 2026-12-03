# simt.ne

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

判断标量$\mathrm{lhs}\ne \mathrm{rhs}$是否成立，结果为一个布尔值。

对有序输入，比较结果满足：

$$
r=(\mathrm{lhs} \ne \mathrm{rhs})
$$

## 函数原型

```python
simt.ne(lhs: ScalarValue | int | float, rhs: ScalarValue | int | float) -> bool
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| lhs | 输入 | 左操作数，`float16`、`bfloat16`、`float32`浮点标量，或`int8`、`uint8`、`int16`、`uint16`、`int32`、`uint32`、`int64`、`uint64`整数标量。 |
| rhs | 输入 | 右操作数，数据类型必须与`lhs`相同，包括整数的位宽和有无符号属性。 |

## 返回值说明

返回布尔值，不相等时为`True`，否则为`False`。正零与负零相等。

| 输入情况 | `float32`返回值 | `float16`、`bfloat16`返回值 |
| --- | --- | --- |
| 任一输入为`NaN`（包括两个输入均为`NaN`） | `True` | `False` |

## 约束说明

无

## 调用示例

使用一组固定输入调用`simt.ne`，将布尔结果转换为整数后校验并打印：1表示真，0表示假。

```python
import torch
import torch_npu
import cannbotdsl as cbd


@cbd.kernel
def compute(src, dst):
    with cbd.vf(mode='simt'):
        dst[0] = cbd.simt.cast(cbd.simt.ne(src[0], src[1]), dtype=cbd.dtypes.int32)
        dst[1] = cbd.simt.cast(cbd.simt.ne(src[2], src[3]), dtype=cbd.dtypes.int32)
        dst[2] = cbd.simt.cast(cbd.simt.ne(src[4], src[5]), dtype=cbd.dtypes.int32)
        dst[3] = cbd.simt.cast(cbd.simt.ne(src[6], src[7]), dtype=cbd.dtypes.int32)


@cbd.host
def run(src, dst):
    compute[cbd.dim3(1), cbd.dim3(1)](src, dst)
def main():
    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        src = torch.tensor([1, 2, 2, 1, 1, 1, float('nan'), 1], dtype=dtype, device='npu')
        dst = torch.empty((4,), dtype=torch.int32, device='npu')
        run(src, dst)
        torch.npu.synchronize()
        expected = torch.tensor([True, True, False, dtype == torch.float32], dtype=torch.int32)
        torch.testing.assert_close(dst.cpu(), expected, rtol=0, atol=0)
    print(dst.cpu().tolist())


if __name__ == "__main__":
    main()
```

预期结果：

```text
[1, 1, 0, 0]
```
