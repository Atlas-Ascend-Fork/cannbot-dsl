# simt.isinf

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

判断标量x是否为正无穷或负无穷。

## 函数原型

```python
simt.isinf(x: ScalarValue | int | float) -> bool
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| x | 输入 | float16、bfloat16或float32浮点标量。 |

## 返回值说明

返回布尔值，输入为正无穷或负无穷时为`True`，否则为`False`。

## 约束说明

无

## 调用示例

使用一组固定输入调用`simt.isinf`，将布尔结果转换为整数后校验并打印：1表示真，0表示假。

```python
import torch
import torch_npu
import cannbotdsl as cbd


@cbd.kernel
def compute(src, dst):
    with cbd.vf(mode='simt'):
        dst[0] = cbd.simt.cast(cbd.simt.isinf(src[0]), dtype=cbd.dtypes.int32)
        dst[1] = cbd.simt.cast(cbd.simt.isinf(src[1]), dtype=cbd.dtypes.int32)
        dst[2] = cbd.simt.cast(cbd.simt.isinf(src[2]), dtype=cbd.dtypes.int32)
        dst[3] = cbd.simt.cast(cbd.simt.isinf(src[3]), dtype=cbd.dtypes.int32)
        dst[4] = cbd.simt.cast(cbd.simt.isinf(src[4]), dtype=cbd.dtypes.int32)


@cbd.host
def run(src, dst):
    compute[cbd.dim3(1), cbd.dim3(1)](src, dst)
def main():
    src = torch.tensor([0.0, -2.0, float('inf'), -float('inf'), float('nan')], dtype=torch.float32, device='npu')
    dst = torch.empty((5,), dtype=torch.int32, device='npu')
    run(src, dst)
    torch.npu.synchronize()
    expected = torch.tensor([False, False, True, True, False], dtype=torch.int32)
    torch.testing.assert_close(dst.cpu(), expected, rtol=0, atol=0)
    print(dst.cpu().tolist())


if __name__ == "__main__":
    main()
```

预期结果：

```text
[0, 0, 1, 1, 0]
```
