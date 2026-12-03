# simt.rnorm

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

从`ptr`起始读取 `max(1, n)` 个连续元素，计算这些元素的欧氏范数的倒数。

$$
r=\frac{1}{\sqrt{\sum_{i=0}^{\max(1,n)-1}\mathrm{ptr}[i]^2}}
$$

## 函数原型

```python
simt.rnorm(n, ptr=None) -> float32
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| n | 输入 | 元素个数，`int32` 标量。 |
| ptr | 输入 | 通过`tensor.ptr(...)`获取的`float32`指针；需显式提供。 |

## 返回值说明

返回`float32`类型的浮点数。

| 输入情况 | 返回值 |
| --- | --- |
| 所有输入分量均为零 | `+inf` |
| 任一输入分量为无穷值，即使其他分量为`NaN` | `+0` |
| 没有无穷值，但含`NaN` | `NaN` |
| `n` 为零或负数 | `ptr`所指向的首个元素的绝对值的倒数。若首个元素为零，则返回`+inf` |

## 约束说明

- `ptr`指向连续且至少包含 `max(1, n)` 个`float32`元素的可读存储，所读元素必须已完成写入。
- 当数组元素全部为非正规数时，结果可能为`NaN`。

## 调用示例

使用一组固定输入调用`simt.rnorm`，校验并打印结果。

```python
import torch
import torch_npu
from cannbotdsl import simt, dtypes, dim3
from cannbotdsl.lang.host import host
from cannbotdsl.lang.kernel import kernel
from cannbotdsl.lang.vf import vf
from cannbotdsl.tensor import Tensor


@kernel
def compute(src: Tensor, dst: Tensor):
    with vf(mode='simt'):
        dst[0] = simt.rnorm(2, src.ptr((0,)))


@host
def run(src: Tensor, dst: Tensor):
    compute[dim3(1), dim3(1)](src, dst)


def main():
    src = torch.tensor([3.0, 4.0], dtype=torch.float32, device='npu')
    dst = torch.empty((1,), dtype=torch.float32, device='npu')
    run(src, dst)
    torch.npu.synchronize()
    expected = torch.tensor([0.2], dtype=torch.float32)
    torch.testing.assert_close(dst.cpu(), expected, rtol=0.0002, atol=2e-05)
    print(dst.cpu().tolist())


if __name__ == "__main__":
    main()
```

预期结果：

```text
[0.20000000298023224]
```
