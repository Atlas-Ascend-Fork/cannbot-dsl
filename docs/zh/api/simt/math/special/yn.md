# simt.yn

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

计算`n`阶第二类贝塞尔函数。

$$
r=Y_n(x)
$$

## 函数原型

```python
simt.yn(n: int | ScalarValue, x: ScalarValue | int | float) -> float32
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| n | 输入 | 贝塞尔阶数，`int32`标量。 |
| x | 输入 | float32自变量。 |

## 返回值说明

返回`float32`类型的浮点数。

## 约束说明

- `n`的范围为$0\le n\le128$。
- `x`应大于0。
- 每个逻辑块的线程数不超过256。

## 调用示例

传入整数阶数，计算一阶贝塞尔函数值。

```python
import torch
import torch_npu
import cannbotdsl as cbd


@cbd.kernel
def compute(src, dst, orders):
    with cbd.vf(mode='simt'):
        dst[0] = cbd.simt.yn(orders[0], src[0])


@cbd.host
def run(src, dst, orders):
    compute[cbd.dim3(1), cbd.dim3(1)](src, dst, orders)


def main():
    src = torch.tensor([1.0], dtype=torch.float32, device='npu')
    dst = torch.empty((1,), dtype=torch.float32, device='npu')
    orders = torch.tensor([1], dtype=torch.int32, device='npu')
    run(src, dst, orders)
    torch.npu.synchronize()
    torch.testing.assert_close(dst.cpu(), torch.special.bessel_y1(src.cpu()), rtol=1e-4, atol=1e-5)
    print([round(v, 6) for v in dst.cpu().tolist()])


if __name__ == "__main__":
    main()
```

预期结果：

```text
[-0.781213]
```
