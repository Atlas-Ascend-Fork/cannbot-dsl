# storage_bits

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

包装单元素存储编码，不执行数值转换。需要显式指定FP8或HIF8截断阈值的位模式时，可将返回值传给[convert](./convert.md)的`relu_limit`参数。[Load3DPadding.bits](../../../data-movement/convolution/load3d-padding.md#按位模式构造)仅用于指定`load3d`的边界补值，两者不能互换。

## 函数原型

```python
storage_bits(value: int) -> StorageBits
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| value | 输入 | 单元素位模式，Python整数或DSL int64标量。用作relu_limit时，8位输出要求0～255，16位输出要求0～65535，且编码必须表示目标类型中的有限正数。fp16的6.0编码为0x4600。 |

## 返回值说明

返回StorageBits包装对象；其value成员保存所传编码，不执行存储读写。

## 约束说明

编码须与接收该参数的接口所要求的数据类型一致。例如，为`float16`输出指定6.0的截断阈值时，使用`storage_bits(0x4600)`。返回对象不能作为普通数值参与算术运算。

## 调用示例

`storage_bits(0x4600)`将FP16位编码传给`relu_limit`，对应的数值上限为6.0。本例将矩阵乘积缩放一半，并校验超过上限的元素被截断为6.0。

<!-- example: storage_bits_example.py -->

```python
import torch
import torch_npu
import cannbotdsl as cbd


@cbd.kernel
def clipped_matmul(x, w, y):
    xl = cbd.Buffer(cbd.MemLoc.L1, cbd.dtypes.float16, cbd.make_layout((16, 32)))
    wl = cbd.Buffer(cbd.MemLoc.L1, cbd.dtypes.float16, cbd.make_layout((32, 32)))
    a = cbd.Buffer(cbd.MemLoc.L0A, cbd.dtypes.float16, cbd.make_layout((16, 32)))
    b = cbd.Buffer(cbd.MemLoc.L0B, cbd.dtypes.float16, cbd.make_layout((32, 32)))
    c = cbd.Buffer(cbd.MemLoc.L0C, cbd.dtypes.float32, cbd.make_layout((16, 32)))
    cbd.mem_copy(xl, x)
    cbd.mem_copy(wl, w)
    cbd.mem_copy(a, xl)
    cbd.mem_copy(b, wl)
    cbd.matmul(c, a, b)
    limit = cbd.storage_bits(0x4600)
    cbd.mem_copy(y, c.convert(cbd.dtypes.float16, scale=0.5, relu_limit=limit))


@cbd.host
def run(x, w, y):
    clipped_matmul[1](x, w, y)


def main():
    x = torch.zeros((16, 32), dtype=torch.float16)
    x[:, 0] = torch.arange(16)
    w = torch.zeros((32, 32), dtype=torch.float16)
    w[:, 0] = 1
    y = torch.empty((16, 32), dtype=torch.float16, device="npu")
    run(x.npu(), w.npu(), y)
    torch.npu.synchronize()
    expected = ((x.float() @ w.float().T) * 0.5).clamp(max=6).half()
    torch.testing.assert_close(y.cpu(), expected, rtol=0, atol=0)
    print("storage_bits example passed")


if __name__ == "__main__":
    main()
```
<!-- end-example -->

预期结果：

```text
storage_bits example passed
```
