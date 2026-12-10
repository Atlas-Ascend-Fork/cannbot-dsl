# vtranspose

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

将UB中的256个元素按16×16矩阵转置，写入`dst`。对行列下标$i,j$，有$dst_{i,j}=src_{j,i}$。

## 函数原型

```python
vtranspose(dst: Tensor, src: Tensor) -> None
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| dst | 输出 | 连续UB Tensor，元素类型与`src`相同，容纳256个元素。 |
| src | 输入 | 连续UB Tensor，元素类型为int16或uint16，提供256个元素。 |

## 返回值说明

无返回值。转置结果写入`dst`。

## 约束说明

源和目标起始地址须32字节对齐，读写范围须分离。

## 调用示例

转置一个16×16的int16矩阵，在Host侧逐元素校验。

```python
import torch
import torch_npu
import cannbotdsl as cbd


@cbd.kernel
def example_kernel(src, out):
    layout = cbd.make_layout((256,))
    a = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.int16, layout)
    b = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.int16, layout)
    cbd.mem_copy(a, src)
    cbd.vtranspose(b.reshape((16, 16)), a.reshape((16, 16)))
    cbd.mem_copy(out, b)


@cbd.host
def run(src, out):
    example_kernel[1](src, out)


def main():
    src = torch.arange(256, dtype=torch.int16)
    out = torch.empty_like(src, device="npu")
    run(src.npu(), out)
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu().reshape(16, 16), src.reshape(16, 16).T)
    print("vtranspose example passed")


if __name__ == "__main__":
    main()
```

预期结果：

```text
vtranspose example passed
```
