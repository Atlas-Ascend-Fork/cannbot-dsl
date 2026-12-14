# Constexpr

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 简介

`Constexpr[T]` 是用于函数参数注解的类型标记，表示该参数的值需要在编译时确定。调用函数时传入的是`T`类型的实际值，不需要构造`Constexpr`对象。

## 定义

`cbd.Constexpr[T]`

`T`表示参数的实际Python类型，例如`int`或`float`。`Constexpr`只用于注解，不能直接调用或实例化。

## 调用示例

将 `tile` 声明为编译期常量。调用 `run(x, out, 64)` 时，框架在编译时按 64 个元素确定 UB 缓冲区的大小。

```python
import torch
import torch_npu
import cannbotdsl as cbd


@cbd.kernel
def copy_kernel(x: cbd.Tensor, out: cbd.Tensor, tile: cbd.Constexpr[int]):
    buf = cbd.Buffer(cbd.MemLoc.UB, x.dtype, cbd.make_layout((tile,)))
    cbd.mem_copy(buf, x)
    cbd.mem_copy(out, buf)


@cbd.host
def run(x: cbd.Tensor, out: cbd.Tensor, tile: cbd.Constexpr[int]):
    copy_kernel[1](x, out, tile)


def main():
    x = torch.arange(64, dtype=torch.float32, device="npu")
    out = torch.empty_like(x)
    run(x, out, 64)
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu(), x.cpu())
    print("Constexpr example passed")


if __name__ == "__main__":
    main()
```

**预期结果**

```text
Constexpr example passed
```
