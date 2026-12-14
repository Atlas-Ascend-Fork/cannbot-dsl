# Kernel启动配置

## 功能说明

在 `@cbd.host` 函数中使用 `kernel[block](...)` 启动核函数。`block` 指定启动的 Block 数量。纯 SIMT 核函数的启动方式见[定义与启动纯SIMT核函数](../../../guide/programming/model/simt-programming.md#定义与启动纯simt核函数)。

## 调用形式

在 `@cbd.host` 函数中调用 `add_kernel[8](x, y, out)` 时，`x`、`y` 和 `out` 是核函数的实参。`add_kernel[8]` 表示启动 8 个逻辑核（Block）。以 Ascend 950PR&950DT系列产品为例，不同类型的算子使用的计算核如下表所示。

| 算子类型 | 每个 Block 的组成 | 启动 8 个 Block 时参与计算的核 |
| --- | --- | --- |
| Cube 算子 | 一个 AIC | 8 个 AIC |
| Vector 算子 | 一个 AIV | 8 个 AIV |
| Mix 算子 | 一个 AIC 和两个 AIV | 8 个 AIC 和 16 个 AIV |

CANNBot-DSL 根据目标架构确定 Mix 算子的 AIC 与 AIV 配比。

`block`支持Python `int`或非布尔DSL整型标量，取值须大于0。启动时必须显式指定 `block`。

## 使用位置

- 启动语句须位于`@cbd.host`函数体中。不能将启动语句移到 `@cbd.jit` 辅助函数中。
- 不能在普通Python调用层直接调用 `@cbd.kernel`，也不能在 `@cbd.jit`或其他设备函数中启动Kernel。

## 调用示例

启动 8 个 Block 计算两个长度为 8 的向量之和。每个 Block 只读写自己负责的元素。

```python
import torch
import torch_npu
import cannbotdsl as cbd


@cbd.kernel
def add_kernel(x, y, out):
    # 每个 Block 根据编号处理一个元素。
    i = cbd.get_block_idx()
    # 不同 Block 写入同一行的不同元素，直接写入 GM。
    cbd.scalar.vec_store_bypass(out.ptr(i), x[i] + y[i])


@cbd.host
def run(x, y, out):
    add_kernel[8](x, y, out)


def main():
    x = torch.arange(8, dtype=torch.int32, device="npu")
    y = torch.ones_like(x)
    out = torch.empty_like(x)
    run(x, y, out)
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu(), x.cpu() + y.cpu())
    print("launch example passed")


if __name__ == "__main__":
    main()
```

**预期结果**

```text
launch example passed
```

## 相关接口

- [`@cbd.kernel`](../../utils/decorators/kernel.md)：定义Kernel。
- [`@cbd.host`](../../utils/decorators/host.md)：提供Kernel启动入口。
- [矢量函数作用域](../compute/vector/overview.md)：在Kernel中选择SIMD或SIMT计算模式。
