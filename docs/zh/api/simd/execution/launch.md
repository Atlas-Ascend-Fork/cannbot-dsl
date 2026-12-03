# Kernel启动配置 {#kernel-启动配置}

## 功能说明

Kernel由`@host`函数通过方括号语法启动，方括号中的整数表示启动的block数量。纯SIMT Kernel的启动方式见[定义与启动纯SIMT核函数](../../../guide/programming/model/simt-programming.md#定义与启动纯simt核函数)。

## 调用形式

```python
import cannbotdsl


@cannbotdsl.host
def run(x, y, out):
    add_kernel[8](x, y, out)
```

上例中，`x`、`y`、`out`为核函数的实参。方括号内的`block`指定核函数本次启动的逻辑核数量，`[8]` 表示启动8个逻辑核。纯Vector或纯Cube场景下，该值分别表示启动的Vector Core或Cube Core实例数。在Mix 1:2模式下，该值表示启动的核组合数，每个组合包含1个Cube Core和2个Vector Core。

`block`支持Python `int`或非布尔DSL整型标量，取值须大于0。省略方括号或传入`None`时，默认启动1个逻辑核。

## 使用位置

- 启动语句须位于`@host`函数体中。例如，上面的`add_kernel[8](x, y, out)`写在`run`内部；不能将这条启动语句移到`@jit`辅助函数中，再由`run`调用该辅助函数。
- 不能在普通Python调用层直接调用 `@kernel`，也不能在 `@jit`或其他设备函数中启动Kernel。

## 相关接口

- [`@kernel`](../../utils/decorators/kernel.md)：定义Kernel。
- [`@host`](../../utils/decorators/host.md)：提供Kernel启动入口。
- [矢量函数作用域](../compute/vector/overview.md)：在Kernel中选择SIMD或SIMT计算模式。
