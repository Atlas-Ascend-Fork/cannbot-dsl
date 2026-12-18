# 概述

调用算子时，可以直接把Tensor传给Host入口，也可以先取得一个可重复调用的程序。两种写法都能复用已有的编译结果。

## 从Python调用算子

在[矢量加法示例](../../getting-started/add-simd.md#定义host启动入口)中，`add(src0, src1)`返回两个输入逐元素相加的结果。

```python
def add(src0, src1):
    dst = torch.empty_like(src0)
    run(src0, src1, dst)
    return dst
```

`add`先分配输出Tensor `dst`，再调用Host入口`run`。框架根据三个Tensor的规格查找可执行程序。默认情况下，找到匹配的程序就直接执行，找不到才编译。

![直接调用Host入口时，框架匹配程序，必要时编译，再向NPU提交任务。](../../figures/jit-and-offline-compilation.svg)

## 程序在什么时候编译

| 编译方式 | 编译时机 |
| --- | --- |
| [在线编译（JIT）](./jit-compilation.md) | 应用运行时，如果没有匹配的编译产物，框架就按本次调用的参数规格编译程序 |
| [离线编译（AOT）](./aot-packaging.md) | 部署前，开发者按预定规格编译并保存程序。部署后，应用加载编译产物并执行 |

## 调用Host入口与复用程序对象

如果要多次执行矢量加法，可以每次都调用`run`，也可以先调用一次`cbd.compile`，再反复执行它返回的程序。

| 调用方式 | 何时匹配编译产物 | 怎样执行加法 |
| --- | --- | --- |
| 直接调用Host入口 | 每次调用`run`时，框架根据实际参数匹配产物 | `run(src0, src1, dst)` |
| 复用程序对象 | 调用`cbd.compile`时，框架根据指定的规格匹配产物，返回程序对象`program` | 多次调用`program(src0, src1, dst)`，无需再次匹配 |

`cbd.compile`也可用于[离线编译](./aot-packaging.md)。例如，在构建阶段调用`cbd.compile`并保存程序，部署后即可用`cbd.load`加载。

**预编译二进制产物的选择策略**

[CANNBOTDSL_BINARY_MODE](../../appendix/env_vars/CANNBOTDSL_BINARY_MODE.md)控制进程中预编译产物的查找方式。下表适用于保留核函数源码且使用默认配置（`force_jit=False`）的算子。选项说明见[Host.setOpConfig的compile配置](../../../api/utils/compilation/host/set-op-config.md#compile配置)。

| 取值 | 如何取得程序 |
| --- | --- |
| `prefer`（默认） | 优先使用匹配的预编译产物。找不到时查找编译缓存，缓存也未命中时再编译 |
| `require` | 只使用预编译产物，找不到匹配的产物时报错 |
| `off` | 跳过预编译产物，直接查找编译缓存，缓存未命中时再编译 |

> [!NOTE]不含核函数源码的算子包（试验）
> [不交付核函数源码](./aot-packaging.md#隐藏核函数源码)时，算子只能使用已发布的预编译产物。使用`prefer`或`require`时，找不到匹配的产物就会报错。使用`off`时，算子无法运行。

## 编译结果的匹配与复用

直接调用Host入口时，框架按实际Tensor的shape、元素类型和`stride`等条件匹配程序。以长度为64的输入为例，同一设备和编译配置下，只改变元素数值，可以复用已有的编译产物。若算子允许输入长度变化，可以在显式编译时将长度声明为动态维度，让同一个程序接受指定范围内的长度。声明方法见[参数规格与形状](./jit-arguments.md#同一核函数如何处理静态和动态形状)。
