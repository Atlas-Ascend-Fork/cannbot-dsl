# 编译与运行概述

<span id="算子编译与调用"></span>
<span id="直接调用"></span>
<span id="使用参数规格编译"></span>
<span id="introduction-s3"></span>
<span id="组织host调用与kernel启动"></span>
<span id="六个装饰器"></span>
<span id="每种代码能写在哪"></span>
<span id="code-generation-s6"></span>
<span id="动态参数与配置"></span>
<span id="异步执行与发布"></span>
<span id="准备核函数与host入口"></span>
<span id="直接调用host函数"></span>
<span id="提前取得编译结果"></span>
<span id="显式编译与调用"></span>
<span id="声明参数规格"></span>
<span id="生成可调用程序"></span>
<span id="传入实际数据执行"></span>
<span id="选择调用方式"></span>
<span id="即时编译与提前编译"></span>
<span id="静态形状与动态形状"></span>
<span id="重复执行与异步提交"></span>
<span id="任务提交与结果读取"></span>

## 从Python调用算子

在[SIMD矢量加法](../../getting-started/add-simd.md#结果验证)中，调用 `add(src0, src1)` 即可取得两个输入逐元素相加的结果。`add` 分配输出 `dst` 后，调用由 `@host` 定义的入口 `run(src0, src1, dst)`。执行到这个入口时，框架根据这些 Tensor 的规格查找可执行程序。默认配置下，找到匹配的程序就提交执行，找不到才编译。

<figure id="编译与调用流程" class="guide-diagram guide-diagram--asc">

![直接调用 Host 入口时，框架匹配程序，必要时编译，再向 NPU 提交任务。](../../figures/jit-and-offline-compilation.svg)

<figcaption>直接调用 Host 入口时的编译与执行</figcaption>
</figure>

<span id="选择编译方式"></span>
<span id="再次调用host入口"></span>
<span id="核函数与host入口"></span>

## 程序在什么时候编译

| 编译方式 | 何时编译 | 如何运行 |
| --- | --- | --- |
| [在线编译（JIT）](./jit-compilation.md) | 在应用运行期间，为缺少匹配产物的输入规格编译程序 | 直接调用 Host 入口，或执行已取得的程序对象 |
| [离线编译](./aot-packaging.md) | 在构建阶段按预定的参数规格编译，保存产物供部署使用 | 用 `cbd.load` 加载并调用单个程序，或安装 wheel 后调用包提供的 Python 接口 |

<span id="显式取得可调用程序"></span>

## 调用 Host 入口与复用程序对象

算子接口可以直接调用 Host 入口，也可以先按输入、输出的规格取得程序对象。两种写法都可以用于上面的加法算子。

| 调用方式 | 何时匹配编译产物 | 怎样执行加法 |
| --- | --- | --- |
| 直接调用 Host 入口 | 每次调用 `run` 时，框架按实际参数匹配 | `run(src0, src1, dst)` |
| 复用程序对象 | 先用 `cbd.compile` 按指定的参数规格取得 `program` | 每次调用 `program(src0, src1, dst)`，使用同一个程序处理本次输入 |

同一个 `cbd.compile` 可以用在两个阶段。应用运行期间，[按输入规格获取并调用程序](./jit-compilation.md#按输入规格获取并调用程序)，缺少匹配产物时触发在线编译。在发布算子前，也可以在构建脚本中按指定规格调用 `cbd.compile`，将产物[打包部署](./aot-packaging.md)。

::: info 说明
**Native预编译产物的选择策略**

在默认的 Host 编译配置下，直接调用 Host 入口和显式调用 `cbd.compile` 都遵循环境变量 `CANNBOTDSL_NATIVE_BINARY_MODE` 指定的查找策略。

| 取值 | 处理方式 |
| --- | --- |
| `prefer`（默认） | 先查找匹配的 Native 产物。没有匹配项时查找编译缓存，缓存也未命中才启动后端编译 |
| `require` | 必须使用匹配的 Native 产物。没有匹配项时直接报错 |
| `off` | 跳过 Native 预编译产物，直接查找编译缓存。缓存未命中时启动后端编译 |
:::

<span id="输入规格与形状"></span>
<span id="两种编译方式如何使用形状"></span>
<span id="编译结果与缓存"></span>
<span id="重复调用同一个程序"></span>

<span id="输入长度变化时"></span>

## 编译结果的匹配与复用

直接调用 Host 入口时，框架按实际 Tensor 的 shape、元素类型和 `stride` 等条件匹配程序。以长度为 64 的输入为例，同一设备和编译配置下，只改变元素数值，可以复用已有的编译产物。若算子允许输入长度变化，可以在显式编译时将长度声明为动态维度，让同一个程序接受指定范围内的长度。声明方法见[参数规格与形状](./jit-arguments.md#同一核函数如何处理静态和动态shape)。
