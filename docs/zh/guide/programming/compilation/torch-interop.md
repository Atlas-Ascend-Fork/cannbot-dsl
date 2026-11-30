# 算子调用与异步执行

<span id="pytorch集成与异步执行"></span>

算子调用代码负责准备输入、输出和工作空间，再调用DSL程序。设备任务提交后，Python 调用可以返回输出 Tensor。同一流上的后续计算可以继续使用该输出。

<span id="torch-interop-s0"></span>
<span id="三层结构里的第3层"></span>

## 组织算子接口

| 环节 | 主要工作 |
| --- | --- |
| 输入处理 | 检查算子支持的形状、类型、存储格式和设备 |
| 配置与编译 | 计算Tiling，取得与参数规格匹配的编译结果 |
| 存储准备 | 分配本次输出和GM工作空间 |
| 提交执行 | 传入实际Tensor，调用已编译程序并返回输出 |

Host侧调用函数可以返回一个Tensor、多个Tensor，或更新约定的输入。被修改的输入应在算子接口中明确说明。DSL中的`@host`与`@kernel`通过参数接收输出存储，不通过返回Tensor分配输出。

<span id="torch-interop-s2"></span>
<span id="torch-interop-s3"></span>

## Tensor参数与数据类型

使用PyTorch NPU Tensor前，需要导入`torch_npu`注册NPU后端。输入所在设备、形状、`stride` 和类型应满足算子及编译参数规格的要求；只有要求连续输入的实现，才应将连续性作为接口限制。

常见数据类型的对应关系如下：

| DSL数据类型 | PyTorch侧表示 |
| --- | --- |
| `float16`、`bfloat16`、`float32` | `torch`中的同名类型 |
| `float8_e4m3fn`、`float8_e5m2` | `torch`中的同名类型 |
| `float8_e8m0` | `torch.float8_e8m0fnu`，或使用约定的字节表示 |
| `hifloat8` | 使用约定的字节表示 |
| `fp4x2_e2m1`、`fp4x2_e1m2` | 使用`torch.int8`或`torch.uint8`保存打包字节 |

按字节传递低精度数据时，调用方必须按算子约定准备实际编码和存储格式。例如，逻辑形状为`(16, 64)`的FP4输入包含1024个4位元素，可由`(16, 32)`的8位Tensor保存。FP4 的编码见[浮点数据类型](../../appendix/data-types.md#低精度浮点格式)。

Tensor列表可使用[TensorListSpec](../../../api/compilation/host/specs/tensor_list_spec.md)描述，结构化参数可使用`StructSpec`。参数声明方法见[参数规格与形状](./jit-arguments.md)。

<span id="torch-interop-s6"></span>

## 准备输出与工作空间

输出用于保存算子结果，工作空间用于保存计算过程中的中间数据。两者通常由Host侧调用代码分配，并作为GM Tensor传入DSL程序。

| 项目 | 处理原则 |
| --- | --- |
| 形状与容量 | 根据Tiling和实际中间数据确定，并计入对齐与补齐 |
| 数据类型 | 根据保存的数据选择；可以是部分和、量化数据、缩放因子或其他中间结果 |
| 初始值 | 完整覆盖后再读取的区域无需预先清零；依赖初值的累加或同步状态需按协议初始化 |
| 使用期间 | 在设备任务使用期间保持底层存储有效 |
| 并发调用 | 输出和临时数据需使用互不冲突的存储，或建立正确的复用依赖 |

可以将程序对象和工作空间的规格一起缓存。执行时再按规格为本次调用分配输出和工作空间，避免并发任务写入同一片存储。

允许调用方提供工作空间时，应检查容量、类型、设备和布局。只读辅助数据则可按形状、类型和设备缓存。

<span id="torch-interop-s4"></span>
<span id="stream语义为什么必须synchronize"></span>
<span id="执行流"></span>

## 执行流与结果读取

执行流（Stream）组织设备任务的提交顺序。算子提交任务后可以返回输出Tensor，设备上的后续任务再使用该输出。

例如，两个核函数先后在同一执行流中提交，第一个核函数将结果写入GM工作空间，第二个核函数读取这份结果。运行时按流内任务顺序建立依赖，Host可以继续提交任务。需要在CPU上使用计算结果时，再按结果读取接口的要求等待相应任务完成。

<figure class="guide-diagram guide-diagram--asc" tabindex="0" aria-label="Host提交后返回，设备按执行流顺序完成任务">

![Host提交后返回，设备按执行流顺序完成任务。](../../figures/host-device-async.svg)

<figcaption>Host提交与设备异步执行</figcaption>
</figure>

| 后续操作 | 处理方式 |
| --- | --- |
| 同一流上的设备计算 | 按流内顺序提交，不必在每个算子后等待设备完成 |
| 不同流访问同一数据 | 使用事件或流同步建立依赖 |
| 默认阻塞方式复制到CPU | 遵守复制接口自身的完成语义 |
| 异步复制后在Host使用结果 | 按复制接口要求等待完成 |
| 设备调试输出回读 | 按相应调试接口要求等待完成 |

含NPU Tensor的DSL调用可根据Tensor确定设备，并使用对应的当前执行流。AI CPU显式启动所需的流句柄在[AI CPU编译与调用](../model/aicpu-runtime.md)中介绍。

<span id="torch-interop-s9"></span>
<span id="性能计时"></span>
<span id="复用编译结果与性能计时"></span>
<span id="torch-interop-s8"></span>
<span id="torch-interop-s10"></span>
<span id="torch-interop-s11"></span>
<span id="接入图模式"></span>
<span id="参与superkernel融合"></span>

将算子用于图模式时，还需声明构图所需的输出规格，见[算子入图](../advanced/graph-integration.md)。
