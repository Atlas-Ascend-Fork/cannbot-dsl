# 术语表

本表介绍 CANNBot-DSL 编程中常用的术语。昇腾通用术语见[昇腾术语表](https://gitcode.com/cann/docs/blob/master/docs/zh/common-ref/glossary.md)。

| 术语 | 含义 |
| --- | --- |
| CANNBot-DSL | 用 Python 编写昇腾 NPU 算子的领域专用语言。 |
| [Host 入口](../programming/model/model-overview.md#装饰器与函数) | 用 `@cbd.host` 声明的函数，负责设置启动参数并调用核函数。 |
| [AI Core 核函数](../programming/model/model-overview.md#装饰器与函数) | 用 `@cbd.kernel` 声明的函数，描述 AI Core 上的数据访问与计算。 |
| [DSL 辅助函数](../programming/model/model-overview.md#装饰器与函数) | 用 `@cbd.jit` 声明的函数，供 Host 入口或核函数复用。 |
| [Tensor](../programming/model/data-organization/tensor-and-buffers.md) | 表示核函数访问的数据，包含形状、元素类型、存储位置和布局等信息。 |
| [Layout](../programming/model/data-organization/tensor-and-buffers.md) | 由形状和步长组成，描述 Tensor 的各个元素在存储空间中的位置。 |
| [Buffer](../programming/model/data-organization/tensor-and-buffers.md) | 按指定的存储位置、元素类型和布局分配一块片上缓冲区，返回访问该缓冲区的 Tensor。 |
| [RingBuffer](../programming/model/data-organization/ring-buffer.md) | 管理多块轮流使用的片上缓冲区，分别按读写顺序选择本次读取或写入的缓冲区。 |
| [缓冲区自动同步](../programming/model/memory-model.md) | 框架根据片上缓冲区的读写依赖插入同步，保证写完后再读、读完后再覆盖。 |
| [BlockSync](../../api/simd/execution/synchronization/block-sync.md) | 通过硬件通知实现核间同步。发送方调用 `arrive` 发出通知，接收方调用 `wait` 等待通知。 |
| [GroupSync](../../api/simd/execution/synchronization/group-sync.md) | 多个核按轮次复用缓冲区时，通过工作空间中的计数器确定每块缓冲区何时可读、何时可再次写入。 |
| [TensorSpec](../programming/compilation/jit-arguments.md) | 编译时声明的 Tensor 参数规格，包括形状、元素类型和步长等信息。 |
| [Dim](../programming/compilation/jit-arguments.md) | 用于在参数规格中声明动态维度。执行时，框架从传入的 Tensor 获取该维度的实际长度。 |
