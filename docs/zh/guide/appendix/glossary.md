# 术语表

## 执行与编译

| 术语 | 含义 |
| --- | --- |
| Host | 执行应用程序并下发设备任务的主机侧 |
| Device | 执行设备任务的昇腾 NPU 侧 |
| Kernel | 在设备上执行的核函数 |
| Stream（流） | Host 向 Device 下发任务的队列。同一 Stream 内的任务按入队顺序执行 |
| JIT | 即时编译（Just-In-Time） |
| AOT | 提前编译（Ahead-of-Time） |
| SuperKernel | SuperKernel 是一种算子的二进制融合技术 |

## 计算与并行

| 术语 | 含义 |
| --- | --- |
| AI Core | 昇腾 AI 处理器的计算核心 |
| AIC（Cube 核） | 执行矩阵计算的核 |
| AIV（Vector 核） | 执行矢量计算的核 |
| SIMD | 单指令多数据，一条指令处理多个数据元素 |
| SIMT | 单指令多线程，多个线程并行执行指令，各线程处理自己的数据 |
| VF（Vector Function） | 矢量函数，由一个可独立调度的函数块表示 |
| Thread Block（线程块） | 由一组线程组成的并行执行单元 |
| Tiling | 数据的切分和分块 |

## 存储与数据格式

| 术语 | 含义 |
| --- | --- |
| Tensor（张量） | 存放算子计算数据的多维数据结构 |
| GM（Global Memory） | 设备的主内存，位于 AI Core 外部 |
| UB（Unified Buffer） | AI Core 内部存储，主要用于矢量计算 |
| L1 Buffer | 主要缓存矩阵计算所需数据的片上存储 |
| L0A、L0B、L0C Buffer | 分别存放矩阵乘法的左操作数、右操作数和累加结果 |
| Fixpipe | 搬出矩阵计算结果并可随路处理数据的单元 |
| Workspace（工作空间） | 在 GM 中开辟的空间，用于暂存算子的中间结果或临时数据 |
| DoubleBuffer（双缓冲） | 通过两块缓冲区让数据搬入、计算和搬出能够重叠执行 |
| ND | 普通的 N 维数据格式 |
| 分形（Fractal Matrix） | 将矩阵切分后得到的小矩阵，用于适配 Cube 的计算粒度 |
| NZ（FRACTAL_NZ） | 分形之间按列优先排列，分形内部按行优先排列 |
| ZN（FRACTAL_ZN） | 分形之间按行优先排列，分形内部按列优先排列 |

## 浮点数据类型

| 术语 | 含义 |
| --- | --- |
| HF32 | 用于算子内部计算的浮点类型，数值范围与 FP32 相同，尾数精度较低 |
| HiF8（HIFloat8） | 昇腾 AI 处理器使用的 8 位浮点格式，通过点位域调整指数和尾数的位宽 |
| MX（Microscaling） | 微缩放格式，一组元素共享一个缩放因子 |

## 参考资料

- **执行与编译**　[CANN 应用软件开发指南][acl]、[Ascend C 核函数调用][kernel]、[Runtime 的 Stream 概念][stream]、[昇腾社区的 JIT 与 AOT 说明][compile]、[Ascend C 术语表][asc-terms]
- **计算与并行**　[Ascend C 抽象硬件架构][ai-core]、[Ascend C 抽象硬件架构][hardware]、[Ascend C 的 SIMD 与 SIMT][simd]、[Ascend C 的 SIMD 与 SIMT 混合编程][vf]、[Ascend C 术语表][asc-thread]、[CANN Autofuse 术语表][autofuse]
- **存储与数据格式**　[Ascend C 术语表][asc-thread]、[CANN Autofuse 术语表][autofuse]、[Ascend C 的数据排布格式][asc-overview]、[Ascend C 术语表][asc-storage]、[Ascend C 的 DoubleBuffer 场景][double-buffer]、[CANN PyPTO 的数据格式说明][nd]
- **浮点数据类型**　[CANN 的 HF32 说明][hf32]、[CANN 量化数据类型说明][quant]

[acl]: https://www.hiascend.com/doc_center/source/zh/CANNCommunityEdition/81RC1alpha002/devguide/appdevg/aclpythondevg/CANN%E7%A4%BE%E5%8C%BA%E7%89%88%208.1.RC1.alpha002%20AscendCL%E5%BA%94%E7%94%A8%E8%BD%AF%E4%BB%B6%E5%BC%80%E5%8F%91%E6%8C%87%E5%8D%97%20%28Python%29%2001.pdf#page=20
[kernel]: https://www.hiascend.com/doc_center/source/zh/CANNCommunityEdition/80RC1alpha002/devguide/opdevg/ascendcopdevg/atlas_ascendc_10_0010.html
[stream]: https://www.hiascend.com/doc_center/source/zh/canncommercial/900/programug/acldevg/runtime_doc_dev_0011.html
[compile]: https://www.hiascend.com/doc_center/source/zh/mindie/100/mindietorch/Torchdev/MindIE%201.0.0%20Torch%E5%BC%80%E5%8F%91%E6%8C%87%E5%8D%97%20%28Python%29%2001.pdf#page=12
[asc-terms]: https://www.hiascend.com/doc_center/source/zh/CANNCommunityEdition/900beta2/opdevg/Ascendcopdevg/CANN%E7%A4%BE%E5%8C%BA%E7%89%88%209.0.0-beta2%20Ascend%20C%E7%AE%97%E5%AD%90%E5%BC%80%E5%8F%91%E6%8C%87%E5%8D%97%2001.pdf#page=194
[hardware]: https://www.hiascend.com/doc_center/source/zh/CANNCommunityEdition/900beta2/opdevg/Ascendcopdevg/CANN%E7%A4%BE%E5%8C%BA%E7%89%88%209.0.0-beta2%20Ascend%20C%E7%AE%97%E5%AD%90%E5%BC%80%E5%8F%91%E6%8C%87%E5%8D%97%2001.pdf#page=168
[simd]: https://www.hiascend.com/doc_center/source/zh/CANNCommunityEdition/900beta2/opdevg/Ascendcopdevg/CANN%E7%A4%BE%E5%8C%BA%E7%89%88%209.0.0-beta2%20Ascend%20C%E7%AE%97%E5%AD%90%E5%BC%80%E5%8F%91%E6%8C%87%E5%8D%97%2001.pdf#page=73
[asc-thread]: https://www.hiascend.com/doc_center/source/zh/CANNCommunityEdition/900beta2/opdevg/Ascendcopdevg/CANN%E7%A4%BE%E5%8C%BA%E7%89%88%209.0.0-beta2%20Ascend%20C%E7%AE%97%E5%AD%90%E5%BC%80%E5%8F%91%E6%8C%87%E5%8D%97%2001.pdf#page=195
[autofuse]: https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/900beta2/graph/graphdevg/autofuse_1_0050.html
[asc-overview]: https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/83RC1/opdevg/Ascendcopdevg/atlas_ascendc_10_00031.html
[asc-storage]: https://www.hiascend.com/doc_center/source/zh/CANNCommunityEdition/900beta2/opdevg/Ascendcopdevg/CANN%E7%A4%BE%E5%8C%BA%E7%89%88%209.0.0-beta2%20Ascend%20C%E7%AE%97%E5%AD%90%E5%BC%80%E5%8F%91%E6%8C%87%E5%8D%97%2001.pdf#page=192
[double-buffer]: https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/83RC1alpha001/opdevg/Ascendcopdevg/atlas_ascendc_10_0079.html
[nd]: https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/920beta1/programug/pyptoopdevg/docs/zh/tutorials/development/tensor_creation.md
[hf32]: https://www.hiascend.com/doc_center/source/zh/CANNCommunityEdition/80RC3alpha003/devaids/auxiliarydevtool/CANN%208.0.RC3.alpha003%20%E5%BC%80%E5%8F%91%E5%B7%A5%E5%85%B7%E4%BD%BF%E7%94%A8%E6%8C%87%E5%8D%97%2001.pdf#page=200
[quant]: https://www.hiascend.com/doc_center/source/zh/CANNCommunityEdition/910beta1/devaids/amct/atlasamct_16_0004.html
[ai-core]: https://www.hiascend.com/doc_center/source/zh/CANNCommunityEdition/82RC1alpha002/opdevg/Ascendcopdevg/CANN%E7%A4%BE%E5%8C%BA%E7%89%88%208.2.RC1.alpha002%20Ascend%20C%E7%AE%97%E5%AD%90%E5%BC%80%E5%8F%91%E6%8C%87%E5%8D%97%2001.pdf#page=31
[vf]: https://www.hiascend.com/doc_center/source/zh/CANNCommunityEdition/900beta2/opdevg/Ascendcopdevg/CANN%E7%A4%BE%E5%8C%BA%E7%89%88%209.0.0-beta2%20Ascend%20C%E7%AE%97%E5%AD%90%E5%BC%80%E5%8F%91%E6%8C%87%E5%8D%97%2001.pdf#page=72
