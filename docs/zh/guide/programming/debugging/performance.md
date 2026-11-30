# 性能调优

<span id="性能优化"></span>

优化 AI Core 核函数时，先用相同输入测得设备任务耗时，再选择一项改动进行对比。[性能测量与分析](./performance-measurement.md)介绍如何建立基线。下表给出三种常见现象，以及可以从哪里开始检查。

| 观察到的现象 | 查看哪些数据 | 优先检查 |
| --- | --- | --- |
| 可用核较多，实际参与计算的核少；或少数核很晚才结束 | 用 msOpProf 的 `OpBasicInfo.csv` 核对启动的 Block 数和任务耗时，再从各核的活动区间观察结束时间 | 能拆出多少独立任务，各核分别承担多少工作 |
| 相邻输出块使用相同的输入，程序却反复从 GM 搬入 | 根据切片和搬运代码统计每块输入的读取次数，结合 `Memory.csv` 的带宽指标和 `L2Cache.csv` 的命中率分析 | 能否在同一核内保留输入块，或调整遍历次序以利用缓存 |
| 计算流水有空档，下一块输入仍在搬运 | 从通算流水图对照搬入和计算的起止时间，用 `PipeUtilization.csv` 查看相关流水的耗时与占比 | 下一块何时发起搬入，输入缓冲区何时可以再次写入 |

这些报告由 CANN 性能工具生成，可用指标取决于设备与采集配置。报告文件及指标说明见 [Ascend C 性能调优](https://asc.gitcode.com/guide/programming_guide/debug_and_tuning/performance_tuning.html)。

<span id="别拿simt当优化手段"></span>
<span id="performance-s0"></span>
<span id="performance-s1"></span>
<span id="第一步-判断瓶颈类型"></span>
<span id="层次1-多核切分与负载均衡"></span>
<span id="performance-s2"></span>
<span id="负载均衡率"></span>
<span id="performance-s3"></span>
<span id="准备多套实现"></span>
<span id="performance-s4"></span>
<span id="performance-s5"></span>
<span id="performance-s6"></span>
<span id="搬入搬出时顺便换类型"></span>
<span id="常见反模式"></span>
<span id="performance-s7"></span>
<span id="compiler-options-s14"></span>
<span id="performance-s8"></span>
<span id="参考样例"></span>
<span id="performance-s9"></span>
<span id="performance-s10"></span>
<span id="基本轮转"></span>
<span id="别启动用不上的核"></span>
<span id="启动核数配置"></span>
<span id="hardware-model-s1"></span>
<span id="stream-k-解决长尾"></span>
<span id="多源-多目标搬运"></span>
<span id="在host侧推导-不在kernel里"></span>
<span id="control-flow-s6"></span>
<span id="nddma与padding"></span>
<span id="第三层-msprof-——-验证「行为是否符合预期」"></span>
<span id="指令双发与访存"></span>
<span id="测量规范"></span>
<span id="调优流程"></span>
<span id="任务轮转与启动核数"></span>
<span id="stream-k与部分和合并"></span>
<span id="从单算子到任务间优化"></span>
<span id="验证调优结果"></span>

<span id="多核任务分配"></span>

## 参与计算的核较少或负载不均

**增加并行度。** 以复制 65,536 个 `float32` 元素为例，每块 128 个元素，共有 512 个互不重叠的输出块。启动 1 个 Block 时，它依次处理全部 512 块；启动 4 个 Block 时，各 Block 从自己的编号开始，每次跨过 4 块，各处理 128 块。每次搬运的数据量相同。

| 启动的 Block 数 | 每个 Block 处理的块数 | 设备任务耗时中位数 |
| ---: | ---: | ---: |
| 1 | 512 | 125.915 µs |
| 4 | 128 | 39.966 µs |

这是 Ascend 950DT 上相同输入、相同核函数的测量结果，预热后交替采集各 15 次。此例验证了增加并行度的收益。完整核函数和测量方法见[分块复制示例](./performance-measurement.md#预热与采样)。

**改善负载均衡。** 如果已经使用多个核，应进一步比较各核承担的实际计算量。例如，各序列长度不同时，即使每个核分到相同数量的序列，也可能有少数核最后才完成。可以按有效数据块数重新分配任务，再比较各核结束时间和整个任务耗时。

当矩阵乘法的输出块很少、归约维度 K 很长时，还可以沿 K 划分任务，由多个核计算部分和再合并。采用 Stream-K 时，应将部分和的写入、归约和同步一并计入设备耗时。[Stream-K 矩阵乘法样例](https://gitcode.com/cann/cannbot-dsl/blob/master/samples/matmul/matmul/matmul_streamk.py)

<span id="vector侧的ub预算"></span>
<span id="double-buffer是起点"></span>
<span id="用随路转换-别单独算一遍"></span>
<span id="l2-cache策略"></span>
<span id="对齐"></span>
<span id="诊断配置与ub占用"></span>
<span id="降精度"></span>
<span id="从硬件查容量-不要硬编码"></span>
<span id="ub容量与诊断功能"></span>
<span id="层次4-搬运效率"></span>
<span id="分区搬运"></span>
<span id="层次2-tiling"></span>
<span id="滑动窗口-让相邻核共享数据"></span>
<span id="让数据留在寄存器里"></span>
<span id="寄存器复用与溢出"></span>
<span id="寄存器内数据复用"></span>
<span id="核间任务与数据复用"></span>
<span id="调整矩阵块的遍历次序"></span>
<span id="核内分块与容量"></span>

<span id="核内分块与数据复用"></span>

## 同一输入块被反复搬入

以矩阵乘法为例，沿 N 方向的两个输出块使用同一 K 范围内的 A 块。先对照切片和搬运代码，核对这块 A 从 GM 搬到 L1 的次数。如果同一个核先后计算这两个输出块，可以将 A 保留在 L1，第二次只搬入新的 B 块。调整后，核对该 A 块是否少搬入一次，并比较设备耗时。块大小与片上容量的关系见[核内分块与存储容量](../model/tiling-capacity.md)。

如果两个输出块由不同的核计算，各核使用各自的 L1。此时调整块的遍历次序，可以让两次对 A 的读取在时间上接近。是否改善了 L2 缓存复用，可通过命中率和任务耗时验证。

<span id="规格速查"></span>
<span id="达成率怎么看"></span>
<span id="层次5-计算效率"></span>
<span id="roofline-把「理论上限」算成一个数"></span>
<span id="分析性能瓶颈"></span>
<span id="roofline性能模型"></span>
<span id="矩阵乘法的理论耗时"></span>
<span id="根据计算访存比选择优化方向"></span>
<span id="比较估算与测量"></span>
<span id="搬运与计算效率"></span>

::: details 用 Roofline 模型估算矩阵乘法的性能上限
设运算量为 F、访问某一级存储的数据量为 Q、对应计算单元的峰值吞吐为 P、该存储通路的峰值带宽为 B。理论耗时下限取 `max(F/P, Q/B)`。比较 `F/Q` 和 `P/B`，可初步判断该估算受计算还是带宽限制。

对于由 Cube 执行的矩阵乘法，P 应取目标设备、目标精度的 Cube 峰值。下表按设备档位列出 Cube 峰值与 Cube、Vector 合计峰值，单位为 TFLOPS。[《昇腾 950 NPU 架构白皮书》表 3-1](https://public-download.obs.cn-east-2.myhuaweicloud.com/ascend/%E6%98%87%E8%85%BE950%20NPU%E6%9E%B6%E6%9E%84%E7%99%BD%E7%9A%AE%E4%B9%A6.pdf#page=13)

| 输入精度 | 950PR（32个Cube Core）仅Cube / 合计 | 使用合计值高估的吞吐（950PR） | 950DT（36个Cube Core）仅Cube / 合计 |
| --- | ---: | ---: | ---: |
| MXFP4 | 1730 / 1784 | 3.1% | 1946 / 2007 |
| HiF8、MXFP8、FP8 | 865 / 919 | 6.2% | 973 / 1034 |
| BF16、FP16 | 432 / 486 | 12.5% | 486 / 547 |
| TF32 | 216 / 243 | 12.5% | 243 / 273 |

以 32 个 Cube Core 的 950PR 为例，计算两个 4096 × 4096 的 FP16 方阵，一次乘加按两次浮点运算计。按 432 TFLOPS 估算，计算耗时至少约为 `2 × 4096³ ÷ (432 × 10¹²) = 318 µs`。若两个 FP16 输入分别从 HBM 读取一次，结果以 FP16 写回一次，则计算访存比约为 1365 FLOP/字节。若实际分块导致输入被反复读取，应把重复访存计入 Q，重新估算。设备实测还包含同步、流水等待等开销。
:::

<span id="写在控制流上的性能提示"></span>
<span id="按预算自适应加深"></span>
<span id="用融合接口"></span>
<span id="硬件循环与指令调度"></span>
<span id="下一步"></span>
<span id="层次3-流水并行"></span>
<span id="depth不等于流水"></span>
<span id="减少同步次数"></span>
<span id="buffer-pipeline-comparison"></span>
<span id="unitflag-乘加与搬出的细粒度并行"></span>
<span id="满足hardware-loop规范"></span>
<span id="用-unroll-提升指令双发"></span>
<span id="融合计算接口"></span>
<span id="预取流水与同步"></span>

<span id="搬运与计算流水"></span>

## 计算等待下一块输入

先在通算流水图中找到计算等待的区间，确认下一块输入的搬入何时开始。若搬入一直推迟到当前块计算结束，可以尝试[用双缓冲提前搬入下一块](../advanced/onchip-memory.md#安排缓冲区与预取)，再比较相同输入下的流水图和设备任务耗时。

下面比较同一矢量加法的两种实现。两者均使用 4 个 Block，输入为 65,536 个 `float32` 元素，每块 128 个元素，加载、加法和写回代码相同。

| 执行安排 | 每路缓冲区数量 | 设备任务耗时中位数 |
| --- | ---: | ---: |
| 当前块搬入、计算、搬出后，再处理下一块 | 1 | 19.953 µs |
| 提前搬入下一块，计算当前块，搬出上一块结果 | 2 | 10.631 µs |

在 Ascend 950DT 上，两种实现均通过精度验证，预热后交替采集各 15 次。表中耗时反映的是**缓冲深度与执行顺序一同调整**的效果。要确认具体哪些阶段发生了重叠，应查看该配置的核内流水图。

::: details 进一步判断搬入对任务耗时的影响
在 `@cbd.kernel` 上方使用 `@cbd.debug("disablepipes='mte2'")`，可以生成用于性能分析的流水消融版本。在本例中，MTE2 负责从 GM 搬入 UB。屏蔽这条流水的数据指令后，在相同条件下比较设备耗时，可以辅助判断输入搬运对整体耗时的影响。流水之间存在重叠，两个版本的时间差不能直接作为搬入耗时。精度验证和最终性能测量均应使用保留完整指令的版本。
:::

如果主要耗时已集中在矢量计算，可继续检查寄存器中的中间结果复用以及 VF 循环的生成代码，见[矢量计算优化](../model/vector/vector-performance.md)。如果单个核函数执行较短，而时间线显示多个任务之间存在明显间隙，可进一步分析[SuperKernel 与 EarlyStart](../advanced/superkernel.md)适用的任务组合。
