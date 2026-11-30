# 融合算子设计

<span id="融合算子开发"></span>

融合算子将多个计算步骤组织在同一个Kernel或一组协作Kernel中，减少任务启动和中间数据搬运开销。开发时，需要先明确各阶段的计算，再确定数据分块、存储与执行依赖。

<span id="fusion-design-s0"></span>
<span id="fusion-design-s1"></span>

::: info 说明
本节讨论如何在源码中组织计算阶段、存储和依赖。多个已编译Kernel参与二进制融合的配置方法，在[SuperKernel与EarlyStart](./superkernel.md)中介绍。
:::

## 划分计算阶段

<figure class="guide-diagram guide-diagram--asc" tabindex="0" aria-label="根据计算类型、存储容量与阶段间依赖设计融合算子">

![根据计算类型、存储容量与阶段间依赖设计融合算子。](../../figures/fusion-design-stages.svg)

<figcaption>融合算子的阶段设计</figcaption>
</figure>

<span id="fusion-design-s2"></span>

以输入变换、量化和两次矩阵乘组成的融合计算为例，可以按下表划分阶段：

| 阶段 | 计算 | 主要执行资源 |
| --- | --- | --- |
| 输入变换 | 对输入执行旋转位置编码（RoPE） | Vector |
| 输入量化 | 生成低精度数据及缩放因子 | Vector |
| 第一次矩阵乘 | 使用量化输入和权重计算中间结果 | Cube |
| 中间结果量化 | 将第一次矩阵乘的结果转换为下一阶段的输入 | Vector |
| 第二次矩阵乘 | 计算最终输出 | Cube |

矩阵乘通常使用Cube，逐元素与归约通常使用Vector；具体实现还需结合数据规模和性能验证。公共的DSL计算可拆成`@jit`辅助函数，使Kernel入口清楚表达阶段顺序。

## 确定中间结果的存储

<span id="fusion-design-s4"></span>
<span id="第三步-阶段间数据传递"></span>

阶段划分后，应记录每个中间结果的形状、类型、存储位置、写入者和读取者。

| 存储方式 | 适合的场景 | 主要考虑 |
| --- | --- | --- |
| 寄存器 | 一组连续的矢量计算 | 寄存器占用及接口支持 |
| 片上Buffer、RingBuffer | 数据块复用，Cube与Vector之间传递数据 | 容量、格式、分区和复用顺序 |
| GM工作空间 | 多核共享中间结果，或前后阶段采用不同的任务分配 | 读写开销、容量和核间同步 |

::: info 融合与中间存储
同一个Kernel可将当前分块的中间结果保存在片上缓冲区，将跨阶段使用的大块中间数据写入GM工作空间。存储方式由数据规模、分块和计算依赖共同决定。
:::

## 处理超过片上容量的数据

<span id="fusion-design-s3"></span>
<span id="第二步-中间结果分块"></span>

完整中间矩阵超过片上容量时，应根据算法选择分块计算方法。

### 两次遍历

归一化需要先取得整行统计量时，可以先遍历各块计算统计量，再次遍历计算输出。以下为RMSNorm的两次遍历过程：

<figure class="guide-diagram guide-diagram--asc" tabindex="0" aria-label="第一次遍历计算统计量，第二次遍历计算归一化输出">

![第一次遍历计算统计量，第二次遍历计算归一化输出。](../../figures/two-pass-normalization.svg)

<figcaption>两次遍历完成归一化</figcaption>
</figure>

两次遍历会增加输入读取量，选择时需比较额外搬运与存储节省的收益。

### 在线归约

标准Attention的计算为：

$$
O=\operatorname{softmax}\left(QK^{\mathrm T}/\sqrt d\right)V.
$$

| 阶段 | 计算 | 主要执行资源 |
| --- | --- | --- |
| QK | 矩阵乘，得到注意力分数 | Cube |
| Softmax | 最大值、指数、求和与归一化 | Vector |
| PV | 归一化结果与V相乘 | Cube |

FlashAttention沿KV方向分块计算Softmax，逐块更新行最大值、指数和以及累加输出。当新块的最大值增大时，需要修正之前的累积结果。

设上一块之后的行最大值、指数和和累加输出为$m_{i-1}$、$\ell_{i-1}$和$O_{i-1}$，当前分数块为$\widetilde S_i$，则：

$$
m_i=\max(m_{i-1},\max\widetilde S_i),\qquad \alpha=e^{m_{i-1}-m_i},
$$

$$
\ell_i=\alpha\ell_{i-1}+\sum e^{\widetilde S_i-m_i},\qquad
O_i=\alpha O_{i-1}+e^{\widetilde S_i-m_i}V_i.
$$

所有块处理完后，使用$O_i/\ell_i$得到归一化输出。这样无需保存完整分数矩阵，但仍需为每行统计量和输出累加值分配存储；其占用随行数和输出维度变化。需要跨迭代保留的状态可放在Buffer中。

### 状态递推

线性注意力等算法需要在数据块之间传递状态矩阵。后一块读取前一块更新的状态：

<figure class="guide-diagram guide-diagram--asc" tabindex="0" aria-label="各数据块依次读取并更新状态矩阵">

![各数据块依次读取并更新状态矩阵。](../../figures/recurrent-state.svg)

<figcaption>按数据块传递状态</figcaption>
</figure>

状态占用应按矩阵形状与元素类型计算。存在顺序依赖的数据块不能任意并行，通常需要从批次、Head或其他独立维度取得并行度，并处理最后一个不足整块的数据范围。

## 建立依赖并安排复用

使用自动管理的Buffer、RingBuffer时，框架根据受支持的实际Tensor访问处理依赖。多个核通过普通GM工作空间传递数据时，写入核完成数据写入后需通知读取核，读取核等待通知后再使用数据；手工划分并重复使用同一存储区域时，还需确认上一阶段已完成对该区域的访问。

框架生成必要的同步不等于自动选择最优流水。开发者仍需确定预取顺序、缓冲区深度及阶段之间传递的数据块大小，见[片上存储复用与流水](./onchip-memory.md)。

## 选择任务分配方式

<span id="fusion-design-s5"></span>
<span id="fusion-design-s6"></span>

先根据计算块数量与可用核数分配任务。数据块不能均衡分配时，可调整切分方向或任务次序；适合分割K维的矩阵计算可考虑Stream-K，并处理部分和的合并。

任务范围取决于设备上的变长序列或稀疏索引时，可由AI CPU先计算任务参数，再交给AI Core使用。是否单独执行这一步，需要比较元数据计算、任务提交和重复计算的开销。

## 验证精度与性能

量化、类型转换及累加顺序都是计算语义的一部分。需要明确每个阶段的输入、输出和累加类型，以及缩放因子的对应关系；融合后仍应遵守参考计算的精度要求。

精度测试应覆盖尾块、不同任务数量及存储格式。性能测试需预热编译结果，区分设备执行时间与包含内存分配、Python调用等开销的端到端时间。

<span id="fusion-design-s7"></span>

## 选择参考案例

| 开发问题 | 参考案例 |
| --- | --- |
| 逐块更新Attention的统计量与输出 | [FlashAttention样例](../../../../../samples/attention/flash_attn/README.md) |
| 跨块状态递推 | [FlashKDA样例](../../../../../samples/attention/flash_kda/flash_kda_staged.py) |
| 融合Vector计算与归一化 | [融合RMSNorm样例](../../../../../samples/vector/block_attn_res_update_rms_norm/block_attn_res_update_rms_norm.py) |
| 矩阵多核切分与部分和合并 | [性能优化中的Stream-K](../debugging/performance.md#stream-k-解决长尾) |

<span id="fusion-design-s8"></span>
<span id="fusion-design-s9"></span>

设计与验证可按以下次序进行：明确数学表达式与各阶段形状，选择计算方式，计算存储占用，确定任务分配与数据依赖，然后验证精度并分析性能。
