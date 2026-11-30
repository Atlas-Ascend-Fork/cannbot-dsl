<span id="与2201架构的主要差异"></span>

# 设备规格与架构对照

本节汇总NPU架构版本3510的设备规格、产品命名和跨代差异。设计算子时，应查询当前设备的可用核数以及编译目标的片上存储容量。

## 核数、容量与带宽

昇腾950系列中的Cube Core（矩阵计算核）负责矩阵运算，Vector Core（矢量计算核）负责矢量运算。同一型号有多种硬件配置。下表列出芯片规格，设备内存用于存放算子输入、输出及工作空间。

| 芯片 | Cube Core数量 | Vector Core数量 | 设备内存容量 |
| --- | --- | --- | --- |
| 昇腾950PR | 32或28 | 64或56 | 128或112 GB |
| 昇腾950DT | 36、32或28 | 72、64或56 | 144或96 GB |

例如，Atlas 350加速卡采用950PR，配备112 GB HBM，内存带宽为1.4 TB/s。同系列950PR还有1.6 TB/s档位，950DT的内存带宽为4 TB/s。规格来源见[《昇腾950 NPU架构白皮书》表3-1](https://public-download.obs.cn-east-2.myhuaweicloud.com/ascend/%E6%98%87%E8%85%BE950%20NPU%E6%9E%B6%E6%9E%84%E7%99%BD%E7%9A%AE%E4%B9%A6.pdf#page=13)和[Atlas 350加速卡技术规格](https://www.hiascend.com/zh/hardware/accelerator-card)。

设备内存容量之外，还需考虑每个计算核的片上存储容量。例如，单个Vector核的UB容量会限制一次处理的数据块大小。设计算子时可在Host上[查询可用核数和片上存储容量](../programming/model/tiling.md#按目标设备选择配置)。

<span id="hardware-model-s5"></span>

## NPU架构版本对照

以下为2201与3510的资源与编程接口对照，不能直接作为其他架构的适配结论：

| 项 | 2201（A2 / A3） | 3510（950PR / 950DT） |
| --- | --- | --- |
| UB | 192 KB | **256 KiB**（每AIV的物理容量；容量查询见[设备规格](./hardware-specifications.md)） |
| L0C | 128 KB | **256 KB** |
| 矢量编程模式 | 仅SIMD | **SIMD + SIMT混合或纯SIMT**（`vf(mode=...)`；混合编程以SIMD为主） |
| BiasTable | 1 KB | **4 KB** |
| Fixpipe Buffer | 2 KB | **4 KB** |
| L1 / L0A / L0B | 512 KB / 64 KB / 64 KB | 不变 |
| L0A分形 | `FRACTAL_ZZ` | **`FRACTAL_NZ`**（省掉L1→L0A的一次格式转换） |
| 矢量操作数来源 | UB（MemBase） | **寄存器（RegBase）** |
| `L1 → GM` 通路 | 支持 | **取消**（需经单位矩阵MMAD落L0C再从Fixpipe出） |
| `GM → L0A/L0B` | 支持 | **取消**（必须经L1两跳） |
| `UB → L1` / `L1 → UB` / `L0C → UB` | 不支持 | **新增** |
| NDDMA（GM→UB多维重排） | 无 | **新增** |
| 4:2结构化稀疏 | 支持 | **取消** |
| int4矩阵乘 | 支持 | **取消**（需先 `cast` 成int8） |
| 核间同步模式 | 0 / 1 / 2 | **新增模式4**（AIC与单个AIV） |
| AIC↔AIV标量交接 | 经GM | **SSBuffer** |
| 低精度格式 | — | **新增HiF8 / MXFP8 / MXFP4 / FP8** |
| UB bank组织 | 16组 × 3 bank × 4 KB | **8组 × 2 bank × 16 KB** |


<span id="appendix-s3"></span>

### 产品与架构命名

芯片型号、加速卡产品和编译目标分别描述不同对象：

| 类别 | 产品名称或架构标识 |
| --- | --- |
| 芯片（Prefill / 推荐场景） | **Ascend 950PR** |
| 芯片（Decode / 训练场景） | **Ascend 950DT** |
| 950PR的加速卡形态 | **Atlas 350加速卡** |
| NPU架构版本 | **3510**（`__NPU_ARCH__ == 3510`） |
| 编译目标 | **`dav-3510`** |
| 上一代对应关系 | `dav-2201` ↔ Atlas A2 / A3（910B / 910C级） |
| 超节点 | Atlas 950 SuperPoD |

查询方式：

```python
info = cbd.get_platform_info()
info.npu_arch          # "dav-3510"
info.soc_version       # 完整 SoC 版本
info.cube_core_num     # 当前执行流可用的 Cube 核数
info.vector_core_num   # 当前执行流可用的 Vector 核数
info.ai_cpu_num        # AI CPU 数
```

::: warning 注意
**按可用核数分配任务**

设置执行流配额后，`get_platform_info()` 返回硬件核数与当前流配额中的较小值。例如，设备有 28 个 Cube 核，当前流限用 14 个时，`cube_core_num` 为 14。
:::


<span id="hardware-model-s3"></span>

## 3510存储资源与容量

下表按存储资源列出3510架构的容量和用途。

| 层级 | `MemLoc` | 容量 | 位置 | 典型用途 | 默认格式 |
| --- | --- | --- | --- | --- | --- |
| GM | — | 随产品配置而异，见上表 | 片外全局内存 | Kernel的输入输出、workspace | ND |
| L2 Cache | — | 最大128 MB | 多核共享缓存 | 缓存 GM 数据；支持的搬运路径可通过 `copy_options` 的 `l2_cache_ctl` 参数设置缓存策略 | — |
| UB | `MemLoc.UB` | 256 KiB / AIV | AI Core内，Vector使用 | 矢量计算的数据暂存 | ND |
| L1 | `MemLoc.L1` | **512 KB / AIC** | AI Core内，Cube数据通路 | 缓存矩阵计算输入 | NZ |
| L0A | `MemLoc.L0A` | 64 KB | Cube左输入端 | 矩阵乘的左矩阵 | NZ |
| L0B | `MemLoc.L0B` | 64 KB | Cube右输入端 | 矩阵乘的右矩阵 | NZ |
| L0C | `MemLoc.L0C` | 256 KB | Cube输出端 | 矩阵计算结果与累加初值 | NZ |
| BIAS | `MemLoc.BIAS` | 4 KB | Cube专用 | Bias（偏置）数据，只接受32位元素 | ND |
| FBUF | `MemLoc.FBUF` | 4 KiB | Fixpipe 数据通路 | 存放按输出通道使用的量化参数 | ND |
| FBUF_ACT | `MemLoc.FBUF_ACT` | 2 KiB | Fixpipe 数据通路 | 存放激活系数，例如 `negative_scale` 为各输出通道指定的负值缩放系数 | ND |
| SSBUF | `MemLoc.SSBUF` | **3 KB（Mix）/ 1 KB（纯核）** | Scalar共享Buffer | AIC与AIV之间交换少量标量 | ND |

Buffer支持的存储位置和参数见[Buffer](../../api/data-structures/storage/buffer/overview.md)。RingBuffer支持UB、L1、L0A、L0B、L0C和BIAS。

::: info 每个核的片上存储容量
3510中，UB容量按每个Vector核计算，L1容量按每个Cube核计算。使用256KiB的单Vector核UB物理容量规划数据时，不能将两个Vector核的UB容量合并为一块可连续分配空间。
:::

::: info 说明
3510架构中，每个AIV的UB物理容量为262144字节（256 KiB），`get_mem_size("ub")`返回253952字节（248 KiB），可用于估算分块所需的存储容量。

| 容量 | 字节数 | 用途 |
| --- | --- | --- |
| UB物理容量 | 262144 | 描述硬件地址空间 |
| `get_mem_size("ub")`返回值 | 253952 | 作为该编译目标的分块预算参考 |

接口返回值不表示本次任务分配后剩余的空间。

用户缓冲区、SIMT资源以及诊断功能所需的预留空间，应根据实际配置共同核算。示例见[核内分块与存储容量](../programming/model/tiling-capacity.md)。
:::

::: warning 注意
**SIMT缓存与共享空间占用UB**

`vf(mode="simt")` 下会从UB划出一段作为SIMT Data Cache，`get_mem_size("ub")`返回目标架构的静态容量，不按当前SIMT配置扣除缓存等使用量。混合编程应计入这些资源与用户缓冲区的合计占用，不能把216 KiB当作所有配置的固定可用值。

SIMT的寄存器资源由线程块中的线程共同使用，配置时需考虑线程数和每线程的临时值数量。资源占用说明见[线程数与资源占用](../programming/model/simt-architecture.md#线程数与资源占用)。
:::

::: tip 提示
片上Buffer容量在Host侧用 [`get_mem_size`](../../api/compilation/host/platform/get-mem-size.md) 查询，参数取 `"ub"`、`"l1"`、`"l0a"`、`"l0b"`、`"l0c"`、`"bt"`（BiasTable）、`"fb0"`（Fixpipe Buffer），大小写不敏感，返回字节数。例如，`get_mem_size("ub")` 返回编译目标的 UB 容量。GM 容量请查阅设备的产品规格。

`get_mem_size`不接受L2或SSBUF查询。不要将未提供的查询类型当作返回0处理。

SSBUF的容量及访问要求按核型和目标架构选择，具体说明见对应存储接口。

dav-3510上的典型返回值：

| 查询参数 | 字节数 | 容量 |
| --- | --- | --- |
| `"ub"` | 253952 | 248 KiB |
| `"l1"` | 524288 | 512 KB |
| `"l0a"` / `"l0b"` | 65536 | 64 KB |
| `"l0c"` | 262144 | 256 KB |
| `"bt"` / `"fb0"` | 4096 | 4 KB |

```python
from cannbotdsl import get_mem_size

L1_SIZE = get_mem_size("l1")
L0A_SIZE = get_mem_size("l0a")
L0C_SIZE = get_mem_size("l0c")
```
:::
