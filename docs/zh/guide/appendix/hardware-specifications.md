# 设备规格

本节汇总Ascend 950PR&950DT系列产品的设备规格及编译目标。设计算子时，应查询当前设备的可用核数以及编译目标的片上存储容量。

## 核数、容量与带宽

Ascend 950PR&950DT系列产品中的Cube Core（矩阵计算核）负责矩阵运算，Vector Core（矢量计算核）负责矢量运算。同一型号有多种硬件配置。下表列出芯片规格，设备内存用于存放算子输入、输出及工作空间。

| 硬件规格 | Cube Core数量 | Vector Core数量 | 设备内存容量 |
| --- | --- | --- | --- |
| 按预填充配置的型号 | 32或28 | 64或56 | 128或112 GB |
| 按解码和训练配置的型号 | 36、32或28 | 72、64或56 | 144或96 GB |

带宽随硬件规格而异。规格来源见[产品架构白皮书表3-1](https://public-download.obs.cn-east-2.myhuaweicloud.com/ascend/%E6%98%87%E8%85%BE950%20NPU%E6%9E%B6%E6%9E%B4%E7%99%BD%E7%9A%AE%E4%B9%A6.pdf#page=13)。

设备内存容量之外，还需考虑每个计算核的片上存储容量。例如，单个Vector核的UB容量会限制一次处理的数据块大小。设计算子时可在Host上[查询可用核数和片上存储容量](../programming/model/tiling.md#选择启动核数)。

## 产品与编译目标

芯片型号、加速卡产品和编译目标分别描述不同对象：

| 类别 | 产品名称或架构标识 |
| --- | --- |
| 产品系列 | Ascend 950PR&950DT系列产品 |
| NPU架构版本 | **3510**（`__NPU_ARCH__ == 3510`） |
| 编译目标 | **`dav-3510`** |

查询方式：

```python
info = cbd.get_platform_info()
info.npu_arch          # "dav-3510"
info.soc_version       # 完整 SoC 版本
info.cube_core_num     # 当前执行流可用的 Cube 核数
info.vector_core_num   # 当前执行流可用的 Vector 核数
info.ai_cpu_num        # AI CPU 数
```

> [!CAUTION]注意
> **按可用核数分配任务**
>
> 设置执行流配额后，`get_platform_info()` 返回硬件核数与当前流配额中的较小值。例如，设备有 28 个 Cube 核，当前流限用 14 个时，`cube_core_num` 为 14。

## 片上存储资源与容量

下表按存储资源列出Ascend 950PR&950DT系列产品的容量和用途。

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

> [!NOTE]每个核的片上存储容量
> Ascend 950PR&950DT系列产品中，UB容量按每个Vector核计算，L1容量按每个Cube核计算。使用256KiB的单Vector核UB物理容量规划数据时，不能将两个Vector核的UB容量合并为一块可连续分配空间。

Ascend 950PR&950DT系列产品中，每个AIV的UB物理容量为262144字节（256 KiB），`get_mem_size("ub")`返回253952字节（248 KiB），可用于估算分块所需的存储容量。

| 容量 | 字节数 | 用途 |
| --- | --- | --- |
| UB物理容量 | 262144 | 描述硬件地址空间 |
| `get_mem_size("ub")`返回值 | 253952 | 作为该编译目标的分块预算参考 |

接口返回值不表示本次任务分配后剩余的空间。

用户缓冲区、SIMT资源以及诊断功能所需的预留空间，应根据实际配置共同核算。示例见[核内分块与存储容量](../programming/model/tiling-capacity.md)。

> [!CAUTION]注意
> **SIMT缓存与共享空间占用UB**
>
> `vf(mode="simt")` 下会从UB划出一段作为SIMT Data Cache，`get_mem_size("ub")`返回目标架构的静态容量，不按当前SIMT配置扣除缓存等使用量。混合编程应计入这些资源与用户缓冲区的合计占用，不能把216 KiB当作所有配置的固定可用值。
>
> SIMT的寄存器资源由线程块中的线程共同使用，配置时需考虑线程数和每线程的临时值数量。资源占用说明见[线程数与资源占用](../programming/model/simt-architecture.md#线程数与资源占用)。

### 提示

片上Buffer容量在Host侧用 [`get_mem_size`](../../api/compilation/host/platform/get-mem-size.md) 查询，参数取 `"ub"`、`"l1"`、`"l0a"`、`"l0b"`、`"l0c"`、`"bt"`（BiasTable）、`"fb0"`（Fixpipe Buffer），大小写不敏感，返回字节数。例如，`get_mem_size("ub")` 返回编译目标的 UB 容量。GM 容量请查阅设备的产品规格。

`get_mem_size`不接受L2或SSBUF查询。不要将未提供的查询类型当作返回0处理。

SSBUF的容量及访问要求按核型和目标架构选择，具体说明见对应存储接口。

该编译目标上的典型返回值：

| 查询参数 | 字节数 | 容量 |
| --- | --- | --- |
| `"ub"` | 253952 | 248 KiB |
| `"l1"` | 524288 | 512 KB |
| `"l0a"` / `"l0b"` | 65536 | 64 KB |
| `"l0c"` | 262144 | 256 KB |
| `"bt"` / `"fb0"` | 4096 | 4 KB |

```python
import cannbotdsl as cbd

L1_SIZE = cbd.get_mem_size("l1")
L0A_SIZE = cbd.get_mem_size("l0a")
L0C_SIZE = cbd.get_mem_size("l0c")
```
