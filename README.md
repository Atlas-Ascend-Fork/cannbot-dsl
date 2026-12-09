# CANNBot-DSL

> 基于 CANNBot-DSL 的 Huawei Ascend NPU 复杂算子样例集合，配套完整的文档站与精度测试。

[📖 概述](docs/zh/guide/overview.md) · [💻 软硬件配套](docs/zh/guide/getting-started/environment.md) · [⚡️ 快速上手](docs/zh/install/source-build.md) · [📦 算子列表](samples/) · [📚 文档导航](docs/zh/api/README.md) · [📂 目录结构](#目录结构) · [🔥 更新日志](CHANGELOG.md) · [📜 许可证](LICENSE)


---

## 🔥 最新动态

> **2026-12-04**
>
> - **📦 发布 CANNBot-DSL 0.8.5 wheel 包**：提供 Linux x86_64 和 aarch64 的 CPython 3.9～3.14 安装包，详见[0.8.5 发布说明](docs/zh/release-notes/0.8.5.md)。
>
> **2026-11-05**
>
> - **✅ 支持 Kimi K3 / K3.1**：本仓算子集已覆盖相关算子，包括 [`block_attn_res_update_rms_norm`](samples/vector/block_attn_res_update_rms_norm)、[`flash_kda`](samples/attention/flash_kda)、[`flash_kda_cp_preprocess`](samples/attention/flash_kda_cp_preprocess)、[`flash_kda_cp_main`](samples/attention/flash_kda_cp_main)、[`fused_recurrent_kda`](samples/attention/fused_recurrent_kda_snapshot)、[`fused_recurrent_kda_replayssm`](samples/attention/fused_recurrent_kda_replayssm)、[`mega_recurrent_kda`](samples/attention/mega_recurrent_kda)、[`mega_recurrent_kda_replayssm`](samples/attention/mega_recurrent_kda_replayssm)、[`commit_recurrent_kda_replayssm`](samples/attention/commit_recurrent_kda_replayssm)、[`mla_prolog_bf16`](samples/attention/mla_prolog_v4)、[`quant_mla_prolog`](samples/attention/quant_mla_prolog)。

> **2026-10-30**
>
> - **📦 发布 CANNBot-DSL 0.8.0 wheel 包**：可直接通过 pip 安装 `cannbot-dsl==0.8.0`。
>
> **2026-09-30**
>
> - **DeepSeek V4.1 相关算子**：本仓提供以下算子： [`indexer_prologue_qw`](samples/attention/indexer_prologue_qw)、[`indexer_prologue_k`](samples/attention/indexer_prologue_k)、[`attn_epilogue`](samples/attention/attn_epilogue)、[`quant_lightning_indexer`](samples/attention/quant_lightning_indexer)、[`quant_sparse_lightning_indexer`](samples/attention/quant_sparse_lightning_indexer)、[`mixed_quant_sparse_flash_mla`](samples/attention/mixed_quant_sparse_flash_mla)。
>

## 📌 概述

CANNBot 是 [CANN](https://hiascend.com/software/cann) 社区的 Infra 智能体层，用 Agent 完成 AscendC/PyPTO/TileLang/Triton 等各类语言的算子开发、模型迁移与推理优化，并延伸至图模式、Runtime 等更多 CANN 开发场景。

本仓（cannbot-dsl）是其 DSL 仓，提供 Agent 亲和的编程范式；仓群还包括 [cannbot](https://gitcode.com/cann/cannbot)、[cannbot-skills](https://gitcode.com/cann/cannbot-skills)、[cannbot-knowledge](https://gitcode.com/cann/cannbot-knowledge)、[cann-bench](https://gitcode.com/cann/cann-bench)、[cannbot-sentry](https://gitcode.com/cann/cannbot-sentry) 等仓库，结构如下。

![CANNBot 仓群结构](docs/project/public/cannbot-repo-map.png)

## 💻 软硬件配套说明

| 维度 | 支持的版本 |
| :--- | :--- |
| 昇腾产品 | Ascend 950PR / Ascend 950DT（NPU ARCH 3510），见[硬件兼容性查询](https://www.hiascend.com/hardware/compatibility) |
| CPU 架构 | x86_64 / aarch64 |
| 操作系统 | CANN 支持的 Linux 发行版，见[硬件兼容性查询](https://www.hiascend.com/hardware/compatibility) |
| Python | CPython 3.9～3.14（0.8.5 PyPI wheel 覆盖范围） |
| CANN | 9.2.0 及以后，见 [CANN 安装部署](https://www.hiascend.com/zh/cann/download?versionId=813&ids=d806%2Ch0501%2Ch0601%2Ch0703&currentTab=0) |
| CANNBot-DSL | 0.8.5 |

> CANN 软件包请以 [CANN 安装部署](https://www.hiascend.com/zh/cann/download?versionId=813&ids=d806%2Ch0501%2Ch0601%2Ch0703&currentTab=0)页面提供的产品和架构匹配版本为准。

> 运行依赖 PyTorch 的样例时，请先安装 CANN Toolkit，再在运行样例所用的 Python 环境中安装 PyTorch（`torch`）和 TorchNPU（`torch_npu`）。请按 CANN 和 Python 版本选择配套的安装包，见 [TorchNPU 安装指南](https://www.hiascend.com/developer/software/ai-frameworks/pytorch/download)。


## ⚡️ 快速上手

### 1. 安装 CANN

版本要求见[软硬件配套说明](docs/zh/guide/getting-started/environment.md)。CANN 软件包为 Linux 版本，分 `x86_64` 与 `aarch64` 两种架构。请从 [CANN 安装部署](https://www.hiascend.com/zh/cann/download?versionId=813&ids=d806%2Ch0501%2Ch0601%2Ch0703&currentTab=0)页面选择与目标产品和操作系统架构匹配的 Toolkit 和算子包。以下安装命令以 CANN 9.2.1 为例，框架支持的 SDK 基线见[0.8.5 发布说明](docs/zh/release-notes/0.8.5.md)。

`${install_path}` 为安装路径，默认 `/usr/local/Ascend`：

```bash
bash ./Ascend-cann_9.2.1_linux-x86_64.run --install --force --install-path=${install_path}
bash ./Ascend-cann-950-ops_9.2.1_linux-x86_64.run --install --force --install-path=${install_path}

source ${install_path}/ascend-toolkit/set_env.sh
```

### 2. 安装 CANNBot-DSL

CANNBot-DSL 0.8.5 已发布到 PyPI。发行包名为 `cannbot-dsl`，导入名为 `cannbotdsl`：

```bash
python -m pip install cannbot-dsl==0.8.5
```


安装完成后验证版本：

```bash
python -c 'import cannbotdsl; print(cannbotdsl.__version__)'
```

接下来可运行源码样例，或将已登记的算子编译为 Native wheel。按网络分组或单个算子构建的方法见 [Native 打包](packaging/README.md)。

### 3. 获取源码并运行算子

获取源码、运行Add样例和精度测试的方法见[源码构建](docs/zh/install/source-build.md)。

### 4. 编译、打包并安装 Native 算子包

需要提前编译并分发算子时，可将 `samples/` 中已登记的算子打包为 Native wheel。
支持按 `k3`、`ds41` 网络分组、单个算子或全部已登记算子构建。

激活已安装 DSL、PyTorch 和 `torch_npu` 的 Python 环境后，在仓库根目录执行以下命令。示例 wheel 对应 Python 3.12、Linux x86_64，实际路径以构建输出的 `Wheel:` 为准。

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
python3 -m pip install 'setuptools>=70.1' wheel
python3 packaging/native/build.py --list
python3 packaging/native/build.py --group=k3
python3 -m pip install --force-reinstall --no-deps packaging/native/output/cannbot_dsl_ops_k3-0.3.0-cp312-cp312-linux_x86_64.whl
python3 -c 'import ops; print(ops.__file__)'
```

CANN 安装在其他位置时，使用实际的 `set_env.sh` 路径。构建 DS41 分组时，将命令改为 `--group=ds41`，wheel 文件名中的 `_k3` 对应改为 `_ds41`。
其他构建选项见 [Native 打包说明](packaging/README.md)，预编译配置覆盖与运行时验证见 [AOT 与 Native 算子包](docs/zh/guide/programming/compilation/aot-packaging.md)。


## 📦 算子列表

本仓算子持续合入中，当前已开源算子如下：

| 样例 | 接口 | 说明 |
| :--- | :--- | :--- |
| [matmul/matmul](samples/matmul/matmul) | `matmul()` | A16W16 矩阵乘，`C[M,N] = A[M,K] × B[N,K]^T` |
| [matmul/matmul](samples/matmul/matmul) | `matmul_streamk()` | 同目录的 Stream-K（DPSK）实现，DP + SK 混合调度，适合小 M/N、大 K |
| [matmul/batch_matmul](samples/matmul/batch_matmul) | `batch_matmul()` | 批量矩阵乘，batch 维右对齐广播，支持 rank 2~6 |
| [matmul/fused_matmul](samples/matmul/fused_matmul) | `fused_matmul()` | 矩阵乘融合逐列 Add / Mul 和 GELU / ReLU，支持 FP16 / BF16 输入及 FP32 输出 |
| [matmul/fused_linear_cross_entropy](samples/matmul/fused_linear_cross_entropy) | `fused_linear_ce_forward()`、`fused_linear_ce_backward()` | BF16 线性投影融合交叉熵；前向输出 FP32 loss/LSE，反向重算投影输出 BF16 dlogits |
| [matmul/dual_level_quant_matmul](samples/matmul/dual_level_quant_matmul) | `npu_dual_level_quant_matmul()` | MXFP4 双层 Scale 矩阵乘，使用 NZ 权重，支持 FP16 / BF16 输出和 Bias |
| [matmul/quant_matmul](samples/matmul/quant_matmul) | `npu_quant_matmul()` | MXFP8 / MXFP4 全量化矩阵乘（`quant_batch_matmul_mx.py`） |
| [matmul/quant_matmul](samples/matmul/quant_matmul) | `npu_quant_matmul()` | per-tensor（TT）量化矩阵乘，支持 HiFloat8 / INT8 / FP8（`quant_batch_matmul_hif8_tt.py`） |
| [matmul/quant_matmul](samples/matmul/quant_matmul) | `matmul_mix_quant()` | MXA8W4：MXFP8 激活 × MXFP4 权重（`quant_batch_matmul_mxa8w4.py`） |
| [matmul/quant_matmul](samples/matmul/quant_matmul) | `quant_batch_matmul_inplace_add()` | MX 全量化矩阵乘原地累加（`y += dequant_mm(x1, x2)`），输出恒 FP32（`quant_batch_matmul_inplace_add.py`） |
| [matmul/weight_quant_batchmatmul](samples/matmul/weight_quant_batchmatmul) | `npu_weight_quant_batchmatmul()` | A16W4 权重量化矩阵乘：FP16 激活 × MXFP4 权重（E2M1 + E8M0 per-32-group scale），WeightNZ 布局 |
| [grouped_matmul](samples/matmul/grouped_matmul) | `group_matmul()` | 分组矩阵乘，支持 M 轴 / K 轴分组 |
| [matmul/grouped_matmul_finalize_routing](samples/matmul/grouped_matmul_finalize_routing) | `grouped_matmul_finalize_routing()` | MXFP8 分组矩阵乘 + MoE 路由终化融合（logit 加权 + rowIndex scatter-add + 共享专家） |
| [matmul/transpose_batch_matmul](samples/matmul/transpose_batch_matmul) | `transpose_batch_mat_mul()` | 批矩阵乘 + 输出转置（permY=[1,0,2]，零拷贝落地），支持 ND/WeightNZ 权重、perm 交换、bsf>1 输出合并与 FP16/BF16/FP32/HF32 模式 |
| [flash_attn](samples/attention/flash_attn) | `flash_attn()`、`flash_attn_metadata()` | Flash Attention，支持 GQA、变长序列和分页 KV cache |
| [flash_attn_fp8_fullquant](samples/attention/flash_attn_fp8_fullquant) | `flash_attn_fp8_fullquant()` | FP8 全量化 Attention，支持 GQA、变长序列和分页 KV cache |
| [flash_attn_hif8_fullquant](samples/attention/flash_attn_hif8_fullquant) | `npu_flash_atten_hif8_fullquant()` | HIF8 原生全量化 Attention，支持 GQA、变长序列、BNSD/BSND/TND、causal、Flash Decode 与可选 FP32 LSE |
| [flash_attn_mxfp8_fullquant](samples/attention/flash_attn_mxfp8_fullquant) | `npu_flash_atten_mxfp8_fullquant()` | MXFP8 全量化 GQA Flash Attention，支持 Prefill、Decode 和分页 KV cache |
| [flash_mla_fullquant](samples/attention/flash_mla_fullquant) | `flash_mla_fullquant_fp8()` / `flash_mla_fullquant_hif8()` | FP8 E4M3 / HIF8 全量化 MLA decode，支持分页 KV cache、causal、Flash Decode 与可选 LSE |
| [flash_mla_with_kvcache](samples/attention/flash_mla_with_kvcache) | `flash_mla_with_kvcache()`、`flash_mla_with_kvcache_metadata()` | Flash MLA 推理，Query 为 TND、KV 为分页 cache |
| [qwen_sparse_attn](samples/attention/qwen_sparse_attn) | `qwen_sparse_attn()` | 固定 `block_size=128` 的分块稀疏注意力，含 AICPU metadata 规划 |
| [quant_block_sparse_attn](samples/attention/quant_block_sparse_attn) | `quant_block_sparse_attn()`、`quant_block_sparse_attn_metadata()` | FP8 量化块稀疏注意力，面向分页 prefill |
| [mixed_quant_sparse_flash_mla](samples/attention/mixed_quant_sparse_flash_mla) | `mixed_quant_sparse_flash_mla()` | 混合量化稀疏 MLA：BF16 Q + FP8 原始 KV + 可选 FP4 压缩 KV |
| [mixed_quant_sparse_flash_mla_metadata](samples/attention/mixed_quant_sparse_flash_mla/mixed_quant_sparse_flash_mla_metadata.py) | `mixed_quant_sparse_flash_mla_metadata()` | MQSMLA 的 AICPU 分核调度，输出整行 / FlashDecode 分片计划 |
| [flash_kda](samples/attention/flash_kda) | `flash_kda()`、`flash_kda_metadata()` | Kimi Delta Attention prefill 融合算子，含 AICPU 调度 metadata |
| [fused_recurrent_kda_replayssm](samples/attention/fused_recurrent_kda_replayssm) | `fused_recurrent_kda_replayssm()` | 独立 ReplaySSM verify，读取 FP32 checkpoint，写出 FP16 U/K 和 FP32 decay；支持 BSND/BNSD/TND 和 8/24/28/32 控核 |
| [attn_epilogue](samples/attention/attn_epilogue) | `attn_epilogue()` | Attention 输出投影：inverse RoPE、两次 MXFP8 激活量化与 WoA/WoB 两级矩阵乘；BF16 输入/输出，E4M3FN 权重与 E8M0 scale |
| [mega_mla](samples/attention/mega_mla) | `mega_mla()` | DeepSeek V4.1 投影、RMSNorm、RoPE、双路 KV Cache 与稀疏 Attention 融合 |
| [indexer_prologue_qw](samples/attention/indexer_prologue_qw) | `indexer_prologue_qw()` | MXFP8 Q GEMM、尾部 RoPE、MXFP4 量化，以及 BF16 W GEMM |
| [indexer_prologue_k](samples/attention/indexer_prologue_k) | `indexer_prologue_k()` | Indexer K 路前处理：BF16 投影、RMSNorm、RoPE、MXFP4 量化与分页 cache 写入 |
| [mega_full_index](samples/attention/mega_full_index) | `mega_full_index()` | DeepSeek V4.1 第 20 层融合：Indexer Prologue QW/K 前处理与 Quant Lightning Indexer 单 kernel 启动，输出 Top-512 token 索引与候选块 |
| [mega_reindex](samples/attention/mega_reindex) | `mega_reindex()` | DeepSeek V4.1 L24/L28/L32/L36 候选消费层 Indexer：融合量化、投影、RMSNorm、RoPE、候选打分与 TopK，支持 TND 与 PA 分页 KV 两种 K 布局 |
| [qsa_indexer](samples/attention/qsa_indexer) | `qsa_indexer()`、`qsa_indexer_metadata()` | 压缩 Key 稀疏索引，选高分压缩块并展开为 token 索引 |
| [stem_indexer](samples/attention/stem_indexer) | `stem_indexer()`、`stem_indexer_metadata()` | 块级特征打分 + 动态 TopK 选择 Key Block |
| [quant_lightning_indexer](samples/attention/quant_lightning_indexer) | `quant_lightning_indexer()` | MXFP4 Lightning Indexer（QLI），遍历上下文选 TopK token |
| [quant_lightning_indexer_metadata](samples/attention/quant_lightning_indexer_metadata) | `quant_lightning_indexer_metadata()` | QLI 配套的 AICPU 调度算子 |
| [quant_sparse_lightning_indexer](samples/attention/quant_sparse_lightning_indexer) | `quant_sparse_lightning_indexer()` | MXFP4 Sparse Lightning Indexer（QSLI），仅访问候选 Key 块 |
| [quant_sparse_lightning_indexer_metadata](samples/attention/quant_sparse_lightning_indexer_metadata) | `quant_sparse_lightning_indexer_metadata()` | QSLI 配套的 AICPU 调度算子 |
| [dynamic_mx_quant_sr](samples/vector/dynamic_mx_quant_sr/README.md) | `dynamic_mx_quant_sr()` | block32 MXFP8 随机舍入量化，FP32/BF16 → E4M3FN/E5M2；依赖 CANNBot-DSL 0.8.0，环境要求见样例文档 |
| [moonep](samples/mc2/moonep) | `prefetch_weight()` | 专家并行场景的跨卡权重预取 |
| [cross_entropy](samples/vector/cross_entropy) | `cross_entropy_forward()`、`cross_entropy_backward()` | 逐行 FP32 loss / LSE、显式 logits 反向与原地梯度写回 |
| [engram_gate](samples/vector/engram_gate) | `engram_gate()` | Engram 残差门：双路 RMS、加权点积与 signed-sqrt sigmoid 门控 |
| [fused_norm_rope_attn_rope_cast_fwd](samples/attention/fused_norm_rope_attn_rope_cast_fwd) | `fused_norm_rope_attn_rope_cast_fwd()` | Q RMSNorm、Q RoPE、Sparse Attention、O 共轭 RoPE 与 MXFP8 量化（含 SF 打包）的融合算子，其中 Q RMSNorm 为可选融合 |

## 📚 文档导航

接口文档的入口是 [API 参考](docs/zh/api/index.md)；算子样例、测试与仓库结构不另设站点页面，直接阅读仓内文件。

| 内容 | 说明 | 入口 |
| :--- | :--- | :--- |
| API 索引 | 完整的 API 文档清单 | [API 参考](docs/zh/api/README.md) |
| SIMD API | 数据结构、数据搬运、计算和设备执行 | [SIMD API](docs/zh/api/simd/index.md) |
| SIMT API | 线程、同步、运算、类型转换与访存 | [SIMT API](docs/zh/api/simt/index.md) |
| Utils API | 装饰器、语法糖、平台信息、编译发布和调试 | [Utils API](docs/zh/api/utils/index.md) |
| AI CPU API | AI CPU 核函数的参数、编译、验证和启动 | [AI CPU API](docs/zh/api/aicpu/index.md) |
| 算子样例 | 各样例目录下的 README：接口签名、数据类型约束与运行方式 | [samples/](samples/README.md) |
| 精度测试 | 与样例一一对应的 pytest 用例 | [test/](test/) |
| Native 打包 | 把 `samples/` 下的算子编译打包为 Native wheel | [packaging/README.md](packaging/README.md) |
| 发布说明 | 框架版本、安装和升级说明 | [Release Notes](docs/zh/release-notes.md) |
| 更新日志 | 算子与网络变更 | [CHANGELOG.md](CHANGELOG.md) |

## 目录结构

关键目录如下。

```bash
cannbot-dsl/
├── docs/          # 文档站源码（VitePress）
├── samples/       # 按 attention、matmul、vector、mc2、moe、spatial 分类的算子样例
├── test/          # 按相同类别组织的测试代码
├── figures/       # 样例 README 使用的性能对比图
├── catalog/       # CI 算子身份、路径与测试路由清单
├── packaging/     # 网络分组、Native 编译与 wheel 打包
│   ├── net/       # 网络算子分组清单
│   └── native/    # Native 编译与打包入口
└── scripts/       # CI 与合规检查脚本
```

## 📝 相关信息

- [更新日志](CHANGELOG.md)
- [文档贡献指南](CONTRIBUTION_DOC.md)
- [许可证](LICENSE)：CANN Open Software License Agreement Version 2.0

---

欢迎通过 Issue 与合并请求参与项目建设。问题反馈与交流请使用 [GitCode 仓库](https://gitcode.com/cann/cannbot-dsl)的 Issues 与 Discussions。
