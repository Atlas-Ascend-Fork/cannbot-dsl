# CANNBot-DSL

简体中文 | [English](./README_en.md)

> 基于 CANNBot-DSL 的 Huawei Ascend NPU 复杂算子样例集合，配套完整的文档站与精度测试。

[📖 学习路径](docs/zh/guide/overview.md#学习路径) · [💻 环境准备](docs/zh/guide/getting-started/environment.md) · [⚡️ 快速入门](docs/zh/guide/getting-started/quick-start/README.md) · [📘 编程模型](docs/zh/guide/programming/model/README.md) · [📦 算子样例](samples/README.md) · [📚 API 参考](docs/zh/api/index.md) · [📂 目录结构](#目录结构) · [🔥 更新日志](CHANGELOG.md) · [📜 许可证](LICENSE)

---

## 🔥最新动态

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

## 📌概述

CANNBot-DSL 是一门基于 Python 的领域专用语言，用于开发和优化昇腾 NPU 算子。开发者通过 `@cbd.kernel` 定义在设备上执行的核函数，通过 `@cbd.host` 组织核函数的调用。

- **SIMD 编程**：划分数据块，安排片上存储和数据搬运，使用矢量或矩阵指令完成计算。使用 `Buffer` 或 `RingBuffer` 时，框架默认根据片上缓冲区的读写关系自动插入同步。
- **SIMT 编程**：为多个线程编写同一份核函数。每个线程根据自己的编号确定要处理的数据，适用于按索引访问数据、按元素选择计算分支等场景。
- **编译与运行**：可以在调用时按需编译并复用编译结果，也可以提前编译，在部署环境加载执行。

CANNBot 是 [CANN](https://hiascend.com/software/cann) 社区的 Infra 智能体层，用 Agent 完成 AscendC/PyPTO/TileLang/Triton 等各类语言的算子开发、模型迁移与推理优化，并延伸至图模式、Runtime 等更多 CANN 开发场景。

本仓（cannbot-dsl）是其 DSL 仓，提供 Agent 亲和的编程范式；仓群还包括 [cannbot](https://gitcode.com/cann/cannbot)、[cannbot-skills](https://gitcode.com/cann/cannbot-skills)、[cannbot-knowledge](https://gitcode.com/cann/cannbot-knowledge)、[cann-bench](https://gitcode.com/cann/cann-bench)、[cannbot-sentry](https://gitcode.com/cann/cannbot-sentry) 等仓库，结构如下。

![CANNBot 仓群结构](docs/project/public/cannbot-repo-map.png)

## 💻软硬件配套说明

本仓库的算子样例面向 Ascend 950PR&950DT系列产品，支持 `x86_64` 和 `aarch64` 架构的 Linux 环境。

## ⚡️快速入门

若您希望快速体验CANNBot-DSL的使用和开发过程，请访问如下文档获取简易教程。

- [环境部署](docs/zh/build/prepare_environment.md)：介绍项目基础环境的搭建，包括软件包和第三方依赖的获取、安装及验证。
- 样例运行：算子开发示例请参考[矢量加法快速入门（SIMD）](docs/zh/guide/getting-started/add-simd.md)和[Gather算子快速入门（SIMT）](docs/zh/guide/getting-started/gather-simt.md)。

## 📚文档导航

完整的开发流程见 [CANNBot-DSL 算子开发](docs/zh/guide/README.md)。下表按开发任务列出常用文档。

| 内容 | 说明 | 入口 |
| :--- | :--- | :--- |
| 编程模型 | 程序组织、数据搬运与存储管理、AI Core 和 AI CPU 编程 | [编程模型](docs/zh/guide/programming/model/README.md) |
| 编译与运行 | 参数规格、在线编译、离线部署与编译结果复用 | [编译与运行](docs/zh/guide/programming/compilation/README.md) |
| 调试与性能优化 | 功能调试、异常定位、性能测量与调优 | [调试与性能优化](docs/zh/guide/programming/debugging/README.md) |
| 高级编程 | 核间同步、混合编程、算子融合与入图 | [高级编程](docs/zh/guide/programming/advanced/README.md) |
| 算子实践 | 从任务划分、核函数实现到编译与调用 | [Attention 输出投影融合算子](docs/zh/guide/practice/attention-output-projection.md) |
| API 索引 | 完整的 API 文档清单 | [API 参考](docs/zh/api/README.md) |
| SIMD API | 数据结构、数据搬运、计算和设备执行 | [SIMD API](docs/zh/api/simd/index.md) |
| SIMT API | 线程、同步、运算、类型转换与访存 | [SIMT API](docs/zh/api/simt/index.md) |
| Utils API | 装饰器、语法糖、平台信息、编译发布和调试 | [Utils API](docs/zh/api/utils/index.md) |
| AI CPU API | AI CPU 核函数的参数、编译、验证和启动 | [AI CPU API](docs/zh/api/aicpu/index.md) |
| 算子样例 | 各样例目录下的 README：接口签名、数据类型约束与运行方式 | [samples/](samples/README.md) |
| 精度测试 | 与样例一一对应的 pytest 用例 | [test/](test/README.md) |
| 算子包构建 | 将 `samples/` 中的算子提前编译并打包为 wheel | [packaging/README.md](packaging/README.md) |
| 发布说明 | 框架版本、安装和升级说明 | [Release Notes](docs/zh/release-notes.md) |
| 更新日志 | 算子与网络变更 | [CHANGELOG.md](CHANGELOG.md) |

## 目录结构

关键目录如下。

```text
cannbot-dsl/
├── docs/          # 文档站源码（VitePress）
├── samples/       # 按 attention、matmul、vector、mc2 分类的算子样例
├── test/          # 按相同类别组织的测试代码
├── figures/       # 样例 README 使用的性能对比图
├── catalog/       # CI 算子身份、路径与测试路由清单
├── packaging/     # 算子分组、离线编译与 wheel 打包
│   ├── net/       # 网络算子分组清单
│   └── native/    # 离线编译与打包入口
└── scripts/       # CI 与合规检查脚本
```

## 📝相关信息

- [更新日志](CHANGELOG.md)
- [文档贡献指南](CONTRIBUTION_DOC.md)
- [许可证](LICENSE)：CANN Open Software License Agreement Version 2.0

---

欢迎通过 Issue 与合并请求参与项目建设。问题反馈与交流请使用 [GitCode 仓库](https://gitcode.com/cann/cannbot-dsl)的 Issues 与 Discussions。
