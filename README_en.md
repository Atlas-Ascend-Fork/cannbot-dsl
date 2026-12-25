# CANNBot-DSL

English | [简体中文](./README.md)

> A collection of complex operator samples for the Huawei Ascend NPU based on CANNBot-DSL, with a complete documentation site and accuracy testing.

[📖 Learning Path](docs/zh/guide/overview.md#学习路径) · [💻 Environment Setup](docs/en/build/prepare_environment.md) · [⚡️ Quick Start](docs/zh/guide/getting-started/quick-start/README.md) · [📘 Programming Model](docs/zh/guide/programming/model/README.md) · [📦 Operator Samples](samples/README_en.md) · [📚 API Reference](docs/zh/api/index.md) · [📂 Directory Structure](#directory-structure) · [🔥 Changelog](CHANGELOG_en.md) · [📜 License](LICENSE)

---

## 🔥 What's New

> **2026-12-04**
>
> - **📦 CANNBot-DSL 0.8.5 wheel package released**: Provides CPython 3.9 to 3.14 installation packages for Linux x86_64 and aarch64. For details, see the [0.8.5 release notes](docs/en/release-notes/0.8.5.md).
>
> **2026-11-05**
>
> - **✅ Kimi K3 / K3.1 supported**: The operator set in this repository covers the related operators, including [`block_attn_res_update_rms_norm`](samples/vector/block_attn_res_update_rms_norm), [`flash_kda`](samples/attention/flash_kda), [`flash_kda_cp_preprocess`](samples/attention/flash_kda_cp_preprocess), [`flash_kda_cp_main`](samples/attention/flash_kda_cp_main), [`fused_recurrent_kda`](samples/attention/fused_recurrent_kda_snapshot), [`fused_recurrent_kda_replayssm`](samples/attention/fused_recurrent_kda_replayssm), [`mega_recurrent_kda`](samples/attention/mega_recurrent_kda), [`mega_recurrent_kda_replayssm`](samples/attention/mega_recurrent_kda_replayssm), [`commit_recurrent_kda_replayssm`](samples/attention/commit_recurrent_kda_replayssm), [`mla_prolog_bf16`](samples/attention/mla_prolog_v4), and [`quant_mla_prolog`](samples/attention/quant_mla_prolog).

> **2026-10-30**
>
> - **📦 CANNBot-DSL 0.8.0 wheel package released**: You can directly install `cannbot-dsl==0.8.0` with pip.
>
> **2026-09-30**
>
> - **DeepSeek V4.1 related operators**: This repository provides the following operators: [`indexer_prologue_qw`](samples/attention/indexer_prologue_qw), [`indexer_prologue_k`](samples/attention/indexer_prologue_k), [`attn_epilogue`](samples/attention/attn_epilogue), [`quant_lightning_indexer`](samples/attention/quant_lightning_indexer), [`quant_sparse_lightning_indexer`](samples/attention/quant_sparse_lightning_indexer), and [`mixed_quant_sparse_flash_mla`](samples/attention/mixed_quant_sparse_flash_mla).
>

## 📌 Overview

CANNBot-DSL is a Python-based domain-specific language for developing and optimizing Ascend NPU operators. You use `@cbd.kernel` to define kernels that run on the device and `@cbd.host` to organize kernel calls.

- **SIMD programming**: Partition data into blocks, arrange on-chip storage and data movement, and complete computation with vector or matrix instructions. When you use `Buffer` or `RingBuffer`, the framework inserts synchronization automatically based on the read/write relationships of on-chip buffers by default.
- **SIMT programming**: Write the same kernel for multiple threads. Each thread determines the data to process based on its own ID. This approach suits scenarios such as indexed data access and per-element computation branch selection.
- **Compilation and running**: You can compile on demand at call time and reuse compilation results, or compile in advance and load and execute the results in the deployment environment.

CANNBot is the Infra agent layer of the [CANN](https://hiascend.com/software/cann) community. It uses agents to complete operator development, model migration, and inference optimization in languages such as AscendC, PyPTO, TileLang, and Triton, and extends to more CANN development scenarios such as graph mode and Runtime.

This repository (cannbot-dsl) is its DSL repository and provides an Agent-friendly programming paradigm. The repository group also includes [cannbot](https://gitcode.com/cann/cannbot), [cannbot-skills](https://gitcode.com/cann/cannbot-skills), [cannbot-knowledge](https://gitcode.com/cann/cannbot-knowledge), [cann-bench](https://gitcode.com/cann/cann-bench), and [cannbot-sentry](https://gitcode.com/cann/cannbot-sentry). The structure is as follows.

![CANNBot repository group structure](docs/project/public/cannbot-repo-map.png)

## 💻 Software and Hardware Requirements

The operator samples in this repository target the Ascend 950PR&950DT products and support Linux environments on `x86_64` and `aarch64` architectures.

## ⚡️ Quick Start

Follow these guides to get started with CANNBot-DSL.

- [Environment Setup](docs/en/build/prepare_environment.md) explains how to obtain, install, and verify the required software packages and third-party dependencies.
- Running Samples: For operator development examples, see [Vector Addition (SIMD)](docs/zh/guide/getting-started/add-simd.md) and [Gather (SIMT)](docs/zh/guide/getting-started/gather-simt.md).

## 📚 Documentation Navigation

For the complete development workflow, see [CANNBot-DSL Operator Development](docs/en/guide/README.md). The following table lists common documents by development task.

| Topic | Description | Entry Point |
| :--- | :--- | :--- |
| Programming Model | Program organization, data movement and storage management, AI Core and AI CPU programming | [Programming Model](docs/zh/guide/programming/model/README.md) |
| Compilation and Running | Parameter specifications, online compilation, offline deployment, and compilation result reuse | [Compilation and Running](docs/zh/guide/programming/compilation/README.md) |
| Debugging and Performance Optimization | Function debugging, fault locating, performance measurement, and tuning | [Debugging and Performance Optimization](docs/zh/guide/programming/debugging/README.md) |
| Advanced Programming | Inter-core synchronization, hybrid programming, operator fusion, and graph integration | [Advanced Programming](docs/zh/guide/programming/advanced/README.md) |
| Operator Practice | From task partitioning and kernel implementation to compilation and invocation | [Attention Output Projection Fusion Operator](docs/zh/guide/practice/attention-output-projection.md) |
| API Index | Complete API documentation list | [API Reference](docs/en/api/README.md) |
| SIMD API | Data structures, data movement, computation, and device execution | [SIMD API](docs/zh/api/simd/index.md) |
| SIMT API | Threads, synchronization, computation, type conversion, and memory access | [SIMT API](docs/zh/api/simt/index.md) |
| Utils API | Decorators, syntactic sugar, platform information, compilation and publishing, and debugging | [Utils API](docs/zh/api/utils/index.md) |
| AI CPU API | Parameters, compilation, verification, and launching of AI CPU kernels | [AI CPU API](docs/zh/api/aicpu/index.md) |
| Operator Samples | README files in each sample directory: API signatures, data type constraints, and running methods | [samples/](samples/README_en.md) |
| Accuracy Testing | pytest cases in one-to-one correspondence with the samples | [test/](test/README_en.md) |
| Operator Package Building | Compiling the operators in `samples/` in advance and packaging them into a wheel | [packaging/README.md](packaging/README_en.md) |
| Release Notes | Framework version, installation, and upgrade instructions | [Release Notes](docs/en/release-notes.md) |
| Changelog | Operator and network changes | [CHANGELOG.md](CHANGELOG_en.md) |

## Directory Structure

The key directories are as follows.

```text
cannbot-dsl/
├── docs/          # Documentation site source code (VitePress)
├── samples/       # Operator samples classified by attention, matmul, vector, and mc2
├── test/          # Test code organized by the same categories
├── figures/       # Performance comparison figures used by sample README files
├── catalog/       # CI operator identity, path, and test routing list
├── packaging/     # Operator grouping, offline compilation, and wheel packaging
│   ├── net/       # Network operator group list
│   └── native/    # Offline compilation and packaging entry point
└── scripts/       # CI and compliance check scripts
```

## 📝 Related Information

- [Changelog](CHANGELOG_en.md)
- [Documentation Contribution Guide](CONTRIBUTION_DOC_en.md)
- [License](LICENSE): CANN Open Software License Agreement Version 2.0

---

You are welcome to participate in the project through issues and merge requests. For problem feedback and discussion, use the Issues and Discussions of the [GitCode repository](https://gitcode.com/cann/cannbot-dsl).
