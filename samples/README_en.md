# Operator Samples

English | [简体中文](./README.md)

Operator implementations and usage instructions are located in `samples/<*category*>/<*operator*>/`, and the matching tests are located in `test/<*category*>/<*operator*>/`. Each sample README describes the API, parameters, runtime environment, and test methods.

## Categories and Operators

### attention

Attention, MLA, KDA, and dedicated indexing, pre- and post-processing, and KV Cache operators.

- [attn_epilogue](attention/attn_epilogue/README_en.md)
- [attn_prologue](attention/attn_prologue/README_en.md)
- [commit_recurrent_kda_replayssm](attention/commit_recurrent_kda_replayssm/README_en.md)
- [flash_attn](attention/flash_attn/README_en.md)
- [flash_attn_fp8_fullquant](attention/flash_attn_fp8_fullquant/README_en.md)
- [flash_attn_hif8_fullquant](attention/flash_attn_hif8_fullquant/README_en.md)
- [flash_attn_mxfp8_fullquant](attention/flash_attn_mxfp8_fullquant/README_en.md)
- [flash_mla_fullquant](attention/flash_mla_fullquant/README_en.md)
- [flash_mla_with_kvcache](attention/flash_mla_with_kvcache/README_en.md)
- [flash_kda](attention/flash_kda/README_en.md)
- [flash_kda_cp_main](attention/flash_kda_cp_main/README_en.md)
- [flash_kda_cp_preprocess](attention/flash_kda_cp_preprocess/README_en.md)
- [flash_kda_fwd](attention/flash_kda_fwd/README_en.md)
- [fused_recurrent_kda_replayssm](attention/fused_recurrent_kda_replayssm/README_en.md)
- [fused_recurrent_kda_snapshot](attention/fused_recurrent_kda_snapshot/README_en.md)
- [indexer_prologue_k](attention/indexer_prologue_k/README_en.md)
- [indexer_prologue_qw](attention/indexer_prologue_qw/README_en.md)
- [mega_compressor](attention/mega_compressor/README_en.md)
- [mega_mla](attention/mega_mla/README_en.md)
- [mega_full_index](attention/mega_full_index/README_en.md)
- [mega_reindex](attention/mega_reindex/README_en.md)
- [mega_recurrent_kda](attention/mega_recurrent_kda/README_en.md)
- [mega_recurrent_kda_replayssm](attention/mega_recurrent_kda_replayssm/README_en.md)
- [mixed_quant_sparse_flash_mla](attention/mixed_quant_sparse_flash_mla/README_en.md)
- [mla_prolog_v4](attention/mla_prolog_v4/README_en.md)
- [qsa_indexer](attention/qsa_indexer/README_en.md)
- [quant_block_sparse_attn](attention/quant_block_sparse_attn/README_en.md)
- [quant_lightning_indexer](attention/quant_lightning_indexer/README_en.md)
- [quant_lightning_indexer_metadata](attention/quant_lightning_indexer_metadata/README_en.md)
- [quant_mla_prolog](attention/quant_mla_prolog/README_en.md)
- [quant_sparse_lightning_indexer](attention/quant_sparse_lightning_indexer/README_en.md)
- [quant_sparse_lightning_indexer_metadata](attention/quant_sparse_lightning_indexer_metadata/README_en.md)
- [qwen_sparse_attn](attention/qwen_sparse_attn/README_en.md)
- [sparse_flash_mla](attention/sparse_flash_mla/README_en.md)
- [sparse_flash_mla_metadata](attention/sparse_flash_mla_metadata/README_en.md)
- [stem_indexer](attention/stem_indexer/README_en.md)

### matmul

Matrix multiplication, batch matrix multiplication, grouped matrix multiplication, and quantization and fusion variants.

- [batch_matmul](matmul/batch_matmul/README_en.md)
- [dual_level_quant_matmul](matmul/dual_level_quant_matmul/README_en.md)
- [fused_linear_cross_entropy](matmul/fused_linear_cross_entropy/README_en.md)
- [fused_matmul](matmul/fused_matmul/README_en.md)
- [grouped_matmul](matmul/grouped_matmul/README_en.md)
- [grouped_matmul_finalize_routing](matmul/grouped_matmul_finalize_routing/README_en.md)
- [transpose_batch_matmul](matmul/transpose_batch_matmul/README_en.md)
- [matmul](matmul/matmul/README_en.md)
- [quant_matmul](matmul/quant_matmul/README_en.md)
- [weight_quant_batchmatmul](matmul/weight_quant_batchmatmul/README_en.md)

### vector

Element-wise, normalization, gating, general indexing, and quantization operators.

- [add](vector/add/README_en.md)
- [block_attn_res_update_rms_norm](vector/block_attn_res_update_rms_norm/README_en.md)
- [cross_entropy](vector/cross_entropy/README_en.md)
- [engram_gate](vector/engram_gate/README_en.md)
- [gather_v2](vector/gather_v2/README_en.md)
- [scatter_elements](vector/scatter_elements/README_en.md)

### mc2

Cross-device communication and communication-computation fusion, including expert weight prefetching.

- [mega_moe](mc2/mega_moe/README_en.md)
- [moonep](mc2/moonep/README_en.md)

## Running Samples

Before you run samples, install the software and verify the environment as described in [Environment Preparation](../docs/zh/guide/getting-started/environment.md). When you run a sample for the first time, refer to the vector addition sample in [Running and Testing Operator Samples](../docs/en/build/source-build.md).

Take FlashKDA as an example and run the following commands in the repository root to perform a precision test.

```bash
export PYTHONPATH="$PWD/samples/attention${PYTHONPATH:+:$PYTHONPATH}"
python3 -m pytest test/attention/flash_kda/test_flash_kda.py -v
```

For the source and test paths of each operator, see [Operator Catalog](../catalog/README_en.md). To package an operator as a wheel, see [Building Precompiled Operator Packages](../packaging/README_en.md).
