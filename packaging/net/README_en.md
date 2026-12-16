# Network Operator Groups

The native build selects group members by operator ID from [network.json](network.json).
For build commands, see [Native Compilation and Packaging](../README_en.md#build).

## DS41

- `mixed_quant_sparse_flash_mla`
- `quant_lightning_indexer`
- `quant_sparse_lightning_indexer`
- `indexer_prologue_qw`
- `indexer_prologue_k`
- `engram_gate`
- `attn_epilogue`
- `mega_mla`
- `mega_full_index`
- `mega_compressor`
- `mega_reindex`
- `attn_prologue`

## K3

- `block_attn_res_update_rms_norm`
- `flash_kda`
- `flash_kda_fwd`
- `flash_kda_cp_preprocess`
- `flash_kda_cp_main`
- `fused_recurrent_kda_snapshot`
- `fused_recurrent_kda_replayssm`
- `mega_recurrent_kda`
- `mega_recurrent_kda_replayssm`
- `commit_recurrent_kda_replayssm`
- `mla_prolog_v4`
- `quant_mla_prolog`

Kimi K3 / K3.1 uses FlashKDA for Prefill and FlashKDA CP when context parallelism is enabled. For Decode, `mega_recurrent_kda_replayssm` validates the current candidate by default, and `commit_recurrent_kda_replayssm` commits the accepted prefix. When ReplaySSM is disabled, `mega_recurrent_kda` saves the candidate states. When MegaKDA is disabled, `fused_recurrent_kda_snapshot` is used, and the projection and ShortConv are performed by the model side.
