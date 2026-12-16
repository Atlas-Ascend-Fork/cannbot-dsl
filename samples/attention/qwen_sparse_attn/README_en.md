# Qwen Sparse Attention

This sample implements sparse attention with a fixed `block_size=128`. The operator executes on the NPU; the AICPU metadata operator first filters sparse blocks, maps physical pages, and allocates multi-core tasks, and the main operator only consumes its output. The current version uses the single-Query metadata ABI.

## File Description

- `qwen_sparse_attn.py`: BF16, FP16, and FP8 E4M3 main operator; the public entry is `qwen_sparse_attn`.
- `qwen_sparse_attn_metadata.py`: AICPU metadata planner.
- `qwen_sparse_attn_check.py`: Validates inputs, attributes, and metadata.
- `../../../test/attention/qwen_sparse_attn/test_qwen_sparse_attn.py`: Centrally stores 88 functional, typical scenario, and performance cases, input construction, and the CPU golden.

The profiler `name` and `op_type` of the main kernel are both `Qwen_Sparse_Attn`.

## Operator Constraints

| Parameter | Format or Requirement |
| --- | --- |
| Q | Contiguous TND `[T,N1,128]`, with `T <= 16384`; `T=sum(S_Q)` is the total Query token count |
| K/V | PA_BBND `[P,128,N2,128]`, with the same shape and dtype for both |
| Sparse Index | `sparse_block_idx`: INT32 `[N2,T,topK]`; `sparse_block_count`: INT32 `[N2,T]` |
| GQA | `N1 % N2 == 0`, with a group of no more than 128 |
| `block_shape` | `[1,128]` |
| `mask_mode` | `3` (right-down causal); a contiguous INT8 `[2048,2048]` mask template is required |
| Quantization | BF16/FP16 input and output types are the same; FP8 E4M3 inputs require FP16 or BF16 outputs |
| Output | `(attention_out, softmax_lse)`; the current `softmax_lse` is an empty FP32 NPU tensor |

A `softmax_scale=0` of Q corresponds to `1/sqrt(128)`. Invalid, out-of-bounds, or future-position sparse blocks are skipped; duplicate blocks keep multiplicity. window attention, dequant/P scale, and LSE output are currently not supported.

## Metadata API and ABI

Call metadata first, and then pass the complete return value to the main operator:

```python
from qwen_sparse_attn_metadata import qwen_sparse_attn_metadata
from qwen_sparse_attn import qwen_sparse_attn

metadata = qwen_sparse_attn_metadata(
    sparse_block_idx, sparse_block_count, cu_seqlens_q,
    seqused_kv, q, block_table, seqused_q=seqused_q,
)
out, lse = qwen_sparse_attn(
    q, k, v, sparse_block_idx, sparse_block_count, [1, 128],
    attn_mask=attn_mask, cu_seqlens_q=cu_seqlens_q,
    seqused_q=seqused_q, seqused_kv=seqused_kv,
    block_table=block_table, metadata=metadata,
)
```

The return value is `(core_spans, tasks, pages, counts, status)`:

| Tensor | dtype / shape | Content |
| --- | --- | --- |
| `core_spans` | INT64 `[2,core_capacity]` | Task start and end indexes of each Cube core |
| `tasks` | INT64 `[5,task_capacity]` | Query index, KV head, GQA chunk, page offset, and page count |
| `pages` | INT32 `[2,page_capacity]` | Physical page numbers and causal valid row counts |
| `counts` | INT32 `[4]` | Diagnostic information such as used core count, task count, and page count |
| `status` | int | `0` indicates success |

Each task processes one Query token and one KV head; `pages` always has two rows, so the main operator uses `queries_per_tile=1`. The `pack_queries` parameter does not change tasks or tensor shapes. The FP8 single-Query import writes only valid Q rows, and the subsequent Vector and output also consume only these rows, so unwritten staging rows are not zeroed; the packing path still keeps zeroing.

The planner first filters logical pages by validity and causal position, and then maps physical pages through `block_table`. The task weight is `2 + page_count`; sections are divided by a 96 MiB K/V page visit budget, and within a section, tasks are assigned in descending order of estimated cost to the core with the currently smallest load, with loads accumulated across sections. `counts[0]` determines the number of Cube cores launched by the main kernel. By default, `task_capacity = T * N2 * ceil(G/32) + 1` and `page_capacity = sum(clamp(sparse_block_count, max=topK)) + 1`.

## Case Layered Design

### Large Batch and Long Sequence Matrix

Currently, only large-scale cases that have actually passed precision verification are retained, covering B=128/256, per-request Query length S_Q=2K/16K, and KV length S_KV=1K/2K/16K; the basic prefill of S_Q=1K is also retained. B, S_Q, S_KV, and the total token count T are recorded separately. Each request allocates physical KV pages independently, and pages are not shared to reduce memory.

| Category | Case | B | S_Q per Request | S_KV per Request | T | N1 / N2 | topK | dtype Count |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| Typical | batch128_decode_sq1_skv1024 | 128 | 1 | 1024 | 128 | 32 / 4 | 8 | 4 |
| Typical | batch256_decode_sq1_skv2048 | 256 | 1 | 2048 | 256 | 32 / 4 | 16 | 4 |
| Typical | batch128_decode_sq1_skv16384 | 128 | 1 | 16384 | 128 | 32 / 4 | 32 | 4 |
| Typical | prefill_sq2048_skv2048 | 1 | 2048 | 2048 | 2048 | 32 / 4 | 16 | 4 |
| Typical | prefill_sq16384_skv16384 | 1 | 16384 | 16384 | 16384 | 32 / 4 | 32 | 4 |
| Performance | batch256_decode_sq1_skv16384 | 256 | 1 | 16384 | 256 | 32 / 4 | 32 | 2 |

Large-scale typical cases are 5×4=20, covering BF16, FP16, FP8→FP16, and FP8→BF16; large-scale performance cases are 1×2=2, covering BF16 and FP8→BF16. All of the preceding 22 cases have passed.

### Functional Regression and Basic Scenarios

The original 22 small-scale regression cases are retained, covering single key dtype, out-of-order, duplicates, physical page reordering, custom scale, Q longer than KV, and 13 GQA groups. New cases do not reduce the business scale. The following are all synthetic inference workloads, and the head configurations do not claim to come from any specific Qwen model.

| Category | Case | Q Length / batch | KV Length | N1 / N2 | topK | Design Purpose |
| --- | --- | --- | --- | --- | --- | --- |
| Functional | ragged_empty_tail | 9, 5, 1 / 3 | 129, 257, 0 | 24 / 2 | 5 | Variable length, empty KV, zero count, duplicate/invalid blocks, tail pages, and non-default scale |
| Functional | gqa_multichunk | 17 / 1 | 1025 | 130 / 2 | 8 | G=65 spans M32 chunks, tail rows, and tail pages |
| Functional | causal_full_prefill | 128 / 1 | 128 | 8 / 2 | 1 | Complete prefill causal triangle, first and last tokens |
| Functional | topk256_boundary | 1 / 1 | 32768 | 32 / 1 | 256 | topK upper limit and long page loops |
| Typical Scenario | batched_decode_8k | 1 / 8 | 8192 | 32 / 4 | 16 | Multi-request decode |
| Typical Scenario | long_decode_64k | 1 / 4 | 65536 | 32 / 4 | 64 | Long-context sparse decode |
| Typical Scenario | ragged_mixed_serving | 1, 16, 64, 128 / 4 | 1024, 4097, 16384, 8192 | 32 / 4 | 16 | decode and chunk mixing, uneven task loads |
| Typical Scenario | chunked_prefill_512 | 512 / 1 | 8192 | 32 / 4 | 16 | Long-KV incremental prefill |
| Typical Scenario | prompt_prefill_1024 | 1024 / 1 | 1024 | 32 / 4 | 8 | Real prefill scale and cross-page causal |
| Performance | throughput_batch32 | 1 / 32 | 8192 | 32 / 4 | 32 | batch throughput and task scheduling |
| Performance | context_128k | 1 / 1 | 131072 | 64 / 8 | 64 | Large KV cache and sparse memory access |
| Performance | sparse_topk256 | 1 / 4 | 65536 | 32 / 4 | 256 | Large sparse access volume and multi-core load |
| Performance | prefill_512_topk32 | 512 / 1 | 16384 | 32 / 4 | 32 | Multi-token, multi-head, and long page loops |

The basic matrix contains 4×4=16 functional cases, 5×4=20 typical scenario cases, and 4×2=8 performance cases. Together with the original 22 cases and the 22 cases of the large-scale matrix, 88 cases are currently retained: 38 functional, 40 typical scenario, and 10 performance cases. The 66 new cases use non-zero random Q/K/V; seed=1963 is fixed, physical page mappings are random, sparse selection balances global blocks and recent blocks, and the KV cache is fully allocated by the declared length.

## Historical Performance Figure

The following figure is the historical FP8 long-KV decode comparison, not the measured conclusion of this case rectification. The original historical inputs and msprof scripts are not in this sample; the reproducible inputs and Event timing entry of this round are in the preceding test file.

![FP8 long-KV decode historical performance comparison](../../../figures/qwen_sparse_attn.png)
