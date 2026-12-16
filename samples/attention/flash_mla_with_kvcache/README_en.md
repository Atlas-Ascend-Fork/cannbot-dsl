# Flash MLA with KV Cache

This is the Flash MLA inference operator implemented based on CANNBot-DSL, which completes attention computation using a paged KV cache:

$$
O = \operatorname{softmax}(QK^T \cdot \text{softmax\_scale} + M)V
$$

## Support Scope

| Feature and Constraint | Description |
| :--- | :--- |
| Data Type | `float16` and `bfloat16`; Q matches the KV cache type |
| Query | `TND`, with shape `[T, N, 576]`; `N` supports 64 or 96 |
| KV cache | `PA_NZ` or `PA_BBND`, with a fixed page size of 128 and a fixed KV head count of 1 |
| Output Layout | `NTD`; the Attention output shape is `[N, T, 512]` |
| Mask | `mask_mode=0` (no mask) or `mask_mode=3` (right-down causal) |
| Value head dim | 512 |

The implementation consists of three Python files:

- `flash_mla_with_kvcache.py`: Main operator and host launch.
- `flash_mla_with_kvcache_metadata.py`: Generates device-side scheduling metadata.
- `checker.py`: Validates public API parameters.

## Quick Start

Install CANNBot-DSL 0.8.0, load the CANN environment in the repository root directory, and add the current sample directory to `PYTHONPATH`. Then you can run the following
`TND + PA_BBND` example, which contains one batch, 2 Query tokens, and 129 KV tokens:

```python
import math

import torch
import torch_npu

from flash_mla_with_kvcache import flash_mla_with_kvcache
from flash_mla_with_kvcache_metadata import flash_mla_with_kvcache_metadata

dtype = torch.bfloat16
num_heads_q = 64
num_heads_kv = 1
query_tokens = 2
kv_tokens = 129
page_size = 128
page_count = 2

q = torch.randn(
    query_tokens, num_heads_q, 576, dtype=dtype, device="npu"
)
k_cache = torch.randn(
    page_count, page_size, num_heads_kv, 576,
    dtype=dtype,
    device="npu",
)
block_table = torch.tensor([[0, 1]], dtype=torch.int32, device="npu")
cache_seqlens = torch.tensor([kv_tokens], dtype=torch.int32, device="npu")
cu_seqlens_q = torch.tensor([0, query_tokens], dtype=torch.int32, device="npu")

metadata = flash_mla_with_kvcache_metadata(
    cache_seqlens,
    num_heads_q,
    num_heads_kv,
    cu_seqlens_q=cu_seqlens_q,
    max_seqlen_q=query_tokens,
    max_seqlen_kv=kv_tokens,
    layout_q="TND",
)

attention_out, softmax_lse = flash_mla_with_kvcache(
    q,
    k_cache,
    block_table=block_table,
    cache_seqlens=cache_seqlens,
    cu_seqlens_q=cu_seqlens_q,
    metadata=metadata,
    softmax_scale=1.0 / math.sqrt(576),
    layout_q="TND",
    layout_kv="PA_BBND",
    layout_out="NTD",
    return_softmax_lse=True,
)
torch.npu.synchronize()
```

The call order is fixed: generate metadata first, and then pass it to the main operator together with the same set of sequence information. When the scheduling configuration is unchanged, metadata can be reused.

Metadata scheduling and main operator launching both use the valid AIC/AIV core count of the current stream and support stream core control; the block count and workspace of the main operator scale with the valid AIC core count. Keep the same device and core count configuration when generating and using metadata, and regenerate metadata after modifying the stream core quota. This path does not read device-side metadata back to the host and supports ACLGraph capture.

## Metadata API

```python
flash_mla_with_kvcache_metadata(
    cache_seqlens,
    num_heads_q: int,
    num_heads_kv: int,
    cu_seqlens_q=None,
    seqused_q=None,
    max_seqlen_q=-1,
    max_seqlen_kv=-1,
    head_dim_qk=576,
    head_dim_v=512,
    mask_mode=0,
    layout_q="BSND",
)
```

| Parameter | Description |
| :--- | :--- |
| `cache_seqlens` | Required, contiguous one-dimensional `int32` tensor on the NPU, with shape `[B]`, indicating the valid KV length of each batch |
| `num_heads_q` | Query head count; 64 or 96 when used with the current main operator |
| `num_heads_kv` | KV head count, currently fixed at 1 |
| `cu_seqlens_q` | Required for `TND`, contiguous one-dimensional `int32` tensor on the NPU, with shape `[B+1]` |
| `seqused_q` | Optional, contiguous one-dimensional `int32` tensor on the NPU, with shape `[B]`, indicating the number of Queries actually used by each batch |
| `max_seqlen_q` | Maximum Query length; `-1` indicates unspecified; a non-negative integer can also be passed for scheduling |
| `max_seqlen_kv` | Maximum KV length; `-1` indicates unspecified; a non-negative integer can also be passed for scheduling |
| `head_dim_qk` | Q/K head dim, currently fixed at 576 |
| `head_dim_v` | Value head dim, currently fixed at 512 |
| `mask_mode` | 0 indicates no mask, and 3 indicates right-down causal |
| `layout_q` | metadata supports `TND`, `BSND`, and `BNSD`; the current main operator uses `TND` |
| Return Value | One-dimensional `int32` metadata tensor on the NPU, used directly by the main operator |

## Main Operator API

```python
flash_mla_with_kvcache(
    q,
    k_cache,
    block_table=None,
    cache_seqlens=None,
    cu_seqlens_q=None,
    seqused_q=None,
    attn_mask=None,
    metadata=None,
    head_dim_v=512,
    softmax_scale=1.0,
    mask_mode=0,
    max_seqlen_q=-1,
    max_seqlen_kv=-1,
    layout_q="TND",
    layout_kv="PA_BBND",
    layout_out="NTD",
    return_softmax_lse=False,
)
```

| Parameter | Description |
| :--- | :--- |
| `q` | Required, `float16` or `bfloat16`, currently `TND [T, N, 576]` |
| `k_cache` | Required, with the same dtype as Q; `PA_BBND [blocks, 128, 1, 576]` or `PA_NZ [blocks, 1, 36, 128, 16]` |
| `block_table` | Required, `int32 [B, max_pages]`, recording the physical page numbers used by each batch |
| `cache_seqlens` | Required, `int32 [B]`, the valid KV length of each batch |
| `cu_seqlens_q` | Required for `TND`, `int32 [B+1]` Query prefix sum |
| `seqused_q` | Optional, `int32 [B]`, the number of Queries actually participating in computation for each batch |
| `attn_mask` | Required when `mask_mode=3`, with shape `[2048, 2048]` and dtype `int8`; must be `None` when `mask_mode=0` |
| `metadata` | Required, one-dimensional `int32` tensor generated by `flash_mla_with_kvcache_metadata()` |
| `head_dim_v` | Currently fixed at 512 |
| `softmax_scale` | Softmax scaling factor; both the default value and passing `None` result in `1.0` |
| `mask_mode` | 0 indicates no mask, and 3 indicates right-down causal |
| `max_seqlen_q` | The current main operator requires `-1` or `None` |
| `max_seqlen_kv` | The current main operator requires `-1` or `None` |
| `layout_q` | Currently must be `TND` |
| `layout_kv` | `PA_NZ` or `PA_BBND` |
| `layout_out` | Currently must be `NTD` |
| `return_softmax_lse` | Whether to return the Softmax LSE |

The return value is `(attention_out, softmax_lse)`:

- `attention_out`: shape is `[N, T, 512]`, and the dtype is the same as Q.
- `softmax_lse`: when enabled, the shape is `[N, T]` and the dtype is `float32`; when disabled, an empty `float32` tensor is returned.

Note: the default values are the main operator combinations currently opened by the checker (`layout_q="TND"` and `layout_out="NTD"`); passing other layouts such as `BSND` is still blocked by the checker.

## Performance Comparison

The following figure shows the kernel device time of CANNBot-DSL and Flash Attn With Kvcache (CANN built-in ASC) on 8 representative cases.
`Task Duration` is collected with msprof, and each implementation executes two groups, each with 1 warmup and
20 formal samples; after discarding warmups, the minimum is taken from the 40 samples. First compilation and host
overheads are excluded from the results. The speedup is defined as `Flash Attn With Kvcache / CANNBot-DSL`, and a value greater than 1 indicates that
CANNBot-DSL is faster.

![Flash MLA with KV Cache vs Flash Attn With Kvcache performance comparison](../../../figures/flash_mla_with_kvcache.png)

The test environment is CANN 9.2.0, and the two implementations use the same
device, the same input configurations, and the same repetition counts.

## Functional Testing

Run the following command in the repository root directory:

```bash
python -m pytest test/attention/flash_mla_with_kvcache/test_flash_mla_with_kvcache.py -v
```

ACLGraph mode:

```bash
python -m pytest test/attention/flash_mla_with_kvcache/test_flash_mla_with_kvcache.py -v -o mode=aclgraph
```

Tests cover two KV layouts, two data types, regular and causal attention, ragged/empty batches, tail blocks, and non-contiguous outer strides.
