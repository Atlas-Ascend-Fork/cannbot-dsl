# Flash Attention MXFP8 FullQuant

This is the GQA MXFP8 fully quantized Flash Attention operator implemented based on CANNBotDSL. It supports Prefill and Decode scenarios, Paged Attention KV cache, full attention, and right-bottom-aligned causal attention, and targets Ascend Arch35 NPUs.

## Operator Description

Computation formula:

$$
O = \operatorname{softmax}(QK^T \cdot \mathrm{softmax\_scale})V
$$

Q, K, and V are group-wise dequantized values. Q/K are grouped along the head dimension, V is grouped along the KV token axis, and every 32 elements share one E8M0 scale.

The operator performs online Softmax by KV block. The exponent values before normalization are scaled by p_scale and converted to FP8, and then matrix multiplication with V is performed.

| Feature and Constraint | Description |
| :--- | :--- |
| Data Type | Q/K/V use FP8 E4M3FN, group scales use E8M0, the output uses BF16, and FP32 LSE is optional |
| N | `Nq` and `Nkv` are positive integers, and `Nq` must be an integer multiple of `Nkv` |
| D | Q/K/V use the same head dimension; `64`, `72`, `128`, and `256` are supported |
| Layout | Q always uses TND [T,N,D]. K/V support TND, `PA_BNBD`, `PA_BBND`, and `PA_NZ` |
| Paged KV | PA_BNBD, PA_BBND, and PA_NZ; `D=72` does not support `PA_NZ`; `block_size` supports `64`, `128`, `256`, `512`, and `1024` |
| Tiling | The Q Cube tile is fixed at 128 rows. When `D=256`, the KV macro tile = 256; when `D=64/72/128`, the KV macro tile = 512 |
| `mask_mode` | `0` for full attention, and `3` for right-bottom-aligned causal attention |
| Execution Scenario | The scenario is selected by the dimension count of the Q scale. 4 dimensions indicate Prefill, and 5 dimensions indicate Decode |

The operator contains the following files:

- [flash_attn_mxfp8_fullquant.py](flash_attn_mxfp8_fullquant.py): Public entry, Prefill/Decode kernels, internal workspace allocation, and launching.
- [mxfp8_check.py](mxfp8_check.py): Validates input specifications, layouts, and length vectors, as well as test data contract checks.
- [mxfp8_metadata.py](mxfp8_metadata.py): Generates AICPU scheduling metadata and reuses the cache.

The entry generates metadata internally and splits KV using Flash Decode based on the sequence and scheduling conditions. Callers do not need to construct scheduling tables or allocate internal workspaces themselves.

## Quick Start

Prepare device-compatible CANN, CANNBotDSL, PyTorch, and torch_npu. Run the following commands in the repository root directory, and replace the environment script path with the actual installation path.

```bash
source /path/to/CANN/set_env.sh
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
```

The following constructs a Prefill test case that uses `TND` Q, two pages of `PA_BNBD` KV cache, and right-bottom-aligned causal attention. The sample prepares MXFP8 data and scales on the CPU and then moves the inputs to the NPU.

```python
import math

import torch
import torch_npu

from samples.attention.flash_attn_mxfp8_fullquant.flash_attn_mxfp8_fullquant import (
    npu_flash_atten_mxfp8_fullquant,
)

def quantize_last_axis(x):
    """Quantize 32 elements per group and return FP8 data and E8M0 scales."""
    groups = x.reshape(*x.shape[:-1], -1, 32)
    amax = groups.abs().amax(dim=-1).clamp_min(2.0**-125)
    exponent = (amax / 448.0).log2().ceil().clamp(-127, 127)
    scale = torch.exp2(exponent).unsqueeze(-1)
    data = (groups / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    scale_e8m0 = (exponent + 127).to(torch.uint8).view(torch.float8_e8m0fnu)
    return data.reshape(x.shape), scale_e8m0

torch.manual_seed(0)
sq, skv, nq, nkv, d = 64, 256, 4, 2, 128
block_size = 128
num_pages = skv // block_size
page_shape = (num_pages, nkv, block_size, d)

# Q/K scales are grouped along the head dimension, and every two scales are packed into one pair.
q, q_scale = quantize_last_axis(torch.randn(sq, nq, d))
k, k_scale = quantize_last_axis(torch.randn(page_shape))
q_scale = q_scale.reshape(sq, nq, d // 64, 2)
k_scale = k_scale.reshape(num_pages, nkv, block_size, d // 64, 2)

# V scales are grouped along the KV token axis within a page.
v = torch.randn(page_shape)
v, v_scale = quantize_last_axis(v.transpose(-1, -2))
v = v.transpose(-1, -2).contiguous()
v_scale = v_scale.reshape(num_pages, nkv, d, block_size // 64, 2)
v_scale = v_scale.permute(0, 1, 3, 2, 4).contiguous()

# The mask is determined by mask_mode and valid lengths, and only the tensors of the required shapes are provided here.
attn_mask = torch.zeros((1, sq, skv), dtype=torch.float32).npu()
block_table = torch.tensor([[0, 1]], dtype=torch.int32).npu()
seqused_q = torch.tensor([sq], dtype=torch.int64).npu()
seqused_kv = torch.tensor([skv], dtype=torch.int64).npu()
p_scale = torch.tensor([1.0], dtype=torch.float32).npu()

output, lse = npu_flash_atten_mxfp8_fullquant(
    q.npu(), k.npu(), v.npu(),
    q_scale.npu(), k_scale.npu(), v_scale.npu(), p_scale,
    softmax_scale=1.0 / math.sqrt(d),
    attn_mask=attn_mask,
    block_table=block_table,
    seqused_kv=seqused_kv,
    seqused_q=seqused_q,
    mask_mode=3,
    q_layout="TND",
    paged=True,
    block_size=block_size,
    kv_layout="PA_BNBD",
    return_softmax_lse=True,
    max_seqlen_q=sq,
)
```

## API Description

### `npu_flash_atten_mxfp8_fullquant()`

`query` to `p_scale_gm` can be passed by position or name, and other parameters can only be passed by name. Parameters with the default value "—" are required, and all input tensors must reside on the same NPU.

| Parameter | Type | Default Value | Description |
| :--- | :--- | :---: | :--- |
| `query / key / value` | `float8_e4m3fn` | — | Query Q, key K, and value V. Q uses `TND`, and K/V share the layout specified by `kv_layout` |
| `q_scale_gm / k_scale_gm / v_scale_gm` | `float8_e8m0fnu` | — | Accepts E8M0 tensors; a 4-dimensional Q scale uses Prefill, and a 5-dimensional Q scale uses Decode |
| `p_scale_gm` | `float32` | — | Quantization scaling factor of P, with shape `(1,)`. The caller ensures that the value is finite and greater than 0 |
| `softmax_scale` | `float` | — | Python scalar, usually `1/sqrt(D)` to scale QK scores. After conversion to FP32, the value must be finite and greater than 0 |
| `attn_mask` | `float32` | — | Shape is `[B,Sq_mask,Skv_mask]`. Must be passed for both `mask_mode=0` and `3`. The API checks the shape and type, and the tensor content is not used to specify the mask |
| `block_table` | `int32` | — | In paged mode, the shape is `[B,max_blocks]`, mapping logical pages to physical pages. Valid page numbers must be within `[0,block_num)`. In non-paged mode, pass a placeholder tensor, for example, a zero tensor of shape `(1,)` |
| `seqused_kv / seqused_q` | `int64` | — | Each is a contiguous one-dimensional vector of length `B`, storing the valid KV/Q length of each batch respectively. `B` must be greater than 0. If the original data is `cu_seqlens`, compute per-batch lengths by taking the difference of adjacent elements |
| `mask_mode` | `int` | `0` | `0` for full attention, computing only valid KV. `3` for right-bottom-aligned causal attention. |
| `q_layout` | `str` | `"TND"` | Supports only `TND` |
| `paged` | `bool` | `False` | `TND` corresponds to `False`, and the three PA layouts correspond to `True` |
| `block_size` | `int` | `128` | In paged mode, the token count of a physical page; supports `64`, `128`, `256`, `512`, and `1024`. Non-paged mode only requires a positive integer |
| `kv_layout` | `str` | — | Supports `TND`, `PA_BNBD`, `PA_BBND`, and `PA_NZ`. `PA_NZ` is not supported when `D=72` |
| `return_softmax_lse` | `bool` | `False` | Whether to return the FP32 LSE |
| `max_seqlen_q` | `int` | `-1` | Upper bound of the maximum Q length. `-1` estimates the scheduling upper bound by the storage capacity of Q, `0` skips attention computation, and a positive value must satisfy `max(seqused_q) ≤ max_seqlen_q ≤ attn_mask.shape[1]`; non-empty Decode also requires ≤ 128 |
| `output_token_count` | `int` | `None` | Used only by Decode. When passed, it must equal `sum(seqused_q)` and be within `[0, query.shape[0]]`. When it is `None`, the length sum is read from the device, causing Host synchronization |
| `metadata_state` | `AttentionMetadataState` | `None` | Passing in the object held by the caller allows metadata reuse across calls. When it is `None`, the operator needs to generate metadata for the current call at scheduling time |
| `lengths_epoch` | `int` | `None` | Length update version number, with the value `None` or an integer within `[0, 2**63-1]`. Required when reusing length vectors created in inference mode; must be incremented when external writes do not update the tensor version |

Host validation checks parameter types, tensor dtypes, shapes, devices, and the contiguity of length vectors. The caller must ensure that the valid lengths, page numbers, and values of `p_scale_gm` meet the constraints. When Decode explicitly passes `output_token_count`, Host checks the value range, and the caller ensures that it equals the length sum on the device.

### Data and Scale Layouts

`B` is the batch count, `Nq` and `Nkv` are the head counts of Q and KV, and `D` is the common head dimension. Both head counts are positive, and `Nq` is an integer multiple of `Nkv`. `D` supports `64`, `72`, `128`, and `256`. Let `G=Nq/Nkv`. `block_num` is the physical page count. Q/K are grouped along the head dimension, and V is grouped along the KV token axis. Every 32 elements share one scale, and two adjacent scales are packed into the last dimension `2`.

`Tq` (the number of valid Q tokens) equals `sum(seqused_q)`. Prefill inputs and Decode outputs are compactly stored by valid token, and the first dimension is `Tq` in both cases.
`Tq_storage` (the number of storage rows of Decode inputs) is the first dimension of the Decode input Q. Each batch reserves 128 rows, so a regular Decode input has at least `B*128` rows.

| Execution Scenario | Q Data | Q Scale |
| :--- | :--- | :--- |
| Prefill | `[Tq,Nq,D]`, valid tokens compactly concatenated by batch | `[Tq,Nq,ceil(D/64),2]` |
| Decode | `[Tq_storage,Nq,D]`, each batch stores valid tokens starting from row `b*128` | `[Nkv,Tq_storage,G,ceil(D/64),2]`; the `Tq_storage` and `G` axes must be mergeable, and contiguous storage is sufficient |

| KV Layout | K / V | K Scale | V Scale |
| :--- | :--- | :--- | :--- |
| `TND` | `[Tkv_storage,Nkv,D]` | `[Tkv_storage,Nkv,ceil(D/64),2]` | `[Gv,Nkv,D,2]` |
| `PA_BNBD` | `[block_num,Nkv,block_size,D]` | `[block_num,Nkv,block_size,ceil(D/64),2]` | `[block_num,Nkv,block_size/64,D,2]` |
| `PA_BBND` | `[block_num,block_size,Nkv,D]` | `[block_num,block_size,Nkv,ceil(D/64),2]` | `[block_num,block_size/64,Nkv,D,2]` |
| `PA_NZ` | `[block_num,Nkv,D/32,block_size,32]` | `[block_num,Nkv,block_size/16,ceil(D/64),16,2]` | `[block_num,Nkv,D/16,block_size/64,16,2]` |

TND K/V and K scale compactly concatenate valid KV tokens by batch. `Tkv_storage` is the number of storage rows, at least `sum(seqused_kv)`, with extra capacity left at the end.

TND V scale is grouped by batch and then concatenated. Each batch occupies `ceil(seqused_kv[b]/64)` pairs of scales, `Gv` is at least the sum of these group counts, and at least 1. For example, when the KV lengths are `[65,1]`, `Gv` is at least 3.

### Variable-Length Sequences and Masks

- `seqused_q[b]` and `seqused_kv[b]` are the valid Q and KV lengths of batch `b` respectively. Lengths must be non-negative and match the corresponding storage capacity and page table.
- When `mask_mode=0`, every valid Q can see all valid KV of the batch. When `mask_mode=3`, the right-bottom-aligned causal mask is used, and a valid KV is visible when `kv_index <= q_index + seqused_kv[b] - seqused_q[b]`, with both subscripts counted from token 0 of the batch. `attn_mask` is used for API validation, and the visible range is determined by the mode and valid lengths.
- When `max_seqlen_q=-1`, the scheduling upper bound is `query.shape[0]` for Prefill and 128 for Decode. When a positive value is passed, it must satisfy `max(seqused_q) <= max_seqlen_q <= attn_mask.shape[1]`. When the Q storage of Decode is not empty, the positive value must also not exceed 128.

### Metadata Reuse

By passing the same [`AttentionMetadataState`](mxfp8_metadata.py) object multiple times through `metadata_state`, you can reuse the AICPU scheduling table when length tensors, versions, and scheduling configurations are consistent. After regular PyTorch updates length tensors in place, the operator regenerates the scheduling table.

When reusing length tensors created in inference mode, you must explicitly pass `lengths_epoch`, which can start from `0`. When operations such as external kernels write lengths without updating the tensor version, you must increment `lengths_epoch` and ensure that the length writes complete before the operator reads.

## Precision Testing

After loading the CANN environment, run the [precision test script](../../../test/attention/flash_attn_mxfp8_fullquant/test_flash_attn_mxfp8_fullquant.py) in the repository root directory.

```bash
python -m pytest test/attention/flash_attn_mxfp8_fullquant/test_flash_attn_mxfp8_fullquant.py -v -s
```

- **15 CPU tests** cover MXFP8 group quantization, the online Softmax reference implementation, and API type validation.
- **17 NPU precision test cases** include 2 network shapes, 2 performance shapes, and 13 typical shapes, all compared with the CPU golden, covering all 15 supported combinations of KV layouts and head dimensions, as well as Prefill and Decode, two masks, variable-length sequences, cross-page reads, tail blocks, and LSE.

## Performance Comparison

![Flash Attention MXFP8 FullQuant performance comparison](../../../docs/figures/flash_attn_mxfp8_fullquant.png)

The performance figure shows 2 network shapes, 2 performance shapes, and 6 typical shapes, sorted by DSL duration in ascending order. Variable-length test cases use `max Sq/Skv` to annotate the maximum sequence length of each batch. On Ascend 950DT, the main-core durations (μs) of CANNBotDSL and Ascend C QuantFlashAttn are compared, and both sides use 32 Cube cores. Each side is warmed up 3 times, 10 runs are collected with `msprof`, and the minimum Task Duration is taken.
