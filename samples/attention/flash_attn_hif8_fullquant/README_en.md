# HIF8 Full-Quantization Flash Attention

This is native HIF8 Attention implemented by CANNBotDSL on the verified FP8 full-quantization schedule (`flash_attn_fp8_fullquant`). Q/K/V remain single-byte HIF8 throughout; Q/K/V dequantization uses per-tensor scalars; an optional P scale is supported; block-wise microscaling is not used; the operator targets Ascend 950PR / 950DT.

## Operator Introduction

The computation process is as follows:

$$
S = (Q_{hif8} @ K_{hif8}^{T}) \cdot softmax\_scale \cdot deqQ \cdot deqK
$$

$$
P_{hif8} = cast_{hif8}(exp(S - m)), \qquad O = acc \cdot deqV / l
$$

Here, `m`, `l`, and `acc` are updated online per KV block. `p_scale` is folded into `m` through maximum offset: the implementation maintains `m = m_0 - log(p_scale)` (`m_0` is the unshifted block maximum), so `exp(S - m) = p_scale · exp(S - m_0)`; the denominator `l` uses the exponential sum before quantization, so `p_scale` cancels out exactly in `O = acc / l`.

| Feature and Constraint | Description |
| :--- | :--- |
| Data type | Q/K/V: HIF8 code elements stored as int8; output: BF16; LSE: FP32 |
| D | 128 |
| Layout | BNSD `[B,N,S,D]`, BSND `[B,S,N,D]`, TND `[T,N,D]` |
| GQA | Supported; `Nq` must be an integer multiple of `Nkv` |
| mask_mode | `0`: full attention (KV tail block padding is still masked); `3`: bottom-right aligned causal |
| KV cache | Dense; paged cache is not supported |
| p_scale | Optional; must be a positive finite value |
| Composite QK scale | `softmax_scale · deqQ · deqK` must be positive; the entry raises an error for non-positive values |
| Tiling | Q tile 128 rows, KV tile 256 rows |
| Variable-length input | TND describes the length of each batch through `seqused_q` / `seqused_kv` and supports non-block-aligned tails |
| Flash Decode | KV is automatically split (≤ 32 slices) when `q_len ≤ 128`, `batch × Nq` cannot fill the cores, and KV has at least 2 tiles; partial O/LSE is merged by the merge kernel |
| Supported architectures | Ascend 950PR / 950DT |

This operator contains the following files:

- [flash_atten_hif8_fullquant.py](flash_atten_hif8_fullquant.py): public entry, kernels and launchers, internal workspace planning, and the merge kernel for Flash Decode.
- [hif8_check.py](hif8_check.py): validation of input specifications, layouts, length vectors, and scales.

The implementation details are as follows:

- AIC: HIF8 K (L0A) × HIF8 Q (L0B) accumulates into FP32 L0C; `softmax_scale * deqQ * deqK` is folded into the FP32 softmax as a **compile-time constant**, and no multiply-add is emitted when the value is 1.0.
- AIV: FP32 online softmax (the max state carries `-log(p_scale)`); probability blocks are packed through four-slot registers (`RegLayout.ZERO..THREE` + uint8 `vor` + byte gather), converted to HIF8, written in NZ layout, and then stitched back into the P tile shared in L1.
- AIC: HIF8 P^T (L0A) × HIF8 V (L0B) accumulates into FP32 L0C.
- AIV: `acc = acc * corr + PV * deqV`, and the final `O = acc / l` outputs BF16; the FP32 `l` makes the p_scale factor cancel out exactly.
- For TND, Q/K/V are read as head-major strided views, the output remains head-major, and a one-time permute back to token-major happens before return.
- The wrapper compiles and caches dynamic AOT contracts based on `layout`, `in_layout`, mask, scale, and the tile-aligned geometry of dense inputs; batch, sequence length, head count, and block count are runtime parameters, and changing the scale or dense padding compiles a new artifact (cache limit: 64 entries).
- Flash Decode (decode mode): when `q_len ≤ 128`, `batch × Nq` is fewer than the number of cores, and each sequence has at least 2 KV tiles, the host evenly splits the KV of each `(batch, head)` into `min(cores/(batch×Nq), KV tile count, 32)` slices. For each slice, the main kernel writes FP32 partial `O_i = acc_i / l_i` and `LSE_i = m_i + log l_i` to a workspace padded per `(batch, split)` to 128 rows (the initial partial LSE is `-1e30`, and uncovered rows have weight 0); the `merge kernel` merges using `O = Σ exp(LSE_i − LSE)·O_i` and `LSE = logsumexp_i(LSE_i)`, and outputs BF16 O and FP32 LSE. The splitting is pure arithmetic, still completed on the host, and does not introduce AICPU.

## Quick Start

Load the actually installed CANN environment and ensure that CANNBotDSL, PyTorch, and torch_npu are installed; run the following in the repository root:

```bash
source /path/to/Ascend/cann/set_env.sh
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
```

The following example builds a BNSD, GQA 2:1, bottom-right aligned causal case. Q/K/V must be HIF8 code elements (stored as int8); the example uses random bytes to demonstrate the API, and the values themselves are meaningless. Generate real data with `torch_npu._C._cd.cast_to_fp8_noalloc(..., DType.hifloat8)`.

```python
import math

import torch
import torch_npu

from samples.attention.flash_attn_hif8_fullquant.flash_atten_hif8_fullquant import (
    npu_flash_atten_hif8_fullquant,
)

torch.manual_seed(0)
batch, n_q, n_kv, s_q, s_kv, d = 1, 2, 1, 256, 512, 128

q = torch.randint(-128, 128, (batch, n_q, s_q, d), dtype=torch.int8).npu()
k = torch.randint(-128, 128, (batch, n_kv, s_kv, d), dtype=torch.int8).npu()
v = torch.randint(-128, 128, (batch, n_kv, s_kv, d), dtype=torch.int8).npu()
deq_q = torch.tensor([0.5], dtype=torch.float32).npu()
deq_k = torch.tensor([0.25], dtype=torch.float32).npu()
deq_v = torch.tensor([2.0], dtype=torch.float32).npu()

output, lse = npu_flash_atten_hif8_fullquant(
    q, k, v, deq_q, deq_k, deq_v,
    softmax_scale=1.0 / math.sqrt(d),
    mask_mode=3,
    layout="BNSD",
    return_softmax_lse=True,
)
# output: [1, 2, 256, 128], torch.bfloat16
# lse:    [1, 2, 256],        torch.float32
```

TND variable-length input example (two sequences with different lengths are concatenated end to end; reuse `deq_q` / `deq_k` / `deq_v` from the preceding example):

```python
q = torch.randint(-128, 128, (384, 2, 128), dtype=torch.int8).npu()
k = torch.randint(-128, 128, (512, 1, 128), dtype=torch.int8).npu()
v = torch.randint(-128, 128, (512, 1, 128), dtype=torch.int8).npu()
output, lse = npu_flash_atten_hif8_fullquant(
    q, k, v, deq_q, deq_k, deq_v,
    softmax_scale=1.0 / math.sqrt(d),
    mask_mode=0,
    layout="TND",
    seqused_q=torch.tensor([256, 128], dtype=torch.int32).npu(),
    seqused_kv=torch.tensor([384, 128], dtype=torch.int32).npu(),
    return_softmax_lse=True,
)
# output: [384, 2, 128], torch.bfloat16
# lse:    [2, 384],      torch.float32   (AscendC convention: TND is (N, T))
```

## API Description

### `npu_flash_atten_hif8_fullquant()`

`query` through `descale_v` can be passed by position, and the remaining parameters can be passed only by name.

| Parameter | Type | Default Value | Description |
| :--- | :--- | :---: | :--- |
| `query / key / value` | int8 | — | HIF8 code elements, organized by `layout` |
| `descale_q / descale_k / descale_v` | float32 Tensor | — | Per-tensor dequantization scalars (1 element); must be finite and positive |
| `p_scale` | float32 Tensor | `None` | P quantization scale; `None` is equivalent to 1.0 |
| `softmax_scale` | float | `None` | softmax scaling; `None` is equivalent to 1.0; the composite value with `descale_q` and `descale_k` must be positive |
| `mask_mode` | int | `0` | `0`: full attention, `3`: bottom-right aligned causal |
| `layout` | str | `"BNSD"` | `BNSD` / `BSND` / `TND` |
| `seqused_kv` | int32/int64 Tensor | `None` | Required for TND; optional for dense layouts |
| `seqused_q` | int32/int64 Tensor | `None` | Optional for TND; if omitted and the total number of Q tokens matches the total KV length, `seqused_kv` is reused |
| `return_softmax_lse` | bool | `False` | Returns FP32 LSE when true |

Returns `output`, or `(output, lse)` when `return_softmax_lse=True`. LSE follows the AscendC output convention: `(N, T)` for TND and `(B, N, S)` for BNSD/BSND.

- For BNSD/BSND, the batch is given by a 4D tensor, and `seqused_kv` specifies the valid KV length per batch; the physical batch stride is always computed based on the padded storage token count.
- For TND, Q/K/V are token-major `[T, N, D]`, and the sum of `seqused_*` must not exceed the corresponding token storage length.
- The composite QK scale `softmax_scale · deqQ · deqK` must be positive; the entry raises `ValueError` for non-positive values (AscendC likewise only requires `softmax_scale > 0`). This value is folded into the softmax as a compile-time constant and is used for masked-row sentinel scaling; when it is greater than 1, the FP32 sentinel saturates to `-inf`, and fully masked rows are still zeroed with the initial value `NEG_MAX`. Extremely large values are constrained by the FP32 representation range of logits, consistent with AscendC.
- When inputs violate the constraints, the entry raises `TypeError` / `ValueError`; see [hif8_check.py](hif8_check.py).

## Precision Test

Run the following in the repository root:

```bash
python -m pytest test/attention/flash_attn_hif8_fullquant/test_flash_atten_hif8_fullquant.py -v
```

- **26 NPU precision test cases**: BNSD/BSND/TND, MHA/GQA (including 10:1), causal, `p_scale`, LSE, ragged varlen, BSND multi-batch variable-length KV, composite QK scale>1 (including fully masked rows), tail blocks, and Flash Decode; new network/performance tiers cover MHA/GQA prefill, q4096/kv4096 MHA, and q2048/kv16384 GQA sampled prefill. Outputs are compared with the CPU golden (HIF8 P quantization, BF16 tolerances 0.08/0.15, allowing 2% of elements to exceed the tolerance), and the LSE tolerance is 5e-2.
- **29 CPU contract test cases**: dtype, layout, mask, D=128, GQA divisibility, K/V shapes, batch consistency, `seqused` out-of-bounds, scale validity, and the positive boundary of the composite QK scale; these cases run without an NPU.

## Performance Comparison

![HIF8 FlashAttention performance comparison](../../../docs/figures/flash_attn_hif8_fullquant.png)

The figure shows the per-call latency of 8 prefill cases, sorted by CANN built-in ASC latency in ascending order, covering MHA / GQA,
Q 1024~65336, and KV 2048~65336; Q1024 / KV2048 and Q1024 / KV8192 are network tiers, and Q2048 / KV16384 is a performance tier.
The speedup is CANN built-in ASC / DSL, and a value greater than 1 indicates that DSL is faster;
the latency unit is μs (median of msprof `task_time`, metadata pre-computed, LSE disabled; when Flash Decode is triggered on the DSL side, the device time of the combine kernel is included).
