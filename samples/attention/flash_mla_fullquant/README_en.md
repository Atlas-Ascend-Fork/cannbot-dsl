# Flash MLA FullQuant

This is an FP8 E4M3 / HIF8 full-quantization MLA (Multi-Head Latent Attention) decode sample implemented based on CANNBot-DSL, targeting Ascend 950PR / 950DT. It covers two 8-bit full-quantization paths, FP8 E4M3 (`quant_mode=1`) and HIF8 (`quant_mode=0`), with `head_dim_qk=576`, `head_dim_v=512`, and 1 KV head.

## Operator Introduction

The computation process is as follows:

$$
S = (Q_{8} @ K_{8}^{T}) \cdot softmax\_scale \cdot deqQ \cdot deqK
$$

$$
P_{8} = cast_{8}(\exp(S - m)), \qquad O = acc \cdot deqV / l
$$

`m`, `l`, and `acc` are updated online per KV block; P is quantized back to 8-bit within the block before participating in PV. The V of MLA reuses the nope part of K, so `deqV = deqK`, and the API receives only one `k_descale`.

| Feature and Constraint | Description |
| :--- | :--- |
| Data type | Q / K cache: FP8 E4M3 or HIF8 (single byte); output: BF16; LSE: FP32 |
| Quantization | Q: per-token-head dynamic quantization; KV: per-tensor static quantization, with independent Q/K dequantization |
| D | QK = 576, V = 512, KV head = 1 |
| Layout | Q: `BSND` / `BNSD` / `TND` / `TND_NTD`; KV: `PA_BBND` / `PA_BNBD` (`PA_NZ` is not yet implemented); output: `BSND` / `BNSD` / `TND` / `NTD` |
| mask_mode | `0`: full attention; `3`: bottom-right aligned causal (analytical, does not read the content of `attn_mask`) |
| KV cache | Paged, addressed entirely by `block_table`, supporting arbitrary page reordering and page tail blocks |
| LSE | Optionally returns FP32 softmax LSE |
| Flash Decode | KV is automatically split by KV when KV ≥ 4096, and partial O/LSE is merged by the standalone `FdMergeKernel` |
| Tiling | M=64 dual tiles (default); `FLA_FULLQUANT_WIDE_M=1` uses a single M=128 tile and halves KV reads |
| Supported architectures | Ascend 950PR / 950DT |

This operator contains the following files:

- [flash_mla_fullquant_fp8.py](flash_mla_fullquant_fp8.py): FP8 E4M3 (`quant_mode=1`) entry, kernels, launchers, and the FD merge kernel.
- [flash_mla_fullquant_hif8.py](flash_mla_fullquant_hif8.py): HIF8 (`quant_mode=0`) implementation with the same structure as FP8.
- [golden_fp8.py](golden_fp8.py) / [golden_hif8.py](golden_hif8.py): standalone FP32 golden and case construction (real page reordering, both quant modes, causal, LSE).
- [flash_mla_fullquant_checker.py](flash_mla_fullquant_checker.py): entry scale contract (finite, positive, and valid composite qk_scale).

The implementation details are as follows:

- AIC: `S = Q @ K^T`, with the FP32 L0C arranged as `(M, S2)` (the KV axis serves as vector lanes); `softmax_scale * deqQ * deqK` is folded into the FP32 softmax.
- AIV: FP32 online softmax (per-row max/sum); P is packed into 8-bit in KV order using 4 `RegLayout` registers, restored to KV order through byte gather, written to the UB staging area in NZ layout, and published to the shared L1 P tile with one `mem_copy` per block.
- PV: 4 N bands of width 128 write to the same `(M, 512)` L0C block, with only 1 fixpipe per block; bmm2 directly reuses the K L1 slot already loaded by bmm1, eliminating one redundant 576×256 GM→L1 copy per block. KV keeps a 3-slot prefetch distance, and Q reduces to 1 slot.
- Page table addressing: `block_table` enters the kernel directly, and the wrapper does not densify the full KV; each page is copied in 16-row stripes.
- Layout: Q and the output of TND are read and written as head-major strided views, with a one-time permute before return; BSND/BNSD/TND_NTD are normalized on the wrapper side.
- Flash Decode: the host splits KV with pure arithmetic, and the main kernel writes FP32 partial `m/l/acc`; `FdMergeKernel` performs weighted merging based on `LSE_i` and outputs BF16 O and FP32 LSE. `FLA_FULLQUANT_FD_KGROUP` (1/2/4), `FLA_FULLQUANT_FD_ROW_SPLITS`, and `FLA_FULLQUANT_FD_MAX_SLICES` are adjustable.

## Quick Start

Load the actually installed CANN environment and ensure that CANNBot-DSL, PyTorch, and torch_npu are installed; run the following in the repository root:

```bash
source /path/to/Ascend/cann/set_env.sh
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
```

The following example builds an FP8 decode case with TND, 96 heads, and KV=512:

```python
import math

import torch
import torch_npu

from samples.attention.flash_mla_fullquant.flash_mla_fullquant_fp8 import (
    flash_mla_fullquant_fp8,
    flash_mla_fullquant_fp8_metadata,
)

torch.manual_seed(0)
B, Q_T, Q_N, D = 1, 1, 96, 576
KV, PAGE, NBLK = 512, 128, 4

# Q: per-token-head dynamic quantization
q_f32 = torch.randn(Q_T, Q_N, D) * 0.3
q_scale = 448.0 / q_f32.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
q = (q_f32 * q_scale).clamp(-448, 448).to(torch.float8_e4m3fn).npu()
q_descale = (1.0 / q_scale).squeeze(-1).npu()  # (Q_T, Q_N)

# KV: per-tensor static quantization; the V of MLA reuses the nope part of K
k_f32 = torch.randn(NBLK * PAGE, D) * 0.3
k_scale = torch.tensor([448.0 / k_f32.abs().max()])
k_cache = (k_f32 * k_scale).clamp(-448, 448).to(torch.float8_e4m3fn)
k_cache = k_cache.reshape(NBLK, PAGE, 1, D).npu()  # PA_BBND: (Bn, Bs, 1, 576)
k_descale = (1.0 / k_scale).npu()  # (1,)

block_table = torch.arange(NBLK, dtype=torch.int32).reshape(B, NBLK).npu()
cache_seqlens = torch.tensor([KV], dtype=torch.int32).npu()

metadata = flash_mla_fullquant_fp8_metadata(
    cache_seqlens, Q_N, 1, 1, max_seqlen_q=Q_T, max_seqlen_kv=KV, layout_q="TND"
)

attn, lse = flash_mla_fullquant_fp8(
    q,
    k_cache,
    q_descale,
    k_descale,
    block_table,
    cache_seqlens,
    1,
    metadata=metadata,
    softmax_scale=1.0 / math.sqrt(512),
    mask_mode=0,
    max_seqlen_q=Q_T,
    max_seqlen_kv=KV,
    layout_q="TND",
    layout_kv="PA_BBND",
    layout_out="TND",
    return_softmax_lse=True,
)
# attn: (Q_T, Q_N, 512), bfloat16
# lse:  (Q_N, Q_T),      float32
```

HIF8 uses the same API set; the entry is imported from `flash_mla_fullquant_hif8`, `quant_mode=0`, and the dtype of the Q/K cache is HIF8 (the local torch_npu can carry code elements in the equal-width `int8`, generated with `torch_npu._C._cd.cast_to_fp8(..., DType.hifloat8)`):

```python
from samples.attention.flash_mla_fullquant.flash_mla_fullquant_hif8 import (
    flash_mla_fullquant_hif8,
)

attn, lse = flash_mla_fullquant_hif8(
    q_hif8,
    k_cache_hif8,
    q_descale,
    k_descale,
    block_table,
    cache_seqlens,
    0,
    softmax_scale=1.0 / math.sqrt(512),
    mask_mode=0,
    layout_q="TND",
    layout_kv="PA_BBND",
    layout_out="TND",
    return_softmax_lse=True,
)
```

## API Description

### `flash_mla_fullquant_fp8_metadata()` / `flash_mla_fullquant_hif8_metadata()`

```python
flash_mla_fullquant_fp8_metadata(
    cache_seqlens, num_heads_q, num_heads_kv, quant_mode, *,
    cu_seqlens_q=None, seqused_q=None,
    max_seqlen_q=-1, max_seqlen_kv=-1,
    head_dim_qk=576, head_dim_v=512,
    mask_mode=0, layout_q="BSND",
) -> Tensor[int32]
```

Returns an int32 bundle: row 0 is the header `[B, Q_N, tasks, quant_mode, mask_mode, layout_q_code, cores]`, rows 1~4 are tile metadata, and rows 5~6 are the per-core task ranges. `flash_mla_fullquant_fp8` / `flash_mla_fullquant_hif8` can directly reuse this result and skip host-side recomputation.

### `flash_mla_fullquant_fp8()` / `flash_mla_fullquant_hif8()`

```python
flash_mla_fullquant_fp8(
    q, k_cache, q_descale, k_descale,
    block_table, cache_seqlens, quant_mode, *,
    cu_seqlens_q=None, seqused_q=None, attn_mask=None,
    metadata=None, head_dim_v=512, softmax_scale=None,
    mask_mode=0, max_seqlen_q=-1, max_seqlen_kv=-1,
    layout_q="BSND", layout_kv="PA_BNBD", layout_out="BSND",
    return_softmax_lse=False,
) -> (attn_out, softmax_lse)
```

| Parameter | Type | Default Value | Description |
| :--- | :--- | :---: | :--- |
| `q` | FP8 / HIF8 Tensor | — | Q, organized by `layout_q`, with the last dimension 576 |
| `k_cache` | FP8 / HIF8 Tensor | — | Paged KV cache, organized by `layout_kv` |
| `q_descale` | FP32 Tensor | — | Per-token-head dequantization factor, with the shape following `layout_q` |
| `k_descale` | FP32 Tensor | — | Per-tensor dequantization factor, with the shape `(1,)` |
| `block_table` | int32 Tensor | — | Mapping from logical pages to physical pages, `(B, max_blocks)` |
| `cache_seqlens` | int32 Tensor | — | Valid KV length of each batch, `(B,)` |
| `quant_mode` | int | — | `0`: HIF8, `1`: FP8 E4M3 |
| `cu_seqlens_q` | int32 Tensor | `None` | Cumulative lengths of variable-length Q for TND |
| `seqused_q` | int32 Tensor | `None` | Number of Q rows actually output for each batch |
| `attn_mask` | int8 Tensor | `None` | Required when `mask_mode=3`, with the shape `(2048, 2048)` |
| `metadata` | int32 Tensor | `None` | Return value of `flash_mla_fullquant_fp8_metadata` / `flash_mla_fullquant_hif8_metadata` |
| `softmax_scale` | float | `None` | Default `1/sqrt(512)` |
| `mask_mode` | int | `0` | `0`: full attention, `3`: bottom-right aligned causal |
| `layout_q` | str | `"BSND"` | `BSND` / `BNSD` / `TND` / `TND_NTD` |
| `layout_kv` | str | `"PA_BNBD"` | `PA_BBND` / `PA_BNBD` (`PA_NZ` is not yet implemented) |
| `layout_out` | str | `"BSND"` | `BSND` / `BNSD` / `TND` / `NTD` |
| `return_softmax_lse` | bool | `False` | Returns FP32 LSE when true |

Returns `attn_out`, or `(attn_out, softmax_lse)` when `return_softmax_lse=True`. LSE follows the official convention: `(B, Q_N, Q_S)` for `BSND` / `BNSD`, and `(Q_N, Q_T)` for both `TND` / `NTD`.

When inputs violate the constraints, the entry raises `TypeError` / `ValueError`: `q_descale` / `k_descale` must be finite and positive, and `softmax_scale * k_descale` must also be finite and positive (see [flash_mla_fullquant_checker.py](flash_mla_fullquant_checker.py)).

## Precision Test

Run the following in the repository root:

```bash
python -m pytest test/attention/flash_mla_fullquant -v
```

The criteria are aligned with the AscendC implementation:

```text
abs(err) <= 0.02 + 0.01 * |ref|  *bad-point ratio* <= 0.5%
LSE: abs(err) <= 0.05
*Fully masked rows*: out = 0, LSE = +inf
```

- **58 official API test cases (FP8 38 + HIF8 20)**: decode, page table reordering, page tail, multi-batch variable-length KV, multi-head / multi-token, causal, four Q layouts, FD splitting, LSE switch, metadata reuse, scale contract, and parameter validation, all passing; HIF8 adds network/typical/performance tiers: 16/32-slice FD with KV 4096~131072, B4/B8 MTP, and BSND/BNSD/PA_BNBD/NTD layout tiers.
- **Random generalization 5000/5000** (5000 cases each for FP8 and HIF8): four categories, flat / causal / layout / large; FP8 worst max_err is 4.60e-04, HIF8 worst max_err is 5.51e-03, and bad counts are all 0.
- **High-risk generalization 48/48**: KV 2049~65536, FD 16/32 slices, wide tiles, causal, LSE disabled, multiple layouts, and page disorder.

The test requires a real NPU; the golden is a standalone FP32 implementation that includes real page reordering, both quantization modes, causal, and LSE, and does not depend on the operator under test. Verified environment: CANNBot-DSL 0.8.2, CANN 9.3.0, and torch_npu 2.10.0.

## Performance Comparison

![Flash MLA FullQuant(DSL) and Flash MLA FullQuant(CANN built-in ASC) performance comparison](../../../docs/figures/flash_mla_fullquant.png)

The figure shows the main kernel latency of 5 decode cases, sorted by CANN built-in ASC latency in ascending order, covering
FP8 (KV 10240~65536), FP8 MTP (Q=2), and HIF8 32-slice FD.
The speedup is CANN built-in ASC / DSL, and a value greater than 1 indicates that DSL is faster;
the latency unit is μs (median of msprof `task_time`, metadata pre-computed, LSE disabled, excluding `FdMergeKernel` and end-to-end overhead).

## File Description

| File | Description |
| :--- | :--- |
| `flash_mla_fullquant_fp8.py` | FP8 E4M3 implementation (`quant_mode=1`), including metadata, the main operator, and the FD merge kernel |
| `flash_mla_fullquant_hif8.py` | HIF8 implementation (`quant_mode=0`), with the same structure as FP8 |
| `golden_fp8.py` / `golden_hif8.py` | Standalone FP32 golden and case construction |
| `flash_mla_fullquant_checker.py` | Entry scale contract (finite, positive, and valid composite qk_scale) |
| `test/attention/flash_mla_fullquant/` | Precision test cases (one file each for FP8 / HIF8) |
