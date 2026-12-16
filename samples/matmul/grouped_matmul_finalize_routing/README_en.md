# GroupedMatmulFinalizeRouting (MX, Ascend 950PR/DT)

A fusion operator of GroupedMatmul and MoeFinalizeRouting (MXFP8 quantization), supporting Ascend 950PR/950DT.

## Functions

```
1) MX dequantized grouped matrix multiplication (per expert g, row window from groupList):
     gmm_out[i, :] = dequant(x1)[i, :] @ dequant(x2)[g]  (FP32 accumulation, bias through BT)
2) Routing combine (scatter-add): y[rowIndex[i], :] += logit[i] * gmm_out[i, :]
3) Shared expert fusion:          y[off:off+len, :] = sharedInputWeight * sharedInput
                                  (the other rows of y are cleared to zero)
```

Implementation highlights:
- AIC-side MX MMAD (`copy_options(mx_scale=...)` paired E8M0 + `matmul(mx_mode=True)`),
  L0C FP32 accumulation, and bias through the BT path;
- FIXPIPE drain L0C→UB cross-core handoff (`partition(dim=0)` split-M with dual destinations);
- AIV-side per-row logit multiplication + `copy_options(atomic_add=True)` MTE3 atomic add (non-deterministic by default);
- y initialization (zeroing + shared expert write) is completed by the wrapper on the same stream, and stream ordering guarantees
  it happens before all atomic adds.

## API

Function prototype (parameters after `*` can only be passed by keyword):

```python
def grouped_matmul_finalize_routing(
    x1,               # (m, k)  FP8 E4M3FN / E5M2
    x2,               # (e, k, n) FP8 E4M3FN / E5M2 (non-transposed, k-major)
    scale,            # (e, ceil(k/64), n, 2) E8M0 (stored as uint8 / float8_e8m0fnu)
    pertoken_scale,   # (m, ceil(k/64), 2)    E8M0
    group_list,       # (e,) INT64 (two modes: cumsum/count)
    logit,            # (m,) FP32
    row_index,        # (m,) INT64, values in [0, batch)
    bias=None,        # (e, n) BF16, optional
    shared_input=None,        # (bsdp, n) BF16, optional
    *,
    shared_input_weight=1.0,  # float
    shared_input_offset=0,    # int, 0 <= off, off+len <= batch
    group_list_type=1,        # 0: cumsum, 1: count
    out=None,                 # (batch, n) FP32, can be passed for reuse (cleared and rewritten)
    batch_size=None,          # inferred from row_index.max()+1 when out/batch_size are omitted
    validate=True,            # skips the row_index range check when False, in which case out or batch_size must be given
): ...
```

Call sample:

```python
from grouped_matmul_finalize_routing import grouped_matmul_finalize_routing

y = grouped_matmul_finalize_routing(
    x1, x2, scale, pertoken_scale, group_list, logit, row_index,
    group_list_type=1,
)
```

Fixed semantics: the output is always FP32; `rowIndex` is only INT64; `transposeX1` is always false;
the sum of groupList is ≤ m (extra x1 rows are ignored). M=0 / N=0 / empty group / E8M0=0x00 are supported.

## Kernel Structure (MIX AIC:AIV = 1:2, single forward cross-core edge)

```
[Host/wrapper] y initialization (zero + shared×w)
        ↓ stream order
[AIC] GM→L1(data + paired scale)→L0A/L0B(mx_scale)→MMAD(mx_mode, bias=BT)→L0C
        ═ fixpipe L0C→UB, partition(dim=0) split-M, depth=2 ═►
[AIV×2] full half-region traversal (cv_ub)→vmuls(logit)→out_ub→per-row MTE3 atomic add→y(GM)
```

- tile: `base_m=128, base_n=256, base_k=128`. `k_l1` takes the largest step by the L1 budget (≤4 for streaming,
  and ≤3 by the remaining budget in full_load mode);
- scheduling: the **contiguous segments** of the global tile stream are blocked (segments differ by at most 1 tile to keep load balance), and AIC/AIV iterate
  the same sequence (paired by ring FIFO). In full_load mode, all n-tiles of the same (g, m-tile) land on the same core,
  and the A panels and paired scales stay resident in L1 for reuse across n-tiles (enabled when k is a multiple of 64 and L1 can hold them);
- tail blocks: the M tail is padded to 32 (fractal halving + slot capacity), and the N/K tails are trimmed by the actual extent.
  The K tail of B is cleared to zero by `cube_fill_l1_zero` (data annihilated by finite scale);
- **AIVs always traverse the complete half-region** (empty half-regions also produce the consumption handshake; otherwise the cross-core ring deadlocks).

## Accuracy

CPU golden (torch, `E8M0 = 2^(byte-127)`, independent of the kernel implementation).
FP32 output, with `rtol=atol=2e-2`.

Tests are in `test/matmul/grouped_matmul_finalize_routing/`, with 17 forward accuracy cases in total,
organized by four dimensions. Shapes all take real MoE business scales (routing row count = token count × top-k):

| Dimension | Count | Cases |
| :-- | :--: | :-- |
| Normal scenarios | 4 | count / cumsum group_lists, E4M3 / E5M2 / mixed dtypes, bias, shared expert fusion, and the `out=` + `validate=False` fast path (out-of-order destination rows) |
| Network shapes | 3 | Mixtral-style up projection (1024 tokens × top-2), DeepSeek-style down projection + shared expert (1024 tokens × top-8, hidden 7168), and 8-token decode |
| Typical shapes | 7 | 3k-level M/N/K tail blocks, unbalanced routing (empty experts + padding rows beyond the total group count), `E8M0=0x00` scales, degenerate routing with only the shared expert, M=0 (only shared expert output), N=0, and a single expert |
| Performance shapes | 3 | prefill down / up projections (32768 / 16384 routing rows) and 512-routing-row decode, marked `slow` |

## Performance Data

The performance comparison between this sample and the built-in `aclnnGroupedMatmulFinalizeRoutingV3`
on generalized cases such as decode / prefill / tail blocks (M 512~32768, K 2048~7168,
E 8~256) is as follows: the geometric mean shows DSL 1.23× faster, with most cases
better (up to 1.58×, and 0.83× in extremely unbalanced grouping scenarios). The figure shows DSL-favored cases with similar times
(decode / single expert / tail blocks). AI Core Kernel
Task Duration is collected with msprof. Each case warms up once and repeats 15 times, taking the minimum. The DSL side includes the y zeroing
kernel. The figure excludes compilation, Launch, synchronization, and input construction time.

![grouped_matmul_finalize_routing_perf_compare](../../../docs/figures/grouped_matmul_finalize_routing.png)
