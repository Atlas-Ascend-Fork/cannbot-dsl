# IndexerPrologueK

`IndexerPrologueK` is the Indexer Key preprocessing operator implemented based on CANNBot-DSL. It sequentially completes matmul, RMSNorm, RoPE, MXFP4 quantization, and paged cache writing on the NPU.

## Computation Flow

```text
latent[T,H]
  -> BF16 GEMM: latent @ wk.T
  -> FP32 RMSNorm * norm_weight, *result rounded to BF16*
  -> *Perform adjacent-element-paired RoPE on the last Dr dimensions, result rounded to BF16*
  -> *Quantize every 32 elements into signed E2M1 and generate one UE8M0 scale*
  -> *Write to the paged cache according to* cache_index[T]
```

The implementation consists of two kernels on the same stream:

1. Cube kernel: Completes the BF16 projection.
2. Vector kernel: Fuses RMSNorm, RoPE, MXFP4 packing, and cache scatter writing.

The two kernels are compiled into one AOT pipeline that is cached by "model specification (H, D, Dr) + storage mode". `T` and the entire cache geometry (block count, slot count, and strides of dimensions 0/1) are dynamic `Dim` contract axes: any `T`/cache shape under the same model specification reuses the same binary, and recompilation is triggered only when the model specification or storage mode changes.

## Python API

```python
from indexer_prologue_k import indexer_prologue_k

result = indexer_prologue_k(
    latent,
    wk,
    norm_weight,
    rope_sin,
    rope_cos,
    k_cache,
    cache_index=cache_index,
    storage_mode=storage_mode,
    norm_eps=norm_eps,
    combined_block_size=-1,
)
```

The operator updates `k_cache` in place and returns the same tensor. `k_scale_cache` is an optional parameter with the default value `None`. `cache_index`, `storage_mode`, and `norm_eps` are required keyword-only parameters.

When `cache_index[t] == -1`, the corresponding token is not written to the cache. If multiple tokens point to the same location, writes follow the input order, and the result of the last token takes effect.

## Inputs and Layouts

| Parameter | dtype / format | Shape and Meaning |
|---|---|---|
| `latent` | BF16 / ND | `[T,H]`, input hidden states |
| `wk` | BF16 / FRACTAL_NZ | `[D,H]`, projection weight |
| `norm_weight` | FP32 / ND | `[D]`, RMSNorm weight |
| `rope_sin` | FP32 / ND | `[T,Dr]`, RoPE sine coefficients |
| `rope_cos` | FP32 / ND | `[T,Dr]`, RoPE cosine coefficients |
| `k_cache` | UINT8 / ND | Quantized E2M1 data; the concrete shape is determined by the storage mode |
| `k_scale_cache` | UINT8 / ND or `None` | Optional standalone UE8M0 scale cache in mode 0 |
| `cache_index` | INT64 / ND | `[T]`, flattened cache slots; `-1` indicates skipping |
| `storage_mode` | `int` | `0`: data and scale are separated; `1`: combined cache |
| `norm_eps` | `float` | RMSNorm epsilon |
| `combined_block_size` | `int` | Combined size `G` of mode 1; ignored in mode 0 |

Except for `wk`, all other tensors use the ND format. The Python wrapper does not re-validate input dtypes, and callers should follow the preceding API contract.

Specification constraints:

- `T > 0`.
- `H` is a multiple of 16 to satisfy the FRACTAL_NZ layout requirement.
- `D` is a multiple of 32 to satisfy the MXFP4 block-32 quantization requirement.
- `0 < Dr <= D`, and `Dr` is even.
- All input tensors reside on the same NPU device.
- `k_cache` and `k_scale_cache` in mode 0 support non-contiguous views of dimension 0; other dimensions keep the standard ND row layout.

## Cache Storage Modes

### Mode 0: Data and Scale Separation

```text
k_cache:       [block_num, block_size, 1, D/2]
k_scale_cache: [block_num, block_size, 1, D/32] *or* None
```

`k_cache` stores E2M1 data. When `k_scale_cache` is passed, UE8M0 scales are written to a standalone cache; when `None` is passed, only E2M1 data is written and the scale cache is not accessed.

### Mode 1: Combined cache

```text
G = combined_block_size
k_cache: [block_num, block_size/G, 1, G*(D/2 + D/32)]
```

Each combined row holds `G` tokens: the first half stores `G` copies of E2M1 data contiguously, and the second half stores the corresponding `G` copies of UE8M0 scales contiguously. `combined_block_size` must be a positive number, and the second dimension of the cache must be constructed as `block_size/G`.

## Implementation Notes

- The launch core counts of the Cube/Vector kernels are queried through `get_effective_core_counts()` at each call and passed as runtime scalars: the baseline is the `torch.npu` device attributes, overlaid with the flow-control core quota of cannbotdsl `get_platform_info`; a query failure raises an error directly and does not fall back to fixed core counts.
- Post-processing promotes only the tail covered by RoPE to FP32, and the quantization stage directly reads the BF16 buffer after RoPE.
- Packed results use 32-byte aligned temporary rows to prevent short scales and unaligned combined row writes from overwriting adjacent data.
- Aligned E2M1 data segments use GM→UB→GM movement, and unaligned specifications use the safe path.
- UE8M0 scales use short DMAs with exact lengths.
- Mode 1 allocates AIVs by combined row; the same target row is always processed by one core in input order to ensure the last-write semantics of duplicate indexes.
- The cache keeps a four-dimensional ABI and completes addressing through TensorSpec strides; the strides of dimensions 0/1 are dynamic contract axes, so cache views with different strides need no tidying or copying and do not trigger separate compilation.

## Testing

Run all tests:

```bash
pytest test/attention/indexer_prologue_k/test_indexer_prologue_k.py -v
```

Tests cover the public API, CANN IR compilation, basic end-to-end computation, duplicate index semantics, and random specification generalization. Generalized specifications include:

- Different `T/H/D/Dr` values;
- mode 0 with/without `k_scale_cache`;
- `G=2/4/8/16` of mode 1;
- Different paging shapes and `cache_index=-1`;
- The large specification `H=7168,D=512,Dr=510`.

## Performance Collection

The performance script provides four typical scenarios: `decode`, `prefill`, `combined`, and `wide`. The script completes compilation and warm-up first and then executes the specified number of measurement calls:

```bash
msprof --aic-metrics=PipeUtilization --task-time=on --ai-core=on \
  python test/attention/indexer_prologue_k/profile_indexer_prologue_k.py \
  --case combined --repeat 20
```

The AOT compilation time of a new shape on the first run should not be counted in kernel performance. When analyzing results, focus on the `Task Duration` and PipeUtilization of each kernel.
