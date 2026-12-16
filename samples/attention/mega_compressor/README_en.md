# mega_compressor

This is a compression operator based on CANNBotDSL, fusing KV/gate projection, softmax pooling, RMSNorm, and ring-cache write-back.

## Operator Introduction

For each complete compression group, compute along the token dimension:

```text
kv = x @ wkv.T
score = x @ wgate.T
pooled = sum(softmax(score) * kv)
output = RMSNorm(pooled, norm_weight, norm_eps)
```

| Feature and Constraint | Description |
| :--- | :--- |
| Optimized shapes | H=5120, D=512, B=1/4, plus B=2/3 with S=6/8 and BSH S=8192; cmp_ratio=1/2 |
| Decode / MTP | S=1/6/8, with acceptance start_pos=8192 |
| Prefill | S=8192, with acceptance start_pos=0 |
| Data type | BF16 for the fast path; FP32 for projection and state_cache |
| Layout | BSH `[B,S,H]` and packed TH `[T,H]` |
| state_cache | FP32 `[blocks,slots,1024]`, updated in place according to the block table |
| Supported architectures | NPU ARCH 3510; Decode is dispatched according to the Mix core capacity of the current stream, and dedicated prefill requires 32 Mix blocks |

The implementation is entirely in `mega_compressor.py`. Decode uses exclusive partials and fixed-order reduction, without atomicAdd; prefill also uses a fixed reduction order.

The normal entry uses DSL for input arrangement, device weight packing, and default metadata initialization. The general Decode directly reads valid input rows; the streaming path prepares tail blocks and writes the final output directly within the same Kernel, without zero-padding or copying the output through PyTorch. Passing contiguous NPU metadata can reuse existing Tensors; graph mode still completes preparation before capture.

The current implementation targets the explicit Layout APIs of the new CANNBotDSL 0.8:
`Buffer(mem_loc, dtype, make_layout(shape))` and
`RingBuffer(mem_loc, dtype, make_layout(shape), depth=...)`,
where `reinterpret` declares views through `layout=make_layout(shape)`.
Use `RingBuffer.next_write/next_read`, with copy formats derived from the Tensor layout,
and express the dual Vector sharding from L0C to UB through `partition(dim=0)`.
Cache lines are explicitly reshaped to 2D, and partial output copies use source views matching the target size.
The shape parameter API of the old `0.8.0+g905abe8` no longer applies; after replacing the wheel, recompile, warm up, and capture the graph again.

## Quick Start

Run in the repository root; first load the CANN environment and import `torch_npu`:

```python
import torch
import torch_npu
from samples.attention.mega_compressor.mega_compressor import mega_compressor, prepare_mega_compressor

B, S, H, D = 1, 8, 5120, 512
x = torch.randn(B, S, H, dtype=torch.bfloat16, device="npu")
wkv = torch.randn(D, H, dtype=x.dtype, device=x.device)
wgate = torch.randn_like(wkv)
gamma = torch.ones(D, dtype=x.dtype, device=x.device)
state = torch.zeros(B, 8, 2 * D, device=x.device)
blocks = torch.arange(B, dtype=torch.int32, device=x.device)
starts = torch.full((B,), 8192, dtype=torch.int32, device=x.device)

output = mega_compressor(
    x, wkv, wgate, state, cmp_ratio=2,
    state_block_table=blocks, start_pos=starts,
    norm_weight=gamma, norm_eps=1e-6,
)
```

To repeatedly execute complete BF16 BSH inputs, use `prepare_mega_compressor(...)`: the parameters are the same as above, but `gamma` is the fifth positional parameter. After preparation, just call the returned object; inputs, start positions, and the cache can be updated in place, while shapes, weights, and block mappings remain fixed. Prepare again after updating weights.

The Host queries the core resources of the current stream during construction, and the Kernel reads the block count from the actual launch and processes logical tasks in a loop. After modifying the device or stream core quota, reconstruct the Host/prepared object and capture the graph again.

| Parameter | Description |
| :--- | :--- |
| `norm_weight` | Optional `[512]`; returns only pooling when omitted, fuses RMSNorm when passed |
| `norm_eps` | Default `1e-20`; pass the actual model epsilon for network-wide use |
| `start_pos` | INT32 `[B]`, updated during inference; prepared prefill start positions must be aligned by ratio |
| `seqused` | Optional INT32 `[B]`, the number of valid tokens per request |
| `cu_seqlens` | Required INT32 `[B+1]` for TH, with a leading 0 and the last item T |
| `backend` | `auto`: automatic selection; `legacy`: general scheduling; `pr221`: forces the BSH dedicated path, requires `norm_weight`, and raises an error for unsupported parameter combinations |

When `norm_weight` is omitted and only pooling is performed, use `backend="auto"` or `backend="legacy"`.

The number of valid outputs per request is `(start_pos + seqused) // ratio - start_pos // ratio`. The BSH output capacity is `[B,ceil(S/ratio),512]`, and valid TH rows are arranged contiguously at the beginning. **With S=1, ratio=2, and an even start position, there is no valid output, and only the cache is updated.** The cache stores unnormalized KV/gate; an odd start position with ratio=2 reads the history of the preceding token.

## Network Integration

The single-file package uses `from mega_compressor.mega_compressor import ...`; `mega_compressor`, `prepare_mega_compressor`, `DecodePlan`, `pack_weights`, `THDecodeHost`, and `compile_args` are all imported from the same file. The original `fused*` and `legacy_execution` submodules are no longer retained.

TH calls in graph mode use `THDecodeHost`, which reads real-time metadata on the device; the model fast-path condition includes `total in (batch, batch * 6, batch * 8)`. The workspace is allocated through `DecodePlan().workspace_shape(total)`. Compilation and weight packing are completed before graph capture; after an upgrade, warm up and capture the graph again. The normal `mega_compressor` entry includes host validation and is not used for calls inside a decode graph.

B=2/3 supports S=6/8: BSH can use the normal entry and the prepared dedicated path; the total row count of TH must be B×6 or B×8, and lengths within requests can be adjusted through `cu_seqlens` and `seqused`. cmp_ratio=1/2 and runtime start positions such as 100000/100001 are supported.

B=2/3 also supports BSH S=8192 Prefill, which can use the normal entry and the prepared dedicated path with cmp_ratio=1/2; the dedicated path still requires 32 Mix blocks and start positions aligned by ratio.

Determinism assumes the same hardware, software, shapes, inputs, and initial cache, and bitwise consistency across compiler versions is not promised. Different requests must use independent cache blocks, and the same workspace/cache must not be written with overlapping ranges.

## Precision Test

```bash
pytest test/attention/mega_compressor/test_mega_compressor.py -v
```

Coverage includes B1/B4, S1/S6/S8/8192, and ratio=1/2, compared with the CPU golden, checking outputs, the complete cache, unwritten positions, TH ragged/odd start positions, and graph replay determinism. Performance comparison tools and original records are maintained separately and are not committed with the operator.

B2/B3 S6/S8 cases cover the BSH normal entry, prepared mode, the TH normal entry, and graph mode, and check long-context start positions, ragged lengths, empty requests, and cache wrapping.
B2/B3 BSH S8192 cases cover the normal entry, prepared mode, and ratio=1/2, as well as outputs, the complete cache, and graph replay determinism.

On 2026-10-28, on a single Ascend 950DT card with CANN `9.2.0-beta.2`, Python 3.12.15,
and `torch_npu 2.9.0.post8`, verification used
`cannbot_dsl-0.8.0-cp312-cp312-manylinux_2_28_x86_64.whl` from `dsl-whl.tar`: all 28 NPU cases passed,
and all 28 acceptance configurations and 4 legacy/general configurations compiled successfully.
The SHA256 of this wheel is `f9481b882b7290956cee09dfc3014ad1c62bba77c802288271ecfa0cf5359f99`.

On 2026-11-03, the review fix regression was completed with the same wheel and CANN environment: all 41 NPU cases passed.
Beyond the original 28 cases, new verifications covered FP16, odd start positions on the general path, default/CPU metadata, weight packing layouts,
BSH/TH non-contiguous inputs, and dedicated and general Decode when the stream is limited to 28 Cubes/56 Vectors.
Outputs, the complete cache, and unwritten positions were all compared with the CPU golden, and the original graph replay determinism checks continued to pass.

## Native Packaging

`mega_compressor` is registered in the operator catalog `catalog/operators.json` and the network catalog
`packaging/net/network.json`, which the Native builder reads directly.
Through `@export("mega_compressor")`, the packager collects the real weight packing, BSH Decode, TH Decode, and Prefill main computations, using CANNBotDSL 0.8; the export phase does not allocate NPU Tensors, does not execute Kernels, and does not query the core quota of the current card.

```bash
python packaging/native/build.py --operator mega_compressor
# Use --group ds41 to build the whole group
```

Default exports use BF16, B1/B4, R2, slots=8, cache_blocks=B, and norm_eps=1e-6:
S1/S6/S8 of BSH/TH Decode generate 28/32 Mix block variants respectively; BSH S8192 Prefill generates a 32 Mix block variant.
By default, BSH/TH variants with 28/32 Mix blocks for B2/B3, S6/S8, and R2 are also exported, along with the BSH variant with 32 Mix blocks for B2/B3, S8192, and R2; R1 can be exported through the profiles configuration described below.
NPU metadata must be contiguous and explicitly provided; the total row count of TH is B*S, and the content of cu/used/start/table can change dynamically within the graph.

For other configurations, point `CANNBOTDSL_DS41_PROFILES` to a JSON file and set `layout`, `batch`, `seq_len`, `ratio`, `slots`, `cache_blocks`, `norm_eps`, and `cube_cores` in the `mega_compressor` array. Unexported configurations fall back to JIT in Native `prefer` mode and raise an error in `require` mode. The FP16 general path, non-contiguous input arrangement, and default/CPU metadata initialization are currently not part of this Native export catalog.

On 2026-11-03, actual compilation of the default 28 Native variants and wheel building were completed; the installed wheel was also verified with 5 configurations containing additional cache blocks. After enabling Native `require`, the corresponding output and cache checks of BSH Decode, TH dynamic metadata/graph replay, and Prefill passed under 28/32 core configurations, recording 11 Native hits and 0 fallbacks.
