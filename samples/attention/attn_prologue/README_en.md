# attn_prologue

An MXFP8 attention prologue fusion operator based on CANNBotDSL, targeting Ascend 950PR&950DT series products.
A single MIX kernel completes QA/KV projection, RMSNorm, QR dynamic quantization, QB projection, tail RoPE, and KV cache write-back.
The fixed production dimensions are `(H,R,D,Dr)=(5120,1280,512,64)`. The Q head count `N` supports 16 and 64, and `T=batch*sequence` generalization supports both decode and prefill.

## Description

The input is computed along the Q and KV branches. In the following, `Deq` denotes logical dequantization combined with E8M0 scales,
`Quant32` denotes dynamic quantization where every 32 elements along the feature axis share a scale, and `@` denotes matrix multiplication:

```text
X = Deq(x, descale_x)
qa = X @ Deq(wqa, descale_wqa).T                         # [T,R]
kv = X @ Deq(wkv, descale_wkv).T                         # [T,D]

qr_norm = RMSNorm(qa, norm_weight_qr)                     # FP32
qr_bf16 = BF16(qr_norm)                                  # [T,R]
qr_fp8, descale_qr = Quant32(qr_norm)                    # for QB and downstream operators
q_proj = Deq(qr_fp8, descale_qr) @ Deq(wqb, descale_wqb).T    # [T,N*D]
q = BF16(TailRoPE(reshape(q_proj, [T,N,D])))

kv_rope = TailRoPE(RMSNorm(kv, norm_weight_kv))
kv_payload, kv_scale = QuantKV32(kv_rope)              # one BF16 scale per 32 elements
kv_cache[cache_index[t] // BS, cache_index[t] % BS, 0, :] =
    concat(ByteView_uint8(kv_payload[t]), ByteView_uint8(kv_scale[t]))
```

The Cube executes the three matrix multiplications; the Vector performs reduction, normalization, quantization, and RoPE.
The device matrix multiplication directly consumes FP8 payloads and scales and uses FP32 intermediate accumulation.
The input of QB is the quantized QR. KV uses one BF16 scale per 32 elements, and the payload and scale are written to the cache together.
The operator returns `(q, qr_bf16, qr_fp8, descale_qr)`. Other operators perform the subsequent attention computation.

### RMSNorm and Dynamic Quantization

RMSNorm computes the complete feature row of each token independently and does not subtract the mean. The row width is R for QA and D for KV:

```text
RMSNorm(v, gamma)[j] = v[j] * gamma[j] / sqrt(mean(v^2) + norm_eps)
```

Each group of 32 QR elements shares a scale derived from its maximum absolute value.

```text
amax = max(abs(group))
a = max(amax, 1e-4)
s0 = a * (1/448)
scale = ceil_pow2(s0)                 # smallest power of 2 not less than s0
payload = E4M3FN(clamp(group / scale, -448, 448))
encoded byte of scale = exponent(scale) + 127
```

`ceil_pow2` is implemented with FP32 exponent/mantissa bits (rounding up) and does not depend on the log2 boundary. For an all-zero group, the lower bound of `a` gives a scale of `2^-22` (E8M0 byte 105) and an all-zero payload. E4M3FN conversion uses round-to-nearest-even.
Adjacent scales are stored in pairs, so R elements per row correspond to a `[R/64,2]` scale.

### KV Cache Quantization and Row Layout

Each token vector of KV is grouped every 32 elements along the D axis (16 groups in total for D=512), and each group uses an independent BF16 scale:

```text
a = max(amax, 1e-4)                          # amax=max(abs(group)), FP32
s0 = a * (1/448)                             # FP32
s_bf16 = ceil_pow2(s0)                       # smallest power of 2 not less than s0, stored in BF16
s_used = bf16_to_fp32(s_bf16)
payload = E4M3FN(clamp(group / s_used, -448, 448))
```

`ceil_pow2` is implemented with FP32 exponent/mantissa bits (rounding up) and does not depend on the log2 boundary. For all-zero groups, the lower bound raises `amax` to `1e-4`, so the scale is not 0 and the payload is all 0. This follows the original `round_scale=True` semantics of the network.

Each cache row is fixed at 544 bytes:

```text
Bytes 0..511    : E4M3FN payload, in group=32 order
Bytes 512..543  : 16 BF16 scales (little-endian, 2 bytes), in group order
```

Groups 0..13 are quantized before RoPE. Groups 14 and 15 (elements 448..511) are quantized after tail RoPE.

### Tail RoPE

Each head of Q and the KV vector keep the first `D-Dr` dimensions, and only the last Dr dimensions are transformed. The position table has the full width `[T,Dr]` (the input can be `[T,1,1,Dr]`). cos/sin are taken by adjacent pairs `(2i, 2i+1)`, and the output keeps the interleave arrangement:

```text
out[2*i]   = z[2*i] * cos[t,2*i]   - z[2*i+1] * sin[t,2*i]
out[2*i+1] = z[2*i+1] * cos[t,2*i+1] + z[2*i] * sin[t,2*i+1]
```

The API directly receives the normal sin table, so the caller does not need to add negative signs in advance. The position table of the same token is broadcast to all Q heads. The sliding window layer uses `cos_sin["win"]`, and the compressed attention layer uses `cos_sin["comp"]`.

## Prototype

```python
from samples.attention.attn_prologue import attn_prologue, pack_attn_prologue_weights

# Pack once when loading weights. You can then pass None for wqb.
packed_wqb = pack_attn_prologue_weights(wqb)
q, qr_bf16, qr_fp8, descale_qr = attn_prologue(
    x, wqa, wqb, wkv,
    descale_x, descale_wqa, descale_wqb, descale_wkv,
    norm_weight_qr, norm_weight_kv,
    rope_sin, rope_cos, cache_index, kv_cache,
    norm_eps=1e-6, packed_wqb=packed_wqb,
)
```

Inside the repository, import from `samples.attention.attn_prologue`. To use this operator alone, add `samples/attention` to `PYTHONPATH` and use `from attn_prologue import attn_prologue`. A process fixes one source package name so that the Torch registration and compilation cache can be reused. After you install the Native wheel, import from `ops.attn_prologue`.
All three packages export `attn_prologue`, `export_attn_prologue`, `pack_attn_prologue_weights`, and `NetworkAttnPrologue`. Use `attn_prologue` to run the operator and `export_attn_prologue` to collect Native AOT compilation requests. When loading weights, you can use `torch_npu.npu_format_cast(weight, 29)` to convert `wqa`, `wqb`, and `wkv` on the NPU to FRACTAL_NZ.

## Parameters and Constraints

`T=batch*sequence` is the number of flattened tokens. `H=5120`, `R=1280`, `D=512`, and `Dr=64`. The Q head count `N` supports only 16 and 64 and is derived from the output width of `wqb` or `descale_wqb`, divided by D.
`P` is the number of cache pages, and `BS` is the number of token slots per page. The caller specifies both.
The tables show logical shapes. NZ changes only the physical layout and does not change the logical matrix orientation of the weights.

| Input | Shape | dtype / Layout | Description |
|---|---|---|---|
| `x` | `[T,H]` | E4M3FN or BF16 / ND | token input features, with `descale_x=None` for BF16 |
| `wqa` | `[R,H]` | E4M3FN / NZ | first Q projection weight |
| `wqb` | `[N*D,R]` | E4M3FN / NZ or `None` | optional when `packed_wqb` is supplied |
| `wkv` | `[D,H]` | E4M3FN / NZ | KV projection weight |
| `descale_x` | `[T,H/64,2]` | E8M0 / ND or `None` | grouped scales for FP8 input |
| `descale_wqa` | `[R,H/64,2]` | E8M0 / ND | grouped scales of the QA weight |
| `descale_wqb` | `[N*D,R/64,2]` | E8M0 / ND | grouped scales of the QB weight |
| `descale_wkv` | `[D,H/64,2]` | E8M0 / ND | grouped scales of the KV weight |
| `norm_weight_qr` | `[R]` | FP32 / ND | RMSNorm weight of QR |
| `norm_weight_kv` | `[D]` | FP32 / ND | RMSNorm weight of KV |
| `rope_sin`, `rope_cos` | `[T,Dr]` each | FP32 / ND | position transformation coefficients per token |
| `cache_index` | `[T]` | INT64 / ND | flattened cache slots to update |
| `kv_cache` | `[P,BS,1,544]` | UINT8 / ND | cache updated in place, row width 544 |
| `norm_eps` | scalar | host real number | finite positive number, defaults to `1e-6`, shared by both branches |

E4M3FN and E8M0 correspond to `torch.float8_e4m3fn` and `torch.float8_e8m0fnu` respectively.
Inputs and weights share one scale per 32 payloads along the last dimension. A finite E8M0 encoded byte b corresponds to `2^(b-127)`, where `b=0..254`. Old `int8`/`uint8` encoded carriers should restore the FP8 dtype through `.view(...)`. Do not replace byte reinterpretation with numeric conversion.

| Output | Shape | dtype | Description |
|---|---|---|---|
| `q` | `[T,N,D]` | `torch.bfloat16` | final Q after QB projection and tail RoPE |
| `qr_bf16` | `[T,R]` | `torch.bfloat16` | BF16 result after RMSNorm |
| `qr_fp8` | `[T,R]` | `torch.int8` | E4M3FN payload bytes used by QB |
| `descale_qr` | `[T,R/64,2]` | `torch.int8` | E8M0 encoded bytes of the internal MXFP8 quantization |
| In-place update `kv_cache` | `[P,BS,1,544]` | `torch.uint8` | payload 512B + 16×BF16 scales, rewrites only the hit slots |

Both `attn_prologue` and `prepared.run` return four tensors. The last two expose the first T rows of the buffers consumed by QB.
BF16 conversion and MXFP8 quantization both use the FP32 RMSNorm output. Quantizing `qr_bf16` again can change the rounding.
Downstream operators using the same quantization rule can reinterpret the bytes without a copy.

```python
qr_pair = (qr_fp8.view(torch.uint8), descale_qr.view(torch.float8_e8m0fnu))
```

For an E4M3FN tensor, use `qr_fp8.view(torch.float8_e4m3fn)`.
KV does not return additional scales, nor does it return separate K and V tensors.

- All input tensors must be logically contiguous and on the same NPU. Set the corresponding current device before the call. ND corresponds to format 0 or 2, and NZ corresponds to format 29.
- H, R, and D must be multiples of 64. N must be 16 or 64. Dr must be positive and a multiple of 16, satisfying `Dr <= 64` and `Dr <= D/2`. The complete acceptance scope is T generalization over the preceding fixed production dimensions.
- The last dimension of `kv_cache` must equal `D + (D/32)*2` (544 for D=512). Missed slots must remain unchanged byte by byte.
- `x[t]`, the position tables, and `cache_index[t]` must correspond to the same token. The operator does not infer the position or the owning sequence from T.
- The caller must ensure `0 <= cache_index[t] < P*BS` and that a single call contains no duplicate slots. The host side validates only metadata and does not read device index values. Missed slots keep their original bytes unchanged.
- The public entry automatically selects tiling and queries the platform core count, and accepts the optional keyword arguments `norm_eps` and `packed_wqb`.

## Implementation Details

### First-call graph capture and Native AOT

The default `@export("attn_prologue")` covers 16 and 64 heads, FP8 and BF16 inputs, and dynamic T templates with upper bounds of 16, 32, 48, 64, 80, 96, 192, and 256.
Each template uses the symbolic dimension `TOKENS` for the actual token count and `CACHE_ROWS` for the flattened cache length `P*BS`. Changing T within a template or changing the page count reuses the same program.

Pack QB when loading weights. Each functional decode call launches one MIX kernel. Vector cores quantize BF16 inputs or copy FP8 payloads and scales, pad tail rows, and prepare RoPE tables. They reuse the UB slots for the later QA and KV reductions. Cube cores start projection after all Vector cores have published the input data. The runtime and the Native exporter share the same TensorSpec definitions.

Rebuild older Native artifacts for the target chip. Run these commands from the repository root.

```bash
python packaging/native/build.py --operator=attn_prologue --no-partial
python -m pip install --no-deps packaging/native/output/cannbot_dsl_ops-*.whl
```

Import from `ops.attn_prologue` to register the packaged binaries. Construct `NetworkAttnPrologue` at weight load time.
You can start the first decode with `torch.compile(net.compute_win_cache, backend="npugraph_ex", fullgraph=True, dynamic=False)` or call `compute_win_cache` inside `torch.npu.graph(...)` without an eager warmup. The graph memory pool manages the temporary buffers and outputs allocated during capture.

First-call capture requires the fixed production dimensions and the L1 reuse path with `1 <= T <= 256` and sufficient on-chip capacity. When these conditions are unmet, direct capture raises an error and eager execution uses a generic tiling if available.
Set `CANNBOTDSL_NATIVE_BINARY_MODE=require` to make missing binaries fail immediately.

Run the capture regression in a fresh process. It builds Native artifacts by default or uses the directory specified by `ATTN_PROLOGUE_NATIVE_DIR`.
The tests check Native hits, both input types and head counts, template boundaries, cache addresses and sizes, interleaved replay, input refresh, and the state retained by the network wrapper.

```bash
python -m pytest test/attention/attn_prologue/test_attn_prologue_capture.py -m npu -v
```

### Network integration and KV memory budget

The constructor packs the original `[K,N]` QB weight into panels and handles NZ padding and logical slices on the CPU. Each layer retains the NZ QA and KV weights, three sets of scales, a QB panel, and any FP32 gamma tensors that required conversion. The model can still use its QB weights for fallback. The wrapper can temporarily reconstruct a generic eager NZ weight from its panels.

Construct the window layers before sizing the KV cache. `memory_bytes()` counts each additional persistent storage allocation once, excluding the model's own buffers. With 64 heads and shared FP32 gamma tensors, this costs 52,715,520 bytes (50.2734 MiB) per layer, including 40 MiB for QB. Allocator alignment can raise the measured cost slightly. Account for temporary workspaces in the runtime peak.

```python
# Measure available_bytes after constructing the window layers.
# Only include unbuilt candidate layers with the same dimensions.
per_layer = max(backend.memory_bytes() for backend in window_backends)
count = min(len(candidate_layers), max(0, available_bytes - required_kv_bytes) // per_layer)
reserved_bytes = count * per_layer
kv_budget_bytes = available_bytes - reserved_bytes
```

With two window layers already built, 38 candidates, 2263 MiB free, and a 665 MiB minimum KV budget, 31 more layers fit for a total of 33. Construct only those wrappers and pack each layer once.

### Explicit preparation and compilation reuse

Create the prepared object outside capture. It binds static weights and reuses QA/KV workspaces. Pass the current inputs to each `run` to obtain independent outputs.
Dynamic templates accept `1 <= T <= plan.token_count`. Static templates require the original T.
The optional `qb_operand` accepts a prepacked panel. When `wqb=None`, `descale_wqb` determines the output width. The panel must match the expected shape, dtype, and device.

```python
from samples.attention.attn_prologue.attn_prologue import prepare_attn_prologue

prepared = prepare_attn_prologue(
    **net.projection_inputs(), token_count=16, rope_width=64, qb_operand=net.packed_wqb,
)
q, qr_bf16, qr_fp8, descale_qr = prepared.run(
    x_fp8, descale_x, rope_sin, rope_cos, cache_index, kv_cache, norm_eps=1e-6,
)
```

The compatibility form `prepare_attn_prologue(x=..., ...).run()` binds all inputs. Both forms allocate persistent buffers. Use the functional entry for direct capture.
The compilation cache retains program specifications and handles only. The launch receives the current stream's core quota as its final integer argument.
The Torch operator declares the in-place update of `kv_cache`, provides Fake/Meta shape inference, and passes scales as zero-copy UINT8 views across the dispatcher for `npugraph_ex` functionalization.

When passing NZ weights directly to `torch.compile(..., backend="npugraph_ex")`, use `options={"clone_input": False}` or mark static addresses with the internal `to_nz` helper during loading. This preserves the physical NZ layout. Provide the prepacked panel through `packed_wqb` before capture.

### Tiling and Data Reuse

All paths read the Cube core quota of the current NPU stream at each launch and pass it as the last integer argument of the host launch. Identical templates can reuse compiled programs under different quotas. The device side assigns tasks by the actual number of launched blocks. Existing L1 Native artifacts must be rebuilt with this signature.

The planner first tries L1 reuse and falls back to the generic path when conditions are not met or capacity is insufficient. At compilation, the generic path selects the stage A pipeline by the tiling of KV projection and QR post-processing, and selects the resident or streaming policy of stage B by `tiling.b_resident`. Each tiling generates one device entry, and the block count is set by the current stream quota at launch.

| Path | Selection Condition | Tiling and Reuse |
|---|---|---|
| L1 reuse | Fixed production dimensions and `1 <= T <= 256`; a prepacked QB panel or packable NZ weight is available and capacity checks pass | Uses 4 K partitions (`split_k=4`). Token blocks are aligned to 16 rows, with no more than 96 candidate rows. QA/KV share the resident X and L0A, A1/B reuse the L1/L0 channels, and QB uses pre-packed panels and weight prefetch. |
| Generic split-K | `T <= 256` and L1 reuse not adopted | Selects the number of K partitions by shape and capacity, including the 4-partition optimization. Each Cube outputs FP32 partial sums, which the Vector merges. |
| Generic split-T | `T > 256` | Assigns tasks mainly along the token axis. Large prefill uses a single K partition when capacity allows, reducing workspace and reduction overhead. |

In the generic path, `a1_window` keeps a wider X/scale window in L1 when capacity allows.
`b_resident` reuses QR/scales and RoPE tables by token block and uses double-slot weight prefetch across heads.
All candidates are checked for capacity, alignment, and the NZ grid. Internally padded rows serve only physical movement, and the public output still has T rows.

### Cube / Vector Pipeline and Synchronization

In the generic path, `branch` publishes QA first, then lets the Cube compute the KV projection while the Vector reduces and quantizes QR.
The two segments have `tiles_a1_kv` projection tasks and `ceil(token_count / bm_a2)` QR tasks respectively. At compilation, `branch` is selected if both sides can be assigned to multiple tasks; `shared` is selected if either side has only one task, merging QA/KV projection into one queue. This strategy reflects the tiling structure, and the actual time also depends on the launch quota.
For example, with H=1024, R=512, 16 heads, D=128, and Dr=32, both T=1 and T=128 have 16 QA tasks and 4 KV tasks. T=1 has only one QR block, so `shared` is selected. For T=128, `bm_a2=2` yields 64 QR blocks, so `branch` is selected.
After QR is ready, the Cube proceeds to QB, the Vector interleaves KV post-processing between the consumption of QB results, and the remaining KV tasks are completed at the end.
The L1 reuse path likewise allows QB to overlap with KV post-processing after QR is published.

Synchronization is set by data dependencies. The Cube publishes the projection workspace, and the Vector publishes QR/scales. Producer pipeline draining, same-type core rendezvous, and directed notifications ensure visibility.
Channels manage the production and consumption of L1/L0/UB buffer slots. After the RoPE tail block is assembled, `vmem_bar("vst_vld")` is retained to ensure the order of writing to UB before reading within the same VF. The actual overlap depends on the shape.

QA/KV partial sums are passed through the FP32 GM workspace. Let `work_rows=ceil(T/bm_a1)*bm_a1`. Then:

```text
ws_qa.shape = [work_rows * split_k, R]
ws_kv.shape = [work_rows * split_k, D]
workspace_bytes = 4 * work_rows * split_k * (R + D)
```

`prepared.workspace_bytes` counts only these two exchange areas, excluding outputs, padding buffers, and pre-packed weights.
Generic QA split-K uses compensated summation to reduce the impact of cancellation errors on RMSNorm and FP8 quantization; the L1 reuse path uses sequential summation.

### Code Location

| Module | Main Implementation |
|---|---|
| Tiling planning and path selection | [`make_tiling`](impl/attn_prologue_tiling.py) and [`run`](impl/attn_prologue_kernel.py); `prepared.plan` is kept as a compatibility diagnostic view |
| Physical parameter definitions | [Buffer preparation and compilation specifications](attn_prologue.py). The runtime reads the shape, dtype, and ND/NZ format of the actual tensors; AOT declares weight specifications based on the published template |
| Device entry classes | [`FunctionalL1ReuseAttnPrologueKernel`](impl/attn_prologue_kernel_l1_reuse.py) for functional calls and [`L1ReuseAttnPrologueKernel`](impl/attn_prologue_kernel_l1_reuse.py); `GenericBResident`, `GenericBStreaming` (shared), and `BranchBResident`, `BranchBStreaming` (branch) entries of [NonL1Reuse](impl/attn_prologue_kernel_non_l1_reuse.py) |
| QA/KV projection | Non-resident path [`_a1_tile`](impl/attn_prologue_kernel_non_l1_reuse.py) → `_mm_a`; L1 reuse path [`_resident_a_project`](impl/attn_prologue_kernel_l1_reuse.py) |
| QR partial sum reduction | Non-resident path `_acc_partial_qa`; L1 reuse path [`_acc_all_partials`](impl/attn_prologue_kernel_common.py) |
| QR RMSNorm and dynamic quantization | [`_quantize_qr` and `_pack_scale`](impl/attn_prologue_kernel_common.py) |
| QB projection and Q write-back | Non-resident path [`_stage_b`](impl/attn_prologue_kernel_non_l1_reuse.py); L1 reuse path [`_resident_b_cube`](impl/attn_prologue_kernel_l1_reuse.py) |
| KV reduction, post-processing, and write-back | Non-resident path `_service_kv`; L1 reuse path [`_reduce_normalize_a`](impl/attn_prologue_kernel_l1_reuse.py); common [`_finish_kv_row`](impl/attn_prologue_kernel_common.py) |
| Tail RoPE and cross-stage publishing | Common [`_rope_pair` and `_publish_qr`](impl/attn_prologue_kernel_common.py); non-resident [`_publish_a1`](impl/attn_prologue_kernel_non_l1_reuse.py) |
| Public entries, compilation cache, and Native export | [`attn_prologue`, `compile_cached`, and `export_attn_prologue`](attn_prologue.py) |

## Network wrapper

Use `NetworkAttnPrologue` to replace the call to `Attention.compute_win_cache`.

```python
from samples.attention.attn_prologue import NetworkAttnPrologue

net = NetworkAttnPrologue(
    wqa, wkv, wqb, descale_wqa, descale_wkv, descale_wqb,
    norm_weight_qr, norm_weight_kv,
    attention_type="win", weight_nz=True, norm_eps=1e-6,
)
win_kv, qr, q = net.compute_win_cache(
    x_bf16, kv_cache, attn_metadata,
    attention_type="win", norm_eps=1e-20,
)
```

- Supply BF16 `x` of shape `[T,H]`. Production decode fuses quantization and padding into the projection kernel.
- Keep the default `weight_nz=True`. The constructor converts WQA and WKV to the required FRACTAL_NZ format and raises `ValueError` for `weight_nz=False`.
- Pass E4M3 weights of shape `[K,N]` and UINT8 E8M0 scales of shape `[K/64,N,2]`. The constructor detects ND/NZ, transposes the weights to `[N,K]`, packs QB, and converts BF16 gamma to FP32.
- Set `attention_type` and `norm_eps` for the current layer. The wrapper reads `attn_metadata["cos_sin"]["win"]` for window attention and `"comp"` otherwise. Each entry is a pair of FP32 `(cos, sin)` tensors shaped `[T,1,1,Dr]`.
- Pass the cache tensor or an object exposing `.win_kv`. The flattened INT64 indices in `attn_metadata["cache_slot_mapping"]["win_kv"]` select cache slots. Invalid slots skip cache writes while Q and QR are still computed.
- The wrapper returns `(win_kv, qr, q)`, with the cache updated in place and QR in BF16.

The wrapper receives the current input, position tables, indices, and cache on every call. Keep captured inputs and static weights alive through the final replay. Refresh inputs in place and recapture when the cache address changes.

## Examples

Install the CANNBotDSL package that matches the current Python version, and load the CANN, PyTorch, and torch_npu environments.
Run the following sample in the repository root directory. Input construction reuses the test utilities and generates data with `batch=12, sequence=6, T=72`:

```python
import sys
import torch
import torch_npu
from samples.attention.attn_prologue import attn_prologue

sys.path.insert(0, "test/attention/attn_prologue")
from test_attn_prologue import Case, SharedWeights, make_case_inputs, device_input

torch.npu.set_device(0)
case = Case("decode", 12, 6)
weights = SharedWeights()

def weight_to_nz(weight):
    return torch_npu.npu_format_cast(weight, 29)

inputs = make_case_inputs(case, weights)
step = {
    name: device_input(name, getattr(inputs, name), "npu:0", weight_to_nz)
    for name in ("x", "descale_x", "rope_sin", "rope_cos", "cache_index", "kv_cache")
}
q, qr_bf16, qr_fp8, descale_qr = attn_prologue(**weights.device_fields("npu:0", weight_to_nz), **step, norm_eps=1e-6)
torch.npu.synchronize()
# q and qr_bf16 are BF16. qr_fp8 and descale_qr hold MXFP8 bytes. The call updates step["kv_cache"].
```

## Accuracy Verification

The test implementation is concentrated in [test_attn_prologue.py](../../../test/attention/attn_prologue/test_attn_prologue.py).
Input construction, the independent CPU golden, FP8 criteria, FP64 recheck, pytest cases, and the batch command line entry are all in this file.
pytest calls the operator directly, and batch running reuses the same complete output validation logic. Each case independently generates inputs and cache, and cases in the same batch share weights.
CPU testing and `--list` do not load the NPU runtime.

Run in the repository root directory:

```bash
# CPU checks cover FP8 criteria, Q, both QR outputs, scales, KV, and untouched slots.
bash scripts/ci/run_tests.sh --ops=attention/attn_prologue --mode=cpu
# The smoke tests include 64-head decode with T = 1, 30, 72, and 192.
bash scripts/ci/run_tests.sh --ops=attention/attn_prologue --mode=npu
# Or call pytest directly; set ATTN_PROLOGUE_TEST_DEVICE=npu:1 for a non-default device.
python3 -m pytest test/attention/attn_prologue -m npu -v
# View the standard matrix (no NPU required).
python3 test/attention/attn_prologue/test_attn_prologue.py --list
# A single decode case.
python3 test/attention/attn_prologue/test_attn_prologue.py --case-id decode-b12-s6-t72 --device npu:0 --output results/attn_prologue_smoke.jsonl
# The complete 17 decode and 21 prefill cases.
python3 test/attention/attn_prologue/test_attn_prologue.py --device npu:0 --output results/attn_prologue_accuracy.jsonl
```

The standard matrix is decode with `batch∈{1,4,8,12,16,32}` and `sequence∈{1,6}`, and prefill with `batch∈{1,4,8,16,32}` and `sequence∈{1024,2048,4096,8192}`, with a maximum T of 262144.
The runner uses the current platform core count and does not automatically limit it to 32 cores.

All elements of Q must be finite, and the proportion of elements with `abs(got-ref) > 0.02 + 0.02*abs(ref)` must not exceed 0.1%.
BF16 QR must be finite with elementwise absolute error at most `abs(ref)/128 + 1e-6`. QR scales must match byte for byte. When FP8 QR and KV differ from the FP32 reference at byte level, an independent FP64 reference is used to recheck the value range of entire rows, and the final hard mismatches must be 0. Missed cache slots must remain unchanged byte by byte.

On 2026-09-29, the source repository completed the following verification on Ascend950PR with 32 Cube / 64 Vector (not a rerun scope of this migration). All 32/32 standard cases, 14 boundary cases, and 35 input contract checks passed.
In addition, 12 repeated runs after pre-filling buffers with abnormal values passed, confirming that the computation does not depend on the initial buffer values. Compilation cache reuse and 3 runtime `norm_eps` values also passed verification.
The maximum out-of-tolerance proportion of Q is 0.009741%, and the QR/KV value range hard mismatches and missed cache rewrites are both 0.

## Performance

These historical measurements on 32 Cube and 64 Vector cores predate fused input preparation. Include preparation when timing the current functional kernel.
Before each call, an ArgMax read operation on a 256 MiB FP16 buffer evicts L2, followed by synchronization. For each case, the device time of the target kernel is collected 10 times and the median is taken.
The historical timings exclude compilation, input preparation, and eviction. `torch.npu.empty_cache()` cannot replace L2 eviction.

| T | Median Time (µs) | Range / Median |
|---:|---:|---:|
| 1 | 40.61 | 16.68% |
| 72 | 45.45 | 8.94% |
| 192 | 59.05 | 6.55% |
| 1024 | 241.05 | 1.80% |
| 2048 | 445.29 | 1.23% |
| 4096 | 882.45 | 1.06% |
| 262144 | 53604.47 | 1.66% |

Frequency was not locked during collection. T=1 still fluctuates greatly in repeated and independent collections, so it is for reference only.
The source repository recorded these absolute timings separately from CI. They provide no estimate of a speedup for the current version.
