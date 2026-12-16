# attn_epilogue

Local attention output projection on Ascend 950PR/950DT (ARCH 3510): the sample fuses inverse RoPE,
two MXFP8 activation quantizations, and two-level Matmuls into one device kernel. The API and compilation reside in
[attn_epilogue.py](attn_epilogue.py), tiling resides in [attn_epilogue_tiling.py](attn_epilogue_tiling.py),
and the device pipeline resides in [attn_epilogue_kernel.py](attn_epilogue_kernel.py).

## API

```python
from samples.attention.attn_epilogue.attn_epilogue import attn_epilogue

out = attn_epilogue(x, woa, wob, descale_woa, descale_wob, rope_sin, rope_cos)
```

Importing the operator registers `torch.ops.cannbotdsl.attn_epilogue`, and you can call it directly with the same set of parameters.
The operator supports any `T >= 1`, subject to the device memory limit; normal execution returns a BF16 `[T,5120]` with independent storage.
NG denotes the number of local groups processed by this operator; the operator only computes the output projection of these groups and does not perform cross-card communication or result aggregation.

| Scenario | Input x | Second-level K |
| :--- | :--- | ---: |
| NG=8 | `[T,64,512]` | 8192 |
| NG=2 | `[T,16,512]` | 2048 |
| NG=1 | `[T,8,512]` | 1024 |

Each group contains 8 heads, with `F=4096`, `O_LORA=1024`, and `DIM=5120` fixed.

| Parameter | Logical Shape with ND Weights | Logical Shape with NZ Weights | dtype |
| :--- | :--- | :--- | :--- |
| `x` | `[T,NG*8,512]` | Same as left | BF16 |
| `woa` (FP8) | `[NG,1024,4096]` | `[NG,4096,1024]` | FP8 E4M3FN |
| `woa` (FP4, counted in bytes) | — | `[NG,1024,2048]` | uint8-packed FP4 E2M1 |
| `wob` | `[5120,NG*1024]` | `[NG*1024,5120]` | FP8 E4M3FN |
| `descale_woa` | `[NG,1024,64,2]` | FP8 `[NG,64,1024,2]`, FP4 `[NG,1024,64,2]` | FP8 E8M0FNU |
| `descale_wob` | `[5120,NG*16,2]` | `[NG*16,5120,2]` | FP8 E8M0FNU |
| `rope_sin`, `rope_cos` | `[T,64]` | Same as left | FP32 |

Both FP8 weights use ND or NZ at the same time. FP8 NZ uses the standard `FRACTAL_NZ`, and weights are arranged as `(K,N)`.
FP4 `woa` uses `FRACTAL_NZ_C0_16`, paired with FP8 NZ `wob`. Activations and scales always use ND,
and the `descale_woa` of FP4 is `[NG,1024,64,2]`. All inputs must be contiguous, reside on the same NPU, and match the shapes and types in the table.

The entry recognizes weight layouts through `torch_npu.get_npu_format`. If you load scales from uint8 files,
use `.view(torch.float8_e8m0fnu)` to restore the bit pattern.

## Computation and Scheduling

Inverse RoPE processes only the last 64 dimensions of each head, and the first 448 dimensions keep their original values. The tail pairs adjacent elements,
computes `even'=even*cos+odd*sin` and `odd'=odd*cos-even*sin` in FP32, and then rounds the results to BF16.
The sin/cos table repeats as `[s0,s0,s1,s1,...]`. MX quantization uses one E8M0 scale per 32 elements along K.

```text
A   = BF16(inverse_rope(x))
Y_g = BF16(MXMatmul(Q32(A_g), WoA_g.T))
out = BF16(MXMatmul(Q32(concat_groups(Y_g)), WoB.T))
```

MM1 accumulates in FP32 and rounds to BF16 before QuantY. FP32 tiles are delivered to the paired AIVs directly through Fixpipe,
eliminating the GM buffer for the intermediate BF16 Y. Internally, only the four byte workspaces Aq, A-scale, Yq, and Y-scale are retained.

The implementation manages on-chip buffers and data movement through explicit layouts, RingBuffers, and copy_options, and enables MX Matmul.
Fixpipe delivers the two half frames of each full tile to AIVs, and each AIV crops valid rows independently; empty slices still consume the receiving slots,
complete the ownership handover, but do not write to GM. Tail blocks do not depend on configurations enumerated by T or platform.

M/N/K tiling is derived from T, matrix dimensions, the core quota of the current stream, and the L0/L1/UB capacity of ARCH 3510,
without enumerating configurations by T or device name. The N partition of MM1 aligns with complete MX scale byte pairs; when the producer coverage condition is met,
QuantA and MM1 pipeline by K slab. Cube buffer reuse and the data/scale readiness dependency between QuantY and MM2 keep explicit synchronization.

The compilation cache reuses compilation handles by the capacity segments of T, other input shapes, dtypes, ND/NZ layouts, devices, and the AIC core count of the current stream.
Format tags such as NCHW that map to the same ND specification share cache keys.
Each execution allocates tensors for the four workspaces and the output, and graph capture uses the graph memory pool. The caller establishes dependencies across streams.
The first JIT call includes compilation overhead, so you can warm up in advance.
Only the forward implementation is provided; the backward is not provided.

## Dynamic T

Compilation specifications use the shared `cbd.Dim("T", ...)`, and the device code reads the actual T from the input and computes valid rows,
workspace group strides, and the number of M tiles accordingly. Pass the actual T rows at call time, and the operator returns `[T,5120]`.

| T Range | Compilation Segment | Behavior |
| :--- | :--- | :--- |
| 1–256 | One capacity segment per 16 rows, such as 1–16, 17–32, 65–80 | Segments in the same range share one artifact, and static on-chip resources and pipeline parameters are selected by capacity |
| >256 | One generic segment | Fixed M/N/K tiling is shared, and the runtime iterates over the actual M tiles |

With the same NG, quantization mode, layout, device, and core quota, at most 17 segments are compiled.
For example, T=72 and T=80 share one artifact; T=96 and T=120 belong to different segments.
The first use of a segment that is not precompiled triggers JIT, and changing T within the segment afterwards does not compile again.

The default native export selects five segments covering T=64–128 for NG=8: 49–64, 65–80, 81–96, 97–112, and 113–128.
T=64 and T=49–63 share the artifact of the first segment. NG=1 and NG=2 each export one segment of 1–16.
Each segment contains three modes — dual FP8 ND, dual FP8 NZ, and FP4 WOA/FP8 WOB NZ — and the 28/32 core configurations, with 42 artifacts in total.
Custom `CANNBOTDSL_DS41_PROFILES` can still specify concrete T values; duplicates within the same segment are removed automatically.
T>256 is not added to the default precompilation list.

Dynamic T refers to the runtime dimension of the device artifact. `NPUGraph` capture still corresponds to the current input buffers and shapes;
when T changes, the graph framework may rebuild the graph, but the DSL device artifacts of the same segment are not recompiled.

## Weight Preparation

Conversion is performed only during initialization and cannot be placed in the forward under test. Byte-level conversion avoids the restrictions that some CANN versions impose on FP8/E8M0
device transposition and does not change quantized values.

```python
import torch
import torch_npu


def weight_to_nz(weight):
    """Preserve quantized bytes while converting logical (N,K) to standard NZ (K,N)."""
    kn = weight.view(torch.uint8).cpu().transpose(-2, -1).contiguous()
    return torch_npu.npu_format_cast(kn.npu().view(torch.float8_e4m3fn), 29)


wa_nz = weight_to_nz(wa_nd)
wb_nz = weight_to_nz(wb_nd)
sa_kn = sa_nd.view(torch.uint8).cpu().permute(0, 2, 1, 3).contiguous().npu()
sb_kn = sb_nd.view(torch.uint8).cpu().permute(1, 0, 2).contiguous().npu()
out = attn_epilogue(x, wa_nz, wb_nz,
    sa_kn.view(torch.float8_e8m0fnu), sb_kn.view(torch.float8_e8m0fnu), sin, cos)
```

FP4 `woa` is converted from the row-major `[NG,1024,2048]` weights, and each byte contains two FP4 values.
On the NPU, `uint8` is used as the carrier, and the actual format returned by the official `npu_format_cast` is `FRACTAL_NZ_C0_16` (50).
The WOA scale uses the original ND arrangement, and WOB and its scale are prepared following the preceding FP8 NZ example.

```python
wa_nz = torch_npu.npu_format_cast(
    wa_fp4.view(torch.uint8), torch_npu.Format.FRACTAL_NZ,
    customize_dtype=torch.float8_e4m3fn, input_dtype=torch.float4_e2m1fn_x2,
)
out = attn_epilogue(x, wa_nz, wb_nz, sa_fp4, sb_kn.view(torch.float8_e8m0fnu), sin, cos)
```

The call entry of FP4 NZ carries `C0_16` weights through the in-place `[NG,128,16384]` byte view.

## Graph Mode

The sample supports `torch.npu.NPUGraph` and also supports the `npugraph_ex` backend of `torch.compile`.
In the model, you can register quantized weights and scales as fixed buffers to keep the NZ storage of the weights.

```python
class Projection(torch.nn.Module):
    """Keep quantized weights as fixed graph parameters."""

    def __init__(self, woa, wob, sa, sb):
        """Retain the initialized NPU tensors without converting their formats."""
        super().__init__()
        for name, value in zip(("woa", "wob", "sa", "sb"), (woa, wob, sa, sb)):
            self.register_buffer(name, value)

    def forward(self, x, sin, cos):
        """Project the current activations with the fixed quantized weights."""
        return attn_epilogue(x, self.woa, self.wob, self.sa, self.sb, sin, cos)


model = torch.compile(
    Projection(woa, wob, descale_woa, descale_wob).eval(),
    backend="npugraph_ex", fullgraph=True, dynamic=False,
)
out = model(x, rope_sin, rope_cos)
```

You can set `dynamic=True` when the same model is used across T values.
The output buffer of graph replay follows the static reuse semantics of the backend; to keep results across replays, save them with `out.clone()` first.

If you compile the seven-parameter function directly and pass NZ weights as call arguments, use `clone_input=False` of the backend.

```python
compiled_op = torch.compile(
    attn_epilogue, backend="npugraph_ex", fullgraph=True, dynamic=False,
    options={"clone_input": False},
)
out = compiled_op(x, woa, wob, descale_woa, descale_wob, rope_sin, rope_cos)
```

In this case, data is updated using fixed input buffers, and the storage addresses of NZ weights remain unchanged; rebuild the graph after replacing weight storage.
When the current torch_npu backend clones user inputs by default, it may convert NZ to ND and then attempt an unsupported FP8
NZ format copy. This process is outside the operator.
ND arguments can use the default backend configuration. The operator does not modify the global format switch or repack weights in forward.

## Testing

[test_attn_epilogue.py](../../../test/attention/attn_epilogue/test_attn_epilogue.py) covers three NG values, ND/NZ, tail blocks,
NPUGraph, npugraph_ex, officially converted FP4 WOA `FRACTAL_NZ_C0_16`, and Meta output derivation.

```bash
# Use repository-common markers to select the CPU / NPU phase.
python3 -m pytest -q test/attention/attn_epilogue -m 'not npu'
ASCEND_RT_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 \
  python3 -m pytest -q test/attention/attn_epilogue -m npu
```

The current code requires `cannbot-dsl>=0.8.2`, as well as matching CANN and torch_npu.
Full precision, stress, performance, and raw profiling are maintained by development verification scripts outside the repository, and online CI does not collect these scripts.

## Performance Before and After Fusion

Measurements are performed on Ascend 950DT_9582 (32 AICs, 64 AIVs, 128 MiB L2) with CANN 9.3.0 and DSL 0.8.4.
The two paths use the same activations, quantized weights, and layouts. The native chain of dual A8W8 executes inverse RoPE, MX quantization, MM1, MX quantization, and MM2 in sequence.
The native chain of WOA4/WOB8 calls `aclnnQuantMatmulWeightNz` group by group to complete MM1, including group data rearrangement and result concatenation. After fusion is enabled, each call executes one device kernel.

| NG | T | MM1 / MM2 Precision | Weight Layout | Native Chain (µs) | Fusion Enabled (µs) | Speedup |
| ---: | ---: | :--- | :--- | ---: | ---: | ---: |
| 1 | 16 | A8W8/A8W8 | ND | 39.48 | 26.34 | 1.50× |
| 1 | 16 | A8W8/A8W8 | NZ | 33.40 | 24.34 | 1.37× |
| 2 | 16 | A8W8/A8W8 | ND | 42.49 | 20.46 | 2.08× |
| 2 | 16 | A8W8/A8W8 | NZ | 35.50 | 20.80 | 1.71× |
| 8 | 72 | A8W8/A8W8 | ND | 61.42 | 41.66 | 1.47× |
| 8 | 80 | A8W8/A8W8 | ND | 61.70 | 42.62 | 1.45× |
| 8 | 96 | A8W8/A8W8 | ND | 64.63 | 45.36 | 1.42× |
| 8 | 120 | A8W8/A8W8 | ND | 70.57 | 50.01 | 1.41× |
| 8 | 72 | A8W8/A8W8 | NZ | 58.58 | 39.42 | 1.49× |
| 8 | 80 | A8W8/A8W8 | NZ | 58.21 | 40.14 | 1.45× |
| 8 | 96 | A8W8/A8W8 | NZ | 60.66 | 48.16 | 1.26× |
| 8 | 120 | A8W8/A8W8 | NZ | 65.17 | 55.69 | 1.17× |
| 8 | 72 | A8W4/A8W8 | NZ | 125.34 | 38.09 | 3.29× |
| 8 | 80 | A8W4/A8W8 | NZ | 125.01 | 38.90 | 3.21× |
| 8 | 96 | A8W4/A8W8 | NZ | 129.74 | 45.64 | 2.84× |
| 8 | 120 | A8W4/A8W8 | NZ | 136.84 | 52.57 | 2.60× |

Each scenario alternately replays the NPU graphs of the two paths 10 times. Before each replay, software evicts L2 with 256 MiB ReduceSum.
The durations in the table are the mean of the sum of device kernel durations collected by msprof, and eviction, input restoration, weight preprocessing, and compilation are outside the timing window.
The speedup is the native chain duration divided by the fused duration, and the BF16 outputs of all scenarios in the table are bit-by-bit identical.

## Native Installation Package

The source manifest of the shared [native build project](../../../packaging/README_en.md) contains three files: the API, tiling, and kernel files.

After preparing the environment according to the packaging instructions, build and install in the repository root directory. The following example uses Python 3.12 and Linux x86_64; for the actual file name, refer to the `Wheel:` path output by the build.

```bash
python3 packaging/native/build.py --operator=attn_epilogue
python3 -m pip install --force-reinstall --no-deps packaging/native/output/cannbot_dsl_ops-0.3.0-cp312-cp312-linux_x86_64.whl
```

After installation, import through `from ops.attn_epilogue import attn_epilogue`. For the default precompilation scope, see [Dynamic T](#dynamic-t).
Segments that are not covered fall back to JIT by default. You can point `CANNBOTDSL_DS41_PROFILES` to a configuration file to override the default set.

```json
{"attn_epilogue":[{"block_num":32,"ng":2,"first_fp4":true,"weight_format":"nz","tokens":[1,7,16]}]}
```

`weight_format` specifies the layouts of both levels of weights. FP4 WOA accepts only `nz`.
You can use `CANNBOTDSL_BINARY_MODE=require` to check binary coverage.
Native artifacts are built with the DSL matching the deployment environment.
