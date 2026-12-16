# IndexerPrologueQw

Fuses MXFP8 Q GEMM → tail RoPE → MXFP4 (E2M1 + E8M0) quantization, and BF16 W GEMM × `softmax_scale`. The fixed geometry is `dim=5120, q_lora=1280, N=32, D=128, Dr=64`, and `T=batch*seq` is the dynamic axis.

Recommended reading order: public entry `indexer_prologue_qw()` → `Plan` → main kernel → `CubeQ` / `CubeW` / `VectorQ`. The responsibilities, parameters, and data flow descriptions above the key functions are in Chinese.

## Files and APIs

**`indexer_prologue_qw.py`** executes the same code as `cannbot-arena-ds41/net/ops/indexer_prologue_qw.py`, with additional Chinese comments and descriptions. The class name, operator registration name, and tuning environment variables are uniformly `IndexerPrologueQw`, `indexer_prologue_qw`, and `IPQW_*`. Tests directly import `indexer_prologue_qw.py`. `__init__.py` directly exports the NPU-only entries of the source file and provides no CPU fallback. The CPU reference computation, deployment matrix, and verification entry are unified in `test/attention/indexer_prologue_qw/ipqw_verify.py`.

Purposes of the retained files:

| File | Purpose |
| --- | --- |
| `indexer_prologue_qw.py` | Complete operator implementation, keeping the same execution logic as the specified source file, with Chinese comments |
| `__init__.py` | Package entry, exporting only the operator and the weight format conversion tool |
| `../../../test/attention/indexer_prologue_qw/ipqw_verify.py` | Shared CPU reference computation, input construction, deployment matrix, accuracy checks, and performance timing |

On the NPU, `wqb` and `ww` must be converted to FRACTAL_NZ by calling `to_nz()` once when loading weights. The other inputs remain ND, and the caller does not need to pad rows. `T` is obtained from `qr`, and `x` is allowed to have more rows than T, with extra rows ignored. When T is not a multiple of the 128-row tile, the start row of the last tile is `T - 128` (overlapping the previous tile), so every tile is full height. There is no short-tail L1 padding/reading, and no host-side padding or second launch is needed. The two tiles compute the overlap from the same input and write out identical bytes. All GM outputs are written only up to T and never out of bounds. Partial sums of split-K are addressed by global rows, and the overlap is overwritten only once by the same data.

| Default Template | T Range | Scheduling and W Reduction |
| --- | --- | --- |
| split-K | 1–3072 | Fixed 16 head partitions; the K axis of W is split, with deterministic reduction in the workspace |
| split-T | 3073–262144 | Split along T; each T tile independently completes all heads |

Both templates use dynamic T, with the default `base_m=128`. The template boundary is determined by `IPQW_SPLIT_T_TILES=25`, and the runtime grid uses the device Cube core count. Performance data is collected on Ascend950PR with 36 Cube / 72 Vector cores.

## Running

```bash
source /xxxx/workspaces/tools/ENTER/etc/profile.d/conda.sh
conda activate xxxx
source /xxxx/codex/AscendC/cann/bin/setenv.bash
# Run in the repository root directory; the test path is only used by the input construction tool of the following sample.
export PYTHONPATH="$PWD/samples/attention:$PWD/test/attention/indexer_prologue_qw${PYTHONPATH:+:$PYTHONPATH}"
```

```python
import torch_npu
from indexer_prologue_qw import indexer_prologue_qw, to_nz
from ipqw_verify import make_inputs

inputs = make_inputs(72, 5120, 1280, 32, 128, 64,
                     softmax_scale=128**-0.5, seed=0)
q, descale_q, w = indexer_prologue_qw(
    inputs.x.npu(), inputs.qr.npu(),
    to_nz(inputs.wqb.npu()), to_nz(inputs.ww.npu()),
    inputs.descale_qr.npu(), inputs.descale_wqb.npu(),
    inputs.rope_sin.npu(), inputs.rope_cos.npu(),
    softmax_scale=inputs.softmax_scale,
)
```

| Tensor | Shape / Type |
| --- | --- |
| x | `(T, 5120)` BF16, may have extra rows |
| qr | `(T, 1280)` FP8 E4M3 or uint8 byte view |
| wqb | `(4096, 1280)` FP8 E4M3 / uint8, NPU FRACTAL_NZ |
| ww | `(32, 5120)` BF16, NPU FRACTAL_NZ |
| descale_qr / descale_wqb | `(T, 20, 2)` / `(4096, 20, 2)` paired E8M0 |
| rope_sin / rope_cos | `(T, 64)` FP32, interleave RoPE; adjacent `(2i, 2i+1)` channels form a pair, and table values are also repeated by pair |
| q | `(T, 32, 64)` uint8, low nibble for even columns and high nibble for odd columns |
| descale_q | `(T, 32, 2, 2)` E8M0 bytes |
| w | `(T, 32)` FP32 |

The optional `q`, `descale_q`, and `w` parameters accept pre-allocated outputs. No pre-zeroing is needed.

## Verification

```bash
OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 python test/attention/indexer_prologue_qw/ipqw_verify.py \
  --output /tmp/indexer_prologue_qw_validation.json

# Re-test performance only for T=72 and 2048
python test/attention/indexer_prologue_qw/ipqw_verify.py --perf-only --output /tmp/indexer_prologue_qw_perf.json

OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 pytest test/attention/indexer_prologue_qw -q
```

Test code is unified in `test/attention/indexer_prologue_qw/`, keeping four pytest files by responsibility:

| File | Coverage |
| --- | --- |
| `test_golden.py` | CPU reference computation, output conventions, and quantization error checkers |
| `test_vf_math.py` | Vector quantization math, rounding boundaries, and extreme values |
| `test_kernel_compile.py` | Scheduling plans, resource constraints, and compilation of the two templates |
| `test_indexer_prologue_qw_deployment.py` | NPU deployment matrix, tail blocks, RoPE/scale, multiple seeds, repeatability, and extra-long x |

All cases of the original `test_npu_precision.py` have been merged into `test_indexer_prologue_qw_deployment.py`.
The original `golden.py`, `shapes.py`, and `verify.py` have been merged into `ipqw_verify.py` in the test directory.
The reference computation, deployment matrix, and accuracy judgment each maintain one copy, which pytest directly reuses.
Run pytest for accuracy regression only. Run `ipqw_verify.py` when performance or JSON reports are needed, so the same accuracy matrix does not need to run twice.

The accuracy matrix:

- Decode: batch=`1,4,8,12,16,32`, seq=`1,6` (MTP=5).
- Prefill: batch=`1,4,8,16,32`, seq=`1024,2048,4096,8192`.

There are 32 batch/seq combinations in total, deduplicated to 21 shapes by the actual input T of the operator. All shapes perform CPU golden comparison on all rows. The golden computes 1024 rows at a time to limit memory, without sampling. pytest additionally covers unaligned tails, bit-wise consistency of repeated calls, and dead-row isolation for extra-long x.

Q and descale are checked byte by byte by default. Only quantization boundary differences caused by the FP32 accumulation order already present in the source implementation are allowed (adjacent E2M1 levels, zero signs, and E8M0 boundaries), and the raw difference count is recorded in the JSON. W uses `rtol=atol=2e-2`, and the maximum absolute error is also recorded.

Performance uses 100 consecutive calls within an NPU graph and 10 rounds of NPU Event timing, reporting the min/median/max per call. Timing includes the device scheduling overhead in graph execution, and excludes compilation, CPU→NPU movement, weight NZ conversion, and Python call overhead. It is not equivalent to the single kernel duration of the profiler.
