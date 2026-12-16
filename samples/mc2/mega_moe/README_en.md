# HY4 MegaMoE

## Description

This sample implements the fused MoE of single-machine 8-card expert parallelism: routed experts use A8W4 (FP8 activations and E2M1 weights),
and the shared expert uses A8W8 (FP8 activations and FP8 weights). Each card has 48 tokens, Top-K is 16, and there are 512 experts globally,
with each card holding 64 experts; the routed hidden is 1536, the shared hidden is 3072, and the intermediate dimension is 1536.
Inputs are quantized in MX format into E4M3FN activations and E8M0 scales, and the operator outputs the shared expert BF16 result, the routed result FP8 bytes, and
the corresponding scales.

Execution chain:

```text
*Input activations/weights* -> [dispatch] *routing indexes and token distribution*
              -> [GMM1] *routed expert* gate/up
              -> [SwiGLU + MX *quantization*]
              -> [GMM2] *routed expert* down
              -> [combine] *cross-rank aggregation by original token*
*The shared expert path and routing path execute in parallel within the same fusion kernel.*
```

The current implementation uses fixed static configurations: `TOKEN_COUNT=48`, `TOP_K=16`, `WORLD_SIZE=8`, and `LOCAL_EXPERTS=64`,
and requires the device to provide 32 AICs and 64 AIVs. The AIC/AIV counts are obtained
by `MegaMoE` / `MegaMoeCommContext` at runtime through `get_platform_info()`;
when switching to devices of different specifications, you need to modify the layout accordingly and re-verify it.

## Prototype

```python
from samples.mc2.mega_moe.comm_context import MegaMoeCommContext
from samples.mc2.mega_moe.mega_moe.layout import COMPUTE_WORKSPACE_BYTES
from samples.mc2.mega_moe.mega_moe.api import mega_moe

context = MegaMoeCommContext(group, group_name, max_bs=48, top_k=16)
workspace = torch.empty(COMPUTE_WORKSPACE_BYTES, dtype=torch.int8, device="npu")

shared_output, routed_q, routed_sf = mega_moe(
    shared_input_q, shared_input_sf,
    routed_input_q, routed_input_sf,
    topk_ids, topk_weights,
    shared_gate_up, shared_gate_up_sf,
    shared_down, shared_down_sf,
    expert_gate_up, expert_gate_up_sf,
    expert_down, expert_down_sf,
    smooth,
    workspace,
    context,
    clamp=10.0,
    scale_alg=0,
)
```

`MegaMoeCommContext` is responsible for the communication window, peer connections, and device rank descriptors; `workspace` is the
temporary computation area held by the caller and does not contain communication states. All ranks must construct the context collectively and close it after all calls and graph replays finish.

## Parameters and Constraints

### `MegaMoeCommContext(group, group_name, *, max_bs=48, top_k=16)`

| Parameter | Description |
| --- | --- |
| `group` | The initialized EP8 HCCL `ProcessGroup`, whose world size must be 8 |
| `group_name` | The HCCL communicator name provided by the caller |
| `max_bs` | Fixed at 48 |
| `top_k` | Fixed at 16 |

Construction requires all ranks to execute in the same order; the context is not responsible for destroying the passed-in process group.
The device requires 32 AICs / 64 AIVs.

### `mega_moe(...)` Inputs

| Parameter | Input/Output | Logical shape | dtype |
| --- | --- | --- | --- |
| `shared_input_q` | Input | `[48, 3072]` | FP8 E4M3 |
| `shared_input_sf` | Input | `[48, 48, 2]` | UINT8 |
| `routed_input_q` | Input | `[48, 1536]` | FP8 E4M3 |
| `routed_input_sf` | Input | `[48, 24, 2]` | UINT8 |
| `topk_ids` | Input | `[48, 16]` | INT32 |
| `topk_weights` | Input | `[48, 16]` | FP32 |
| `shared_gate_up` | Input | `[12, 256, 3072]` | FP8 E4M3 |
| `shared_gate_up_sf` | Input | `[12, 48, 256, 2]` | UINT8 |
| `shared_down` | Input | `[12, 256, 1536]` | FP8 E4M3 |
| `shared_down_sf` | Input | `[12, 24, 256, 2]` | UINT8 |
| `expert_gate_up` | Input | `[64, 12, 256, 768]` | UINT8 (FP4 carrier) |
| `expert_gate_up_sf` | Input | `[64, 12, 24, 256, 2]` | UINT8 |
| `expert_down` | Input | `[64, 6, 256, 768]` | UINT8 (FP4 carrier) |
| `expert_down_sf` | Input | `[64, 6, 24, 256, 2]` | UINT8 |
| `smooth` | Optional Input | `[64, 1536]` | FP32; the temporary area in the workspace is used when `None` is passed |
| `workspace` | Input | One-dimensional, at least `COMPUTE_WORKSPACE_BYTES` | INT8; 512-byte aligned |
| `comm_context` | Input | `MegaMoeCommContext` | - |
| `clamp` | Keyword Parameter | Scalar, default `10.0` | FP32 |
| `scale_alg` | Keyword Parameter | `0` or `1` | INT |

### `mega_moe(...)` Outputs

| Parameter | shape | dtype |
| --- | --- | --- |
| `shared_output` | `[48, 3072]` | BF16 |
| `routed_q` | `[48, 1536]` | UINT8 (FP8 bytes) |
| `routed_sf` | `[48, 24, 2]` | UINT8 |

Constraints:

- All inputs, outputs, and the workspace must reside on the same NPU in contiguous ND layout.
- `workspace` is allocated by the caller and cannot overlap with inputs or communication descriptors.
- `comm_context` must remain open during operator calls and graph replays, and can be closed only after all ranks complete.
- Weights are in packed layout, not logical ND weights; the test side generates them with
  `Golden.get_packed_model()` of `test/mc2/mega_moe/cpu_golden.py`.
- Fixed configurations; dynamic token counts, dynamic Top-K, or dynamic expert counts are not supported.

## Code Entries

| Path | Purpose |
| --- | --- |
| [comm_context/](comm_context/) | Registers the communication window, establishes peer connections, and holds device rank descriptors |
| [mega_moe/](mega_moe/) | Fused kernel, computation stages, communication layout, and peer tables |
| [test/mc2/mega_moe/program_artifact.py](../../../test/mc2/mega_moe/program_artifact.py) | native program signature cache: source digest verification, saving, and reuse |
| [test/mc2/mega_moe/compile.py](../../../test/mc2/mega_moe/compile.py) | CPU precompilation entry; warms only the DSL cache by default, and generates a single `mega_moe.so` when `--program-dir` is specified |
| [test/mc2/mega_moe/precision.py](../../../test/mc2/mega_moe/precision.py) | 8-card eager output precision verification |
| [test/mc2/mega_moe/graph.py](../../../test/mc2/mega_moe/graph.py) | 8-card torch.compile graph mode precision verification |
| [test/mc2/mega_moe/perf.py](../../../test/mc2/mega_moe/perf.py) | ACLGraph performance collection, profiler auditing, and optional program comparison (manual entry) |
| [test/mc2/mega_moe/cpu_golden.py](../../../test/mc2/mega_moe/cpu_golden.py) | `Golden` class: logical model, packed weights, reference results, and comparison |
| [test/mc2/mega_moe/test_mega_moe.py](../../../test/mc2/mega_moe/test_mega_moe.py) | pytest entry: CPU golden + NPU eager/graph mode |

The API is imported directly by module:

```python
from samples.mc2.mega_moe.comm_context import MegaMoeCommContext
from samples.mc2.mega_moe.mega_moe.api import mega_moe
```

## Implementation Notes

- `comm_context/`: allocates and registers the communication window, establishes intra-island UB_MEM and cross-island PCIE/UB_MEM connections, initializes
  the peer address table, and generates device rank descriptors; it does not store models or computation tensors.
- `mega_moe/kernel.py`: `MegaMoE` host class, kernel entry, and AIC/AIV semantic scheduling.
- `mega_moe/routing.py`: routing metadata, inverse routes, and task partitioning.
- `mega_moe/dispatch.py`: local token/scale publishing and remote fetching.
- `mega_moe/shared_expert.py`: G1 -> activation -> G2 of the shared expert.
- `mega_moe/routed_expert.py`: GMM1 -> activation -> GMM2 of the routed expert and weight preparation.
- `mega_moe/combine.py`: partial sending, receiving, and owner combine.
- `mega_moe/vector_math.py`: pure vector math of quantization, SwiGLU, and combine.
- `mega_moe/comm_contract.py`: wire-format, scratch, and scheduling constants of the communication protocol.
- Synchronization states (epoch, peer table, and inbox) reside in the communication window; computation scratch resides in the caller workspace,
  with the lifecycle and addresses managed by the caller.
- `mega_moe/config.py` defines numeric configurations such as `MegaMoEConfig` and `QuantConfig`.
- `mega_moe/tensor_contract.py` describes platform-independent shape, dtype, and wire-format constants;
  `mega_moe/layout.py` derives the communication window and compute workspace layouts on top of it.
- `mega_moe/peer_sync.py` provides peer, epoch, descriptor, credit, and DMA synchronization primitives.

## Environment Preparation

The following commands run from the repository root directory, using the local Conda environment and CANN installation path.

```bash
source /data/shared/miniconda3/etc/profile.d/conda.sh
conda activate hjp_py312
source "$HOME/Ascend/cann/set_env.sh"
export PYTHONPATH="$CONDA_PREFIX/lib/python3.12/site-packages:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export CANNBOTDSL_CACHE_DIR=/tmp/mega_moe_cache
export CANNBOTDSL_NPU_ARCH=dav-3510
export CPATH="$ASCEND_HOME_PATH/python/site-packages/cannbotdsl/include${CPATH:+:$CPATH}"
```

The local PyPI `cannbot-dsl 0.8.4` wheel lacks the `_comm_native` native communication extension. Before starting, append the `cannbotdsl` directory of the Toolkit
to the search path of the imported package, so that spawn subprocesses can also see it:

```bash
mega_moe_bootstrap_dir=$(mktemp -d /tmp/mega_moe_bootstrap.XXXXXX)
cat > "$mega_moe_bootstrap_dir/sitecustomize.py" <<'PY'
import os
from pathlib import Path
import cannbotdsl

toolkit_package = Path(os.environ["ASCEND_HOME_PATH"]) / "python/site-packages/cannbotdsl"
cannbotdsl.__path__.append(str(toolkit_package))
PY
export PYTHONPATH="$mega_moe_bootstrap_dir:$PYTHONPATH"
```

## Offline Compilation

Offline compilation does not access the NPU. By default, it only writes compilation results to the DSL cache; when `--program-dir` is specified, it additionally generates a single
`mega_moe.so`, which is shared by all ranks. Precompilation and on-board execution must use the same `scale_alg`, `smooth`,
`clamp`, CANN/DSL versions, target architecture, and cache directory.

```bash
# only warm the DSL cache
python test/mc2/mega_moe/compile.py --cache-only

# generate a reusable program
python test/mc2/mega_moe/compile.py \
  --program-dir /tmp/mega_moe_programs --scale-alg 0 --no-smooth --clamp 10.0
```

`--cache-dir` or `CANNBOTDSL_CACHE_DIR` must be provided. `--aic-count` / `--aiv-count` are used when platform queries
are unavailable or explicit verification is needed; the actual values must match the 32 AICs / 64 AIVs required by the layout.

## Precision Verification

CPU golden checks:

```bash
python -m pytest test/mc2/mega_moe/test_mega_moe.py -m "not npu" -q
```

8-card precision (eager + torch.compile graph mode):

```bash
python -m pytest test/mc2/mega_moe/test_mega_moe.py -m npu -q
```

`precision.py` runs all 6 standard routes by default, with `scale_alg=0` and `smooth=false`; you can adjust the configuration with
`--scale-alg`, `--smooth/--no-smooth`, `--clamp`, and `--cases`. `graph.py` compiles by itself with
`torch.compile` and does not accept offline compilation artifacts. Test-side weights and reference results are all generated by `Golden`,
including packed weights, activation inputs, and the CPU reference.

Verified:

- CPU: packed weight shapes and self-consistency of the Golden reference
- NPU: 8-card eager with 6 routes and 8-card `torch.compile` graph mode

## Performance

`perf.py` is a manual performance entry and does not enter the default CI:

```bash
python test/mc2/mega_moe/perf.py \
  --output-dir /tmp/mega_moe_perf \
  --profile-dir /tmp/mega_moe_perf_profile \
  --program-dir /tmp/mega_moe_programs
```

It collects cold L2 samples under ACLGraph batch execution and outputs `p50/p95/p99/max`, per-rank samples, and profiler
traces; `--profile` enables Level1/AIC pipe metrics. `--compare-program-dir` can compare two
`mega_moe.so` files. Performance results do not replace precision conclusions and are currently not included in CI.
