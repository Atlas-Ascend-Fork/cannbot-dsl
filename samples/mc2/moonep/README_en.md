# MoonEP

## Applicable Products

| Product | Supported |
| :--- | :---: |
| <term>Ascend 950DT products</term> | √ |
| <term>Ascend 950PR products</term> | √ |
| <term>Atlas A3 products</term> | × |
| <term>Atlas A2 products</term> | × |
| <term>Atlas 200I/500 A2 inference products</term> | × |
| <term>Atlas inference products</term> | × |
| <term>Atlas training products</term> | × |

## Description

MoonEP is a communication library for EP (Expert Parallelism). It uses dynamic redundant experts to fully balance the token load of each rank.

- Processing chain: inside `dispatch`, planning is performed first (generating `cu_seqlens`, `experts_to_copy`, `vtopk`, and so on) before tokens are dispatched. `prefetch_weight` pushes the weights of this rank to the slots of each rank, `combine` collects token outputs, and `reduce_grad` accumulates replica gradients back to home.
- Planning results can be reused across calls and across forward/backward. The return paths of `plan` / `prefetch_weight` / `reduce_grad` do not perform host synchronization.
- All computation is integer-based. With fixed inputs, outputs are bit-identical (deterministic).
- `dispatch` / `combine` are carried by the ElasticBuffer of `cann_ops_transformer`, and the other three operators use the MoonEP private workspace.

`Buffer` encapsulates the four external APIs `dispatch`, `prefetch_weight`, `combine`, and `reduce_grad`. Planning (plan) is completed inside `dispatch` and is not separately exposed. The same `group` is used for both the MoonEP context and the ElasticBuffer. The backward `dispatch` directly passes `plan=` to reuse the planning result. For construction, parameters, and call samples, see below.

## Parameters

### Buffer Construction

```python
Buffer(
    S, H, Hp, K, E, num_ep_ranks, group,
    num_sms=None, token_padding=128,
    *, weight_dtype="bf16", grad_dtype="bf16", slots=1,
)
```

| Parameter | Input/Output | Description | Data Type | Data Format |
| :--- | :--- | :--- | :--- | :--- |
| `S` | Input | Number of tokens per rank | int | ND |
| `H` | Input | hidden size, which is also the expert FFN input dimension | int | ND |
| `Hp` | Input | Expert FFN intermediate dimension, with the weight row width `W = H × Hp` | int | ND |
| `K` | Input | top-k per token | int | ND |
| `E` | Input | Total number of experts in the EP group | int | ND |
| `num_ep_ranks` | Input | Required; number of ranks in the EP group, in the range 2–128, and must equal the world size of `group` | int | ND |
| `group` | Input | Required; the communicator shared by the MoonEP context and the ElasticBuffer | ProcessGroup | - |
| `num_sms` | Optional Input | Reserved parameter: number of AIV cores used by the MoonEP kernel, in the range 1–device AIV core count. Currently only `None` is supported | int | ND |
| `token_padding` | Optional Input | Reserved parameter, currently not effective | int | ND |
| `weight_dtype` | Optional Input | Finalized weight data type | str or torch.dtype | ND |
| `grad_dtype` | Optional Input | Finalized gradient data type, defaulting to `bf16` | str or torch.dtype | ND |
| `slots` | Optional Input | Number of weight window slots, with 2 for inter-layer pipelining | int | ND |

Construction is a collective call, including workspace registration and UbMem connection setup. The ElasticBuffer is lazily constructed at the first `dispatch` / `combine`. All EP ranks must execute with the same parameters and in the same order.

API constraints:

- `S >= 1`, `H >= 1`, and `Hp >= 1`, and `W` is a multiple of 64. `K >= 1`.
- `num_ep_ranks` is in the range 2–128 and must equal the world size of `group`. `E <= 1024` and `E % R == 0` (R is `num_ep_ranks`).
- `group` is a required parameter and accepts only `ProcessGroup`.
- `num_sms` is a reserved parameter and currently supports only `None` (running on all AIV cores of the device). Other values are rejected.
- `token_padding` is a reserved parameter and is currently not effective.
- `weight_dtype` takes `bf16` / `fp16` / `e4m3fn` / `e5m2`, and `grad_dtype` takes `bf16` / `fp16` / `fp32`.
- `slots >= 1`, consistent across the whole chain.

### dispatch

```python
dispatch(hidden_sh, route_weights_sk=None, topk_experts_sk=None,
         tokens_per_expert=None, *, plan=None, do_cpu_sync=True)

# Forward: create the plan + dispatch
hidden_nvsh, route_weights_nvs, cu_seqlens, plan = dispatch(
    hidden_sh, route_weights_sk, topk_experts_sk, tokens_per_expert,
)
# Backward: reuse the forward plan
grad_expert_output_nvsh, _, _, _ = dispatch(grad_output_sh, plan=plan)
```

| Parameter | Input/Output | Description | Data Type | Data Format |
| :--- | :--- | :--- | :--- | :--- |
| `hidden_sh` | Input | Forward tokens / backward output gradients, shape `(S, H)` | BFLOAT16, FLOAT16 | ND |
| `route_weights_sk` | Optional Input | Forward routing weights, shape `(S, K)`, internally converted to fp32 | FLOAT32 | ND |
| `topk_experts_sk` | Optional Input | Forward top-k expert indexes, shape `(S, K)` | INT32 | ND |
| `tokens_per_expert` | Optional Input | Forward expert counts, shape `(E,)` | INT32 | ND |
| `plan` | Optional Input | Backward reuses the forward plan; mutually exclusive with routing parameters | MoonepPlan | - |
| `do_cpu_sync` | Optional Input | True (default) allocates the receiving area precisely; False allocates by worst-case capacity | BOOL | - |
| `hidden_nvsh` | Output | Receiving area, shape `(cap, H)`, with the same dtype as the input | Same as input | ND |
| `route_weights_nvs` | Output | Routing weights of received rows, shape `(cap,)`; None in backward | FLOAT32 | ND |
| `cu_seqlens` | Output | Segment offsets of the forward plan (`plan.cu_seqlens`) | INT32 | ND |
| `plan` | Output | `MoonepPlan` newly created in forward / returned as is in backward | MoonepPlan | - |

API constraints:

- The forward must pass `topk_experts_sk` and `tokens_per_expert`, and `route_weights_sk` is optional. The backward must pass `plan=` with empty routing parameters.
- `hidden_sh` must be exactly `(S, H)`, and `route_weights_sk` / `topk_experts_sk` must be exactly `(S, K)`. Tensors must be on the NPU.
- `hidden_sh` must be bf16/fp16 and contiguous (same rule as the `hidden_nvsh` of `combine`).
- Internally, `plan.vtopk` is used as `topk_idx`, `num_experts = 2E`, and the per-rank capacity `nmtr = S`.

### MoonepPlan Structure

`MoonepPlan` is the planning handle returned by the `dispatch` forward, implemented as a `NamedTuple`. The field order is fixed, and it can be unpacked as a 5-tuple or accessed by attribute.

| Field | Shape | Data Type | Description |
| :--- | :--- | :--- | :--- |
| `dst_n` | `(N,)` | INT32 | Zero placeholder. The vtopk-only fast path does not compute it, and it is always 0 |
| `cu_seqlens` | `(2*epn,)` | INT32 | Segment offsets of each rank, by which GMM splits expert segments |
| `experts_to_copy` | `(R, epn)` | INT32 | Replica list: the cell at row `r` and column `s` is the source rank of the s-th expert slot of rank `r`. `-1` means the slot has no remote replica |
| `src_n` | `(N,)` | INT32 | Zero placeholder, same as `dst_n` |
| `vtopk` | `(S, K)` | INT32 | Virtual expert ids (extended space `2E`), the routing basis of dispatch / combine |

Here `N = S × K`, `epn = E / R`, and `R = num_ep_ranks`.

- `experts_to_copy` is also the input of `prefetch_weight` and `reduce_grad`, and `vtopk` is directly used as the `topk_idx` of `dispatch`.
- The return path does not perform host synchronization. Overflow and layout invariants are deferred to the tail validation of the next MoonEP operator.
- `plan` can be reused across calls and across forward/backward. Another same-direction `dispatch` cannot be inserted between `dispatch → combine` of the same direction.

### prefetch_weight

```python
prefetch_weight(
    *, plan, local_gate_weight=None, local_up_weight=None,
    local_down_weight=None, local_gate_up_weight=None,
    local_gate_scales=None, local_up_scales=None, local_down_scales=None,
    local_gate_up_scales=None, async_finish=False, slot=0,
)

# 3 groups: the return values are the weight view tuple and the scale view tuple in order
(gate_pb, up_pb, down_pb), (gate_sb, up_sb, down_sb) = prefetch_weight(
    plan=plan,
    local_gate_weight=w1, local_up_weight=w3, local_down_weight=w2,
    local_gate_scales=s1, local_up_scales=s3, local_down_scales=s2,
)
# W13 interleaved
(gate_up_pb, down_pb), (gate_up_sb, down_sb) = prefetch_weight(
    plan=plan, local_gate_up_weight=w13, local_down_weight=w2,
    local_gate_up_scales=s13, local_down_scales=s2,
)
```

| Parameter | Input/Output | Description | Data Type | Data Format |
| :--- | :--- | :--- | :--- | :--- |
| `plan` | Input | `MoonepPlan` returned by dispatch | MoonepPlan | - |
| `local_gate_weight` | Optional Input | gate home weight, shape `(epn, ...)`. Required in the 3-group form | Construction `weight_dtype` | ND |
| `local_up_weight` | Optional Input | up home weight, shape `(epn, ...)`. Required in the 3-group form | Construction `weight_dtype` | ND |
| `local_down_weight` | Input | down home weight, shape `(epn, ...)`. Required in both the 3-group and W13 forms | Construction `weight_dtype` | ND |
| `local_gate_up_weight` | Optional Input | W13 interleaved weight, with one row of 2W per expert. Choose one of it and gate/up | Construction `weight_dtype` | ND |
| `local_gate_scales` | Optional Input | mxfp8 scales of gate, shape `(epn, Sg)`. Used in the 3-group form | FLOAT8_E8M0FNU | ND |
| `local_up_scales` | Optional Input | mxfp8 scales of up, shape `(epn, Sg)`. Used in the 3-group form | FLOAT8_E8M0FNU | ND |
| `local_down_scales` | Optional Input | mxfp8 scales of down, shape `(epn, Sg)`. Used in both the 3-group and W13 forms | FLOAT8_E8M0FNU | ND |
| `local_gate_up_scales` | Optional Input | W13 interleaved scales, with row width covering 2W. Used only in the W13 form | FLOAT8_E8M0FNU | ND |
| `async_finish` | Optional Input | True returns the initiating stream event | BOOL | - |
| `slot` | Optional Input | Window slot, `0 <= slot < slots` | int | - |
| `gate_pb` | Output | gate weight view `[2*epn, Wg]`. Returned in the 3-group form | Same as weight | ND |
| `up_pb` | Output | up weight view `[2*epn, Wg]`. Returned in the 3-group form | Same as weight | ND |
| `down_pb` | Output | down weight view `[2*epn, Wg]`. Returned in both the 3-group and W13 forms | Same as weight | ND |
| `gate_up_pb` | Output | W13 interleaved weight view, with row width 2W. Returned only in the W13 form | Same as weight | ND |
| `scales` | Output | Scale view tuple, corresponding to the weights group by group, with row width `Sg`. An empty tuple when not quantized | FLOAT8_E8M0FNU | ND |

API constraints:

- Choose one of the 3 groups (gate + up + down) and W13 (gate_up + down). W13 does not accept independent gate/up parameters.
- The group count and the row width of each group are finalized after the first call and must stay consistent afterwards. The dtypes of groups are identical and equal to the construction `weight_dtype`.
- mxfp8 two-way contract: fp8 weights must pass scales, and weights must be fp8 when scales are passed. The scale type is fixed to `float8_e8m0fnu`, and the row width must be a multiple of 32B.
- `0 <= slot < slots`. The total width must not exceed the capacity reserved as `3W` at construction. **The content of empty slots is undefined** (equivalent to `torch.empty`, possibly zero or residual values of the previous round). The segment length of empty slots in `cu_seqlens` is always 0, and they do not participate in computation.
- Returns the `(views, scales)` tuple: `views` is the weight view tuple (3 groups or 2 groups), and `scales` is the corresponding scale view tuple group by group, which is an empty tuple when not quantized. When `async_finish=True`, `((views, scales), event)` is returned.

### combine

```python
combine(*, plan, hidden_nvsh, route_weights_nvs=None)

output_sh, gathered_route_weights_sk, _ = combine(
    plan=plan, hidden_nvsh=expert_output_nvsh,
    route_weights_nvs=route_weights_nvs,
)
grad_hidden_sh, _, _ = combine(plan=plan, hidden_nvsh=grad_hidden_nvsh)
```

| Parameter | Input/Output | Description | Data Type | Data Format |
| :--- | :--- | :--- | :--- | :--- |
| `plan` | Input | `MoonepPlan` used by the same-direction dispatch | MoonepPlan | - |
| `hidden_nvsh` | Input | Expert outputs, shape `(cap, H)`. Tail rows must be zero-padded to cap | BFLOAT16, FLOAT16 | ND |
| `route_weights_nvs` | Optional Input | Weights passed to dispatch in forward; not passed in backward | FLOAT32 | ND |
| `output_sh` | Output | Collected results in token main order, shape `(S, H)` | Same as input | ND |
| `gathered_route_weights_sk` | Output | Collected weights, shape `(S, K)`; None in backward | FLOAT32 | ND |
| `_` | Output | Always None (internal handles are not exposed) | - | - |

API constraints:

- No `handle` argument: with `route_weights_nvs`, it is forward. When not passed, the direction is inferred from the unconsumed dispatch handle. If forward and backward handles both exist, an ambiguity error is reported. Another same-direction dispatch cannot be inserted between `dispatch → combine` of the same direction.
- `hidden_nvsh` must be bf16/fp16 and contiguous. `route_weights_nvs` must be contiguous 1D float32, with a length equal to the row count of `hidden_nvsh`.
- Handles of forward and backward must not be mixed. When `route_weights_nvs=None`, `gathered_route_weights_sk` is also None.

### reduce_grad

```python
reduce_grad(
    *, plan, local_gate_grad=None, local_up_grad=None,
    local_down_grad=None, local_gate_up_grad=None, async_finish=False,
)

# 3 groups
gate_rb, up_rb, down_rb = reduce_grad(
    plan=plan,
    local_gate_grad=dw1, local_up_grad=dw3, local_down_grad=dw2,
)
# W13 interleaved
gate_up_rb, down_rb = reduce_grad(
    plan=plan, local_gate_up_grad=dw13, local_down_grad=dw2,
)
```

| Parameter | Input/Output | Description | Data Type | Data Format |
| :--- | :--- | :--- | :--- | :--- |
| `plan` | Input | `MoonepPlan` returned by dispatch | MoonepPlan | - |
| `local_gate_grad` | Optional Input | full-dW of gate, `(2*epn, Wg)` or `(2*epn, Hp, H)`. Required in the 3-group form | Construction `grad_dtype` | ND |
| `local_up_grad` | Optional Input | full-dW of up, `(2*epn, Wg)` or `(2*epn, Hp, H)`. Required in the 3-group form | Construction `grad_dtype` | ND |
| `local_down_grad` | Input | full-dW of down, `(2*epn, Wg)` or `(2*epn, Hp, H)`. Required in both the 3-group and W13 forms | Construction `grad_dtype` | ND |
| `local_gate_up_grad` | Optional Input | W13 interleaved full-dW, with row width 2W. Required only in the W13 form | Construction `grad_dtype` | ND |
| `async_finish` | Optional Input | True returns the initiating stream event | BOOL | - |
| `gate_rb` | Output | gate merged result `(epn, Wg)`. Returned in the 3-group form | Same as gradient | ND |
| `up_rb` | Output | up merged result `(epn, Wg)`. Returned in the 3-group form | Same as gradient | ND |
| `down_rb` | Output | down merged result `(epn, Wg)`. Returned in both the 3-group and W13 forms | Same as gradient | ND |
| `gate_up_rb` | Output | W13 interleaved merged result, with row width 2W. Returned only in the W13 form | Same as gradient | ND |

API constraints:

- Gradients are 2 or 3 groups of full-dW: the first `epn` rows are home seeds and the last `epn` rows are replica dW, with row order consistent with the `prefetch_weight` views.
- The dtypes of groups are identical and equal to the construction-time `grad_dtype`. `Wg` must be a multiple of 64.
- Accuracy bound: replica gradients are accumulated on-chip in fp32 (16-bit gradients are converted to fp32 during merging) and then written back to the original dtype in one pass. The error of bf16 (7 mantissa bits) is <= 2^-8, the error of fp16 (10 mantissa bits) is <= 2^-11, and the error of fp32 (23 mantissa bits) is <= (R-1)·2^-24, that is, the rounding accumulation of R-1 fp32 additions. With fixed inputs, the element-wise addition sequence is constant, and outputs are bit-reproducible.
- Timing: later than the last read of the weights of this layer and earlier than the `prefetch_weight` of the next layer. When `async_finish=True`, `(buffers, event)` is returned.

### Auxiliary APIs

- `barrier()`: symmetric heap spin barrier within the group (the epoch increases monotonically, and the flag preserves ordering with data on the same channel, without going through HCCL collective communication). When it returns, the work initiated on earlier streams by each rank of the whole group is complete. Typical usages: ① confirming the readiness of the whole group during phase switching or debugging; ② establishing cross-rank ordering guarantees before reusing MoonEP buffers that are readable and writable by peers (symmetric heap windows and `prefetch_weight` replica slots), such as "this rank writes replica slots → `barrier()` → push in the next round" in multi-round weight prefetch, and aligning the whole group before reusing or validating windows in the `async_finish=True` path.
- `destroy(*, release_group=False, release_eb=False)`: idempotent release. By default, the communicator and the ElasticBuffer are not destroyed, and the WORLD group is never destroyed. Pass `True` to explicitly release non-WORLD groups / EB.
- Query attributes: `rank`, `rank_size`, `epn`, `H`, `Hp`, `slots`, `weight_dtype`, `grad_dtype`, `layout_groups`, `heap_required_bytes`, `heap_bytes`, and `destroyed`, as well as the current values of the reserved parameters `num_sms` and `token_padding`.

## Constraints

- **Environment**: complete `dist.init_process_group(backend="hccl")` before construction. One process per card, bound with `torch.npu.set_device(local_rank)`. At least 2 cards per machine.
- **Communicator**: `group` is a required parameter, a single `ProcessGroup`, used for both the MoonEP context and the ElasticBuffer. The data plane does not occupy the external HCCL buffer of the communicator, and `hccl_buffer_size` is handled by the creator.
- **Scale and shapes**: `2 <= num_ep_ranks <= 128` and equal to the world size of the communicator. `E <= 1024`, `E % R == 0`, `S >= 1`, and `K >= 1`. S is consistent across ranks.
- **Data types**: `tokens_per_expert` / `topk_experts_sk` / `experts_to_copy` are int32. Weights support bf16 / fp16 / e4m3 / e5m2, consistent across groups. Gradients support bf16 / fp16 / fp32 and equal the construction-time finalized values. Tokens of `dispatch` / `combine` support bf16 / fp16.
- **Grouping and row width**: weights/gradients support 3 groups (commonly equal-width `(W, W, W)`) or 2 W13 groups (`(2W, W)`), with a total width upper limit of `3W` (`W = H × Hp`). `W` must be a multiple of 64.
- **Slots**: `slots >= 1`, consistent across the whole chain. `num_sms` and `token_padding` are reserved parameters, currently accepting only `None` and the default value respectively.
- **Lifecycle**: tensors returned by views and `plan` must be used up before `destroy()`. `destroy` can be called repeatedly.

## Usage

### Communicator Creation

```python
import torch.distributed as dist

ranks = list(range(dist.get_world_size()))
group = dist.new_group(
    ranks=ranks, backend="hccl", use_local_synchronization=True,
)
```

### Quick Start

```python
import torch
import torch.distributed as dist
import torch_npu
from moonep_buffer import Buffer

S, H, Hp, K, E = 4096, 7168, 2048, 8, 64
buf = Buffer(
    S, H, Hp, K, E, num_ep_ranks=dist.get_world_size(),
    group=group, slots=2,
)

hidden_nvsh, route_weights_nvs, cu_seqlens, plan = buf.dispatch(
    hidden_sh, route_weights_sk, topk_experts_sk, tokens_per_expert,
)
# When not quantized, the second return value is an empty tuple
(gate_pb, up_pb, down_pb), _ = buf.prefetch_weight(
    plan=plan,
    local_gate_weight=w1, local_up_weight=w3, local_down_weight=w2,
)
output_sh, gathered_route_weights_sk, _ = buf.combine(
    plan=plan, hidden_nvsh=expert_output_nvsh,
    route_weights_nvs=route_weights_nvs,
)
grad_expert_output_nvsh, _, _, _ = buf.dispatch(grad_output_sh, plan=plan)
grad_hidden_sh, _, _ = buf.combine(plan=plan, hidden_nvsh=grad_hidden_nvsh)
gate_rb, up_rb, down_rb = buf.reduce_grad(
    plan=plan,
    local_gate_grad=dw1, local_up_grad=dw3, local_down_grad=dw2,
)
buf.destroy()
```

### Testing and Performance

Each test file must run in an independent process / job.

```bash
# Planning (E2E golden + count audit)
python -m torch.distributed.run --nproc_per_node=8 -m pytest test/mc2/moonep/test_moonep_plan.py -q

# prefetch_weight / reduce_grad / Buffer (4 cards)
python -m torch.distributed.run --nproc_per_node=4 -m pytest test/mc2/moonep/test_prefetch_weight.py -q
python -m torch.distributed.run --nproc_per_node=4 -m pytest test/mc2/moonep/test_reduce_grad.py -q
python -m torch.distributed.run --nproc_per_node=4 -m pytest test/mc2/moonep/test_moonep_buffer.py -q

# End-to-end and token data plane (EB)
python -m torch.distributed.run --nproc_per_node=4 -m pytest test/mc2/moonep/test_e2e.py -q
python -m torch.distributed.run --nproc_per_node=8 -m pytest test/mc2/moonep/test_moonep_ep.py -q

# R>64 layout / block partitioning static regression (no cards occupied)
python -m pytest test/mc2/moonep/test_moonep_large_r.py -q
```
