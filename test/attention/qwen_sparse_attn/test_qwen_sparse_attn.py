# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""NPU precision tests for Qwen Sparse Attention (block_size=128)."""

import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import pytest
import torch

pytestmark = pytest.mark.npu

SAMPLE_DIR = (
    Path(__file__).resolve().parents[3] / "samples" / "attention" / "qwen_sparse_attn"
)
sys.path.insert(0, str(SAMPLE_DIR))
import qwen_sparse_attn as qsa  # noqa: E402
import qwen_sparse_attn_metadata as metadata128  # noqa: E402


def _causal_mask(device):
    return torch.triu(
        torch.ones((2048, 2048), dtype=torch.int8, device=device), diagonal=1
    )


SCENARIOS = (
    "mixed",
    "reordered",
    "duplicates",
    "shuffled_pages",
    "custom_scale",
    "q_longer_than_kv",
)


@pytest.mark.parametrize(
    "input_dtype,output_dtype",
    [
        (torch.float16, torch.float16),
        (torch.float8_e4m3fn, torch.float16),
        (torch.float8_e4m3fn, torch.bfloat16),
    ],
)
def test_single_key_dtype_paths(input_dtype, output_dtype):
    """A single visible key makes the exact result V for every query head."""
    pytest.importorskip("torch_npu")
    q = torch.zeros((1, 3, 128)).to(input_dtype).npu()
    k = torch.zeros((1, 128, 1, 128)).to(input_dtype).npu()
    v = torch.full((1, 128, 1, 128), 0.5).to(input_dtype).npu()
    indices = torch.zeros((1, 1, 1), dtype=torch.int32).npu()
    counts = torch.ones((1, 1), dtype=torch.int32).npu()
    cu = torch.tensor([0, 1], dtype=torch.int64).npu()
    lengths = torch.ones(1, dtype=torch.int32).npu()
    table = torch.zeros((1, 1), dtype=torch.int32).npu()
    planned = metadata128.qwen_sparse_attn_metadata(
        indices, counts, cu, lengths, q, table, seqused_q=lengths, pack_queries=10
    )
    mode = (
        qsa.QuantMode.FP8_FULL_QUANT
        if input_dtype == torch.float8_e4m3fn
        else qsa.QuantMode.NO_QUANT
    )
    actual, _ = qsa.qwen_sparse_attn(
        q,
        k,
        v,
        indices,
        counts,
        [1, 128],
        attn_mask=_causal_mask(q.device),
        cu_seqlens_q=cu,
        seqused_q=lengths,
        seqused_kv=lengths,
        block_table=table,
        metadata=planned,
        quant_mode=mode,
        attention_out_dtype=output_dtype,
    )
    torch.npu.synchronize()
    assert actual.dtype == output_dtype
    torch.testing.assert_close(
        actual.cpu(), torch.full((1, 3, 128), 0.5, dtype=output_dtype), rtol=0, atol=0
    )


def _cube_dot(lhs, rhs):
    acc = torch.zeros(lhs.shape[0], rhs.shape[1], dtype=torch.float32)
    lhs, rhs = lhs.double(), rhs.double()
    for begin in range(0, lhs.shape[1], 16):
        end = begin + 16
        acc = (acc.double() + lhs[:, begin:end] @ rhs[begin:end]).float()
    return acc


def _make_block128(scenario):
    generator = torch.Generator().manual_seed(7301)
    q = (torch.randn(5, 24, 128, generator=generator) * 0.3).bfloat16()
    k = torch.randn(8, 128, 2, 128, generator=generator).bfloat16()
    v = torch.randn(8, 128, 2, 128, generator=generator).bfloat16()
    cu = torch.tensor([0, 3, 5], dtype=torch.int64)
    used = torch.tensor([3, 1], dtype=torch.int32)
    kv = torch.tensor([258, 129], dtype=torch.int32)
    table = torch.tensor([[5, 2, 7, 1], [3, 0, 6, 4]], dtype=torch.int32)
    indices = torch.zeros(2, 5, 5, dtype=torch.int32)
    for head in range(2):
        values = [1, 0, 2, -1, 3] if head == 0 else [2, 1, 1, -1, 3]
        # every token of a head selects the same block ids; the values land in
        # slots 0..4, which is what counts[h][token] = 5 makes the kernel read
        indices[head] = torch.tensor(values, dtype=torch.int32)
    counts = torch.full((2, 5), 5, dtype=torch.int32)
    counts[0, 1] = 0
    scale = 0.0
    if scenario == "reordered":
        indices[..., :3] = indices[..., :3].flip(-1)
    elif scenario == "duplicates":
        indices[..., :3] = indices[..., :1]
    elif scenario == "shuffled_pages":
        table = table.flip(-1).contiguous()
    elif scenario == "custom_scale":
        scale = 0.125
    elif scenario == "q_longer_than_kv":
        kv[0] = 2
        indices[:, :3].zero_()
        counts[:, :3].fill_(1)
    return (q, k, v, indices, counts, cu, kv, table), used, scale


def _golden_block128(args, used, scale):
    q, k, v, indices, counts, cu, kv, table = args
    out = torch.zeros_like(q)
    scale = float(torch.tensor(scale or 128**-0.5).bfloat16().float())
    group = q.shape[1] // k.shape[2]
    for batch in range(cu.numel() - 1):
        lo, _hi = int(cu[batch]), int(cu[batch + 1])
        qlen = int(used[batch])
        if int(kv[batch]) == 0:
            continue
        for token in range(lo, lo + qlen):
            position = int(kv[batch]) - qlen + token - lo
            for head in range(k.shape[2]):
                group_start = head * group
                group_end = group_start + group
                query = q[token, group_start:group_end].float()
                maximum = torch.full((group,), -3e38)
                denominator = torch.zeros(group)
                numerator = torch.zeros(group, 128)
                for slot in range(int(counts[head, token])):
                    logical = int(indices[head, token, slot])
                    if logical < 0 or logical >= table.shape[1]:
                        continue
                    valid = min(128, max(0, position - logical * 128 + 1))
                    if not valid:
                        continue
                    page = int(table[batch, logical])
                    scores = _cube_dot(
                        query, k[page, :valid, head].float().T
                    ).bfloat16()
                    scores = (
                        (scores * torch.tensor(scale, dtype=torch.bfloat16))
                        .bfloat16()
                        .float()
                    )
                    new_max = torch.maximum(maximum, scores.max(-1).values)
                    alpha = (maximum - new_max).exp()
                    probability = (scores - new_max[:, None]).exp()
                    denominator = denominator * alpha + probability.sum(-1)
                    numerator = numerator * alpha[:, None] + _cube_dot(
                        probability.bfloat16(), v[page, :valid, head]
                    )
                    maximum = new_max
                nonzero = denominator != 0
                value = torch.zeros_like(numerator)
                value[nonzero] = numerator[nonzero] / denominator[nonzero, None]
                out[token, group_start:group_end] = value.bfloat16()
    return out


def _run_block128(scenario):
    args, used, scale = _make_block128(scenario)
    expected = _golden_block128(args, used, scale)
    device = [value.npu() for value in args]
    q, k, v, indices, counts, cu, kv, table = device
    used_device = used.npu()
    planned = metadata128.qwen_sparse_attn_metadata(
        indices,
        counts,
        cu,
        kv,
        q,
        table,
        seqused_q=used_device,
    )
    actual, _ = qsa.qwen_sparse_attn(
        q,
        k,
        v,
        indices,
        counts,
        [1, 128],
        attn_mask=_causal_mask(q.device),
        cu_seqlens_q=cu,
        seqused_q=used_device,
        seqused_kv=kv,
        block_table=table,
        metadata=planned,
        softmax_scale=scale,
    )
    return actual, expected.npu()


def _make_block128_group(group):
    """构造覆盖 packed-query、GQA 分块边界和尾块的单 KV-head 用例。"""
    generator = torch.Generator().manual_seed(9100 + group)
    token_num = 5
    q = (torch.randn(token_num, group, 128, generator=generator) * 0.3).bfloat16()
    k = torch.randn(4, 128, 1, 128, generator=generator).bfloat16()
    v = torch.randn(4, 128, 1, 128, generator=generator).bfloat16()
    indices = torch.tensor([[[0, 1, 2] for _ in range(token_num)]], dtype=torch.int32)
    counts = torch.full((1, token_num), 3, dtype=torch.int32)
    cu = torch.tensor([0, token_num], dtype=torch.int64)
    used = torch.tensor([token_num], dtype=torch.int32)
    # Query 位置为 255..259：前两页完整可见，第三页逐 token 增长。
    kv = torch.tensor([260], dtype=torch.int32)
    table = torch.tensor([[0, 1, 2, 3]], dtype=torch.int32)
    return (q, k, v, indices, counts, cu, kv, table), used


def _run_block128_group(group):
    args, used = _make_block128_group(group)
    expected = _golden_block128(args, used, 0.0)
    q, k, v, indices, counts, cu, kv, table = [value.npu() for value in args]
    pack_queries = max(1, 32 // group)
    planned = metadata128.qwen_sparse_attn_metadata(
        indices,
        counts,
        cu,
        kv,
        q,
        table,
        seqused_q=used.npu(),
        pack_queries=pack_queries,
    )
    actual, _ = qsa.qwen_sparse_attn(
        q,
        k,
        v,
        indices,
        counts,
        [1, 128],
        attn_mask=_causal_mask(q.device),
        cu_seqlens_q=cu,
        seqused_q=used.npu(),
        seqused_kv=kv,
        block_table=table,
        metadata=planned,
    )
    return actual, expected.npu()


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_block128_precision(scenario):
    pytest.importorskip("torch_npu")
    actual, expected = _run_block128(scenario)
    torch.npu.synchronize()
    error = (actual.float() - expected.float()).abs()
    over = error > 5e-3 * expected.float().abs()
    assert torch.isfinite(actual).all()
    assert int(over.sum()) * 200 <= actual.numel(), (
        f"{scenario} max_abs={error.max().item():.3e}, over={int(over.sum())}/{actual.numel()}"
    )


@pytest.mark.parametrize("group", [3, 7, 8, 10, 12, 16, 17, 31, 32, 33, 64, 65, 128])
def test_block128_group_precision(group):
    pytest.importorskip("torch_npu")
    actual, expected = _run_block128_group(group)
    torch.npu.synchronize()
    error = (actual.float() - expected.float()).abs()
    over = error > 5e-3 * expected.float().abs()
    assert torch.isfinite(actual).all()
    assert int(over.sum()) * 200 <= actual.numel(), (
        f"group={group} max_abs={error.max().item():.3e}, over={int(over.sum())}/{actual.numel()}"
    )


# Functional, typical serving and performance workload matrix.


@dataclass(frozen=True)
class Case:
    name: str
    category: str
    qlens: tuple
    kvlens: tuple
    heads: int
    kvheads: int
    topk: int
    pattern: str = "global_recent"
    scale: float = 0.0


MODES = {
    "bf16": (torch.bfloat16, torch.bfloat16),
    "fp16": (torch.float16, torch.float16),
    "fp8_fp16": (torch.float8_e4m3fn, torch.float16),
    "fp8_bf16": (torch.float8_e4m3fn, torch.bfloat16),
}

# Maximum total packed Query tokens in the compiled template, not per request.
MAX_QUERY_TOKENS = 16384

# Functional cases isolate semantics; the existing 22 boundary tests remain.
FUNCTIONAL = (
    Case(
        "ragged_empty_tail",
        "functional",
        (9, 5, 1),
        (129, 257, 0),
        24,
        2,
        5,
        "invalid_duplicate",
        0.125,
    ),
    Case("gqa_multichunk", "functional", (17,), (1025,), 130, 2, 8),
    Case("causal_full_prefill", "functional", (128,), (128,), 8, 2, 1),
    Case("topk256_boundary", "functional", (1,), (32768,), 32, 1, 256),
)

# Synthetic inference workloads; head configurations are not model claims.
TYPICAL = (
    Case("batched_decode_8k", "typical", (1,) * 8, (8192,) * 8, 32, 4, 16),
    Case("long_decode_64k", "typical", (1,) * 4, (65536,) * 4, 32, 4, 64),
    Case(
        "ragged_mixed_serving",
        "typical",
        (1, 16, 64, 128),
        (1024, 4097, 16384, 8192),
        32,
        4,
        16,
    ),
    Case("chunked_prefill_512", "typical", (512,), (8192,), 32, 4, 16),
    Case("prompt_prefill_1024", "typical", (1024,), (1024,), 32, 4, 8),
)

# Every performance shape is precision checked before timed repetitions.
PERFORMANCE = (
    Case("throughput_batch32", "performance", (1,) * 32, (8192,) * 32, 32, 4, 32),
    Case("context_128k", "performance", (1,), (131072,), 64, 8, 64),
    Case("sparse_topk256", "performance", (1,) * 4, (65536,) * 4, 32, 4, 256),
    Case("prefill_512_topk32", "performance", (512,), (16384,), 32, 4, 32),
)

# Large workloads are kept explicit so B, per-request S_Q/S_KV and T cannot
# be confused. These are real allocations; requests never share KV pages.
LARGE_TYPICAL = (
    Case("batch128_decode_sq1_skv1024", "typical", (1,) * 128, (1024,) * 128, 32, 4, 8),
    Case(
        "batch256_decode_sq1_skv2048", "typical", (1,) * 256, (2048,) * 256, 32, 4, 16
    ),
    Case(
        "batch128_decode_sq1_skv16384", "typical", (1,) * 128, (16384,) * 128, 32, 4, 32
    ),
    Case("prefill_sq2048_skv2048", "typical", (2048,), (2048,), 32, 4, 16),
    Case("prefill_sq16384_skv16384", "typical", (16384,), (16384,), 32, 4, 32),
)

LARGE_PERFORMANCE = (
    Case(
        "batch256_decode_sq1_skv16384",
        "performance",
        (1,) * 256,
        (16384,) * 256,
        32,
        4,
        32,
    ),
)


def _make_workload_inputs(case, mode):
    """Build CPU source data, shuffled physical pages and causal sparse lists."""
    input_dtype, _ = MODES[mode]
    generator = torch.Generator().manual_seed(1963)
    lengths = torch.tensor(case.qlens, dtype=torch.int32)
    kv = torch.tensor(case.kvlens, dtype=torch.int32)
    cu = torch.cat((torch.zeros(1, dtype=torch.int64), lengths.long().cumsum(0)))
    tokens = int(cu[-1])
    maxpages = max(1, (max(case.kvlens) + 127) // 128)
    batch = len(case.qlens)
    if not 0 < tokens <= MAX_QUERY_TOKENS:
        raise ValueError(f"Total Query tokens {tokens} exceeds {MAX_QUERY_TOKENS}")
    pages = batch * maxpages
    q = (torch.randn(tokens, case.heads, 128, generator=generator) * 0.3).to(
        input_dtype
    )
    k = torch.randn(pages, 128, case.kvheads, 128, generator=generator).to(input_dtype)
    v = torch.randn(pages, 128, case.kvheads, 128, generator=generator).to(input_dtype)
    table = torch.randperm(pages, generator=generator).reshape(batch, maxpages).int()
    indices = torch.full((case.kvheads, tokens, case.topk), -1, dtype=torch.int32)
    counts = torch.zeros((case.kvheads, tokens), dtype=torch.int32)
    for b, (qlen, kvlen) in enumerate(zip(case.qlens, case.kvlens)):
        lo, hi = int(cu[b]), int(cu[b + 1])
        npages = (kvlen + 127) // 128
        count = min(case.topk, npages)
        # Half distributed global blocks, half contiguous recent blocks.
        recent = (count + 1) // 2
        selected = list(range(npages - recent, npages))
        if count > recent:
            selected = (
                torch.linspace(0, npages - recent - 1, count - recent).int().tolist()
                + selected
            )
        if case.pattern == "invalid_duplicate":
            selected = [0, 0, -1, maxpages + 3, max(0, npages - 1)]
            count = case.topk
        for head in range(case.kvheads):
            order = torch.tensor(selected, dtype=torch.int32).roll(head)
            if count:
                indices[head, lo:hi, :count] = order
            counts[head, lo:hi] = count
        if case.pattern == "invalid_duplicate" and qlen > 1:
            counts[0, lo + 1] = 0
    return (q, k, v, indices, counts, cu, kv, table), lengths


def _workload_cube_dot(lhs, rhs):
    """FP64 multiply, FP32 accumulation at each 16-wide Cube boundary."""
    out = torch.zeros(lhs.shape[0], rhs.shape[1], dtype=torch.float32)
    lhs, rhs = lhs.double(), rhs.double()
    for start in range(0, lhs.shape[1], 16):
        end = start + 16
        out = (out.double() + lhs[:, start:end] @ rhs[start:end]).float()
    return out


def _golden_workload(args, lengths, mode, scale):
    """Independent CPU online attention; never consumes planner output.

    It models score/P casts, FP8 P*448 and duplicate multiplicity explicitly.
    All output elements are compared, including empty attention rows.
    """
    q, k, v, indices, counts, cu, kv, table = args
    input_dtype, output_dtype = MODES[mode]
    fp8 = input_dtype == torch.float8_e4m3fn
    score_dtype = output_dtype
    scale = float(torch.tensor(scale or 128**-0.5).to(score_dtype).float())
    group = q.shape[1] // k.shape[2]
    out = torch.zeros(q.shape, dtype=output_dtype)
    for b in range(lengths.numel()):
        batch_lo, batch_hi = int(cu[b]), int(cu[b + 1])
        for lo in range(batch_lo, batch_hi, 256):
            hi = min(lo + 256, batch_hi)
            positions = (
                int(kv[b])
                - int(lengths[b])
                + torch.arange(lo - batch_lo, hi - batch_lo)
            )
            for head in range(k.shape[2]):
                group_start = head * group
                group_end = (head + 1) * group
                query = q[lo:hi, group_start:group_end].float().reshape(-1, 128)
                rows = query.shape[0]
                maximum = torch.full((rows,), -torch.inf)
                denominator = torch.zeros(rows)
                numerator = torch.zeros(rows, 128)
                for slot in range(indices.shape[2]):
                    logical = int(indices[head, lo, slot])
                    if logical < 0 or logical >= table.shape[1]:
                        continue
                    valid = (positions - logical * 128 + 1).clamp(0, 128)
                    valid = torch.where(counts[head, lo:hi] > slot, valid, 0)
                    if not valid.any():
                        continue
                    page = int(table[b, logical])
                    scores = _workload_cube_dot(query, k[page, :, head].float().T)
                    if not fp8:
                        scores = scores.to(score_dtype).float()
                    scores *= scale
                    if not fp8:
                        scores = scores.to(score_dtype).float()
                    visible = (
                        torch.arange(128)[None, :]
                        < valid.repeat_interleave(group)[:, None]
                    )
                    scores.masked_fill_(~visible, -torch.inf)
                    next_max = torch.maximum(maximum, scores.max(-1).values)
                    safe_max = torch.where(torch.isfinite(next_max), next_max, 0)
                    alpha = (maximum - safe_max).exp()
                    probability = (scores - safe_max[:, None]).exp()
                    denominator = denominator * alpha + probability.sum(-1)
                    packed = (
                        (probability * 448).to(input_dtype).float()
                        if fp8
                        else probability.to(score_dtype).float()
                    )
                    numerator = numerator * alpha[:, None] + _workload_cube_dot(
                        packed, v[page, :, head].float()
                    )
                    maximum = next_max
                nonempty = denominator > 0
                result = torch.zeros_like(numerator)
                result[nonempty] = numerator[nonempty] / denominator[nonempty, None]
                if fp8:
                    result /= 448
                out[lo:hi, group_start:group_end] = result.reshape(
                    hi - lo, group, 128
                ).to(output_dtype)
    return out


def _measure(call, warmup=5, repeat=20):
    for _ in range(warmup):
        call()
    torch.npu.synchronize()
    samples = []
    for _ in range(repeat):
        start, end = (
            torch.npu.Event(enable_timing=True),
            torch.npu.Event(enable_timing=True),
        )
        start.record()
        result = call()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 1000)
        del result
    samples.sort()
    return {
        "min_us": samples[0],
        "median_us": (samples[9] + samples[10]) / 2,
        "warmup": warmup,
        "repeat": repeat,
    }


def _run_workload_case(case, mode, record_property):
    pytest.importorskip("torch_npu")
    torch.set_num_threads(8)
    started = perf_counter()
    args, lengths = _make_workload_inputs(case, mode)
    expected = _golden_workload(args, lengths, mode, case.scale)
    q, k, v, indices, counts, cu, kv, table = [x.npu() for x in args]
    used = lengths.npu()
    mask = torch.triu(torch.ones((2048, 2048), dtype=torch.int8), diagonal=1).npu()

    def plan():
        return metadata128.qwen_sparse_attn_metadata(
            indices, counts, cu, kv, q, table, seqused_q=used
        )

    metadata = plan()
    assert metadata[-1] == 0
    metadata_counts = metadata[3].cpu().tolist()
    chunks = (case.heads // case.kvheads + 31) // 32
    # Every output row must have a producer, even for an entirely empty KV batch.
    expected_tasks = {
        (token, head, chunk)
        for token in range(q.shape[0])
        for head in range(case.kvheads)
        for chunk in range(chunks)
    }
    task_count = metadata_counts[1]
    actual_tasks = set(zip(*metadata[1][:3, :task_count].cpu().tolist()))
    assert task_count == len(expected_tasks) and actual_tasks == expected_tasks
    mode_id = (
        qsa.QuantMode.FP8_FULL_QUANT
        if mode.startswith("fp8")
        else qsa.QuantMode.NO_QUANT
    )

    def launch():
        return qsa.qwen_sparse_attn(
            q,
            k,
            v,
            indices,
            counts,
            [1, 128],
            attn_mask=mask,
            cu_seqlens_q=cu,
            seqused_q=used,
            seqused_kv=kv,
            block_table=table,
            metadata=metadata,
            quant_mode=mode_id,
            attention_out_dtype=MODES[mode][1],
            softmax_scale=case.scale,
        )

    actual, lse = launch()
    torch.npu.synchronize()
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    assert lse.numel() == 0 and lse.dtype == torch.float32
    actual = actual.cpu().float()
    expected = expected.float()
    assert torch.isfinite(actual).all()
    error = (actual - expected).abs()
    # Predeclared, dtype-specific budgets; mixed tolerance protects near-zero values.
    rtol, atol = (5e-3, 5e-4) if MODES[mode][1] == torch.bfloat16 else (2e-3, 1e-4)
    bad = error > atol + rtol * expected.abs()
    nrmse = float(
        error.square().mean().sqrt() / expected.square().mean().sqrt().clamp_min(1e-8)
    )
    zero_rows = expected.eq(0).all(-1)
    assert actual[zero_rows].eq(0).all(), "empty causal/count rows must be exactly zero"
    result = {
        "case": case.name,
        "category": case.category,
        "mode": mode,
        "batch": len(case.qlens),
        "sq_min": min(case.qlens),
        "sq_max": max(case.qlens),
        "skv_min": min(case.kvlens),
        "skv_max": max(case.kvlens),
        "total_query_tokens": sum(case.qlens),
        "kv_cache_bytes": 2 * k.numel() * k.element_size(),
        "qlens": case.qlens,
        "kvlens": case.kvlens,
        "heads": case.heads,
        "kvheads": case.kvheads,
        "topk": case.topk,
        "elements": actual.numel(),
        "max_abs": float(error.max()),
        "nrmse": nrmse,
        "bad_fraction": float(bad.float().mean()),
        "rtol": rtol,
        "atol": atol,
        "metadata_counts": metadata_counts,
    }
    passed = float(bad.float().mean()) <= 0.005 and nrmse <= rtol
    result["precision_passed"] = passed
    if passed and case.category == "performance":
        result["main_operator_event"] = _measure(launch)
        result["metadata_event"] = _measure(plan)
    result["elapsed_s"] = perf_counter() - started
    record_property("qsa_result", json.dumps(result))
    report = os.environ.get("QSA_RESULTS_JSONL")
    if report:
        with open(report, "a", encoding="utf-8") as stream:
            stream.write(json.dumps(result) + "\n")
    print("QSA_RESULT " + json.dumps(result), flush=True)
    assert passed, result


@pytest.mark.parametrize("mode", tuple(MODES))
@pytest.mark.parametrize("case", FUNCTIONAL, ids=lambda c: c.name)
def test_functional(case, mode, record_property):
    _run_workload_case(case, mode, record_property)


@pytest.mark.slow
@pytest.mark.parametrize("mode", tuple(MODES))
@pytest.mark.parametrize("case", TYPICAL, ids=lambda c: c.name)
def test_typical(case, mode, record_property):
    _run_workload_case(case, mode, record_property)


@pytest.mark.slow
@pytest.mark.parametrize("mode", ("bf16", "fp8_bf16"))
@pytest.mark.parametrize("case", PERFORMANCE, ids=lambda c: c.name)
def test_performance(case, mode, record_property):
    _run_workload_case(case, mode, record_property)


@pytest.mark.slow
@pytest.mark.parametrize("mode", tuple(MODES))
@pytest.mark.parametrize("case", LARGE_TYPICAL, ids=lambda c: c.name)
def test_large_typical(case, mode, record_property):
    _run_workload_case(case, mode, record_property)


@pytest.mark.slow
@pytest.mark.parametrize("mode", ("bf16", "fp8_bf16"))
@pytest.mark.parametrize("case", LARGE_PERFORMANCE, ids=lambda c: c.name)
def test_large_performance(case, mode, record_property):
    _run_workload_case(case, mode, record_property)
