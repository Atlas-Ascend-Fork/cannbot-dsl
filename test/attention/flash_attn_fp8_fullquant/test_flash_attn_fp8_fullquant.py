# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""FlashAttention FP8 全量化精度测试。"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import accumulate
import logging
import math

import pytest
import torch

from _samples_path import load_sample

flash_attn_fp8_fullquant = load_sample(
    "attention/flash_attn_fp8_fullquant/flash_attn_fp8_fullquant.py"
).flash_attn_fp8_fullquant

FP8 = torch.float8_e4m3fn
FP8_MAX = 448.0
NEG_MAX = -3.4028234663852886e38
SCALE_ROWS = 4


# 参考计算与数据构造
LOGGER = logging.getLogger(__name__)


def per_token_scale(t: torch.Tensor) -> torch.Tensor:
    """计算 BNSD 张量的逐 token 尺度：``scale=448/max(abs(x))``。"""
    row_max = t.abs().amax(dim=3, keepdim=True).clamp_min(1e-8)
    return (FP8_MAX / row_max).float()


def per_head_scale(t: torch.Tensor) -> torch.Tensor:
    """计算 BNSD 张量的逐 head 尺度：``scale=448/max(abs(x_head))``。"""
    head_max = t.abs().amax(dim=(0, 2, 3), keepdim=True).clamp_min(1e-8)
    return (FP8_MAX / head_max).float()


def quantize(t: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """执行 ``cast_fp8(clamp(x*scale, -448, 448))``。"""
    return (t.float() * scale).clamp(-FP8_MAX, FP8_MAX).to(FP8)


def broadcast_kv(n_q: int, n_kv: int, t: torch.Tensor) -> torch.Tensor:
    """将 KV head 扩展到 Q head 数。"""
    if n_q == n_kv:
        return t.contiguous()
    return t.repeat_interleave(n_q // n_kv, dim=1).contiguous()


def fa_golden(
    q_fp8,
    k_fp8,
    v_fp8,
    deq_q,
    deq_k,
    deq_v,
    *,
    causal=True,
    softmax_scale=None,
    quantize_p=True,
):
    """计算已量化 FP8 输入的全量参考结果，输入和输出均按 BNSD。

    ``S=(Q@K^T)*(deq_q/sqrt(D))*deq_k``；应用 sparse mode 3 因果 mask
    后计算 ``E=exp(S-rowmax(S))``。MM2 使用 ``P=cast_fp8(E)``，而分母
    使用 Cast 前的 ``sum(E)``，最终 ``O=(P@V)*deq_v/sum(E)``。
    """
    q = q_fp8.float()
    k = k_fp8.float()
    v = v_fp8.float()
    batch_size, num_query_heads, query_length, head_dim = q.shape
    num_kv_heads, kv_length = k.shape[1], k.shape[2]
    if softmax_scale is None:
        softmax_scale = 1.0 / math.sqrt(head_dim)

    k = broadcast_kv(num_query_heads, num_kv_heads, k)
    v = broadcast_kv(num_query_heads, num_kv_heads, v)
    dk = broadcast_kv(num_query_heads, num_kv_heads, deq_k.float())
    dv = broadcast_kv(
        num_query_heads, num_kv_heads, deq_v.float().expand(1, num_kv_heads, 1, 1)
    )
    dq = deq_q.float()

    s = torch.matmul(q, k.transpose(-1, -2))
    s = s * (dq * softmax_scale) * dk.transpose(-1, -2)

    if causal:
        qi = torch.arange(query_length).view(1, 1, -1, 1)
        ki = torch.arange(kv_length).view(1, 1, 1, -1)
        blocked = ki > (qi + (kv_length - query_length))
        s = s.masked_fill(blocked, NEG_MAX)

    m = s.amax(dim=-1, keepdim=True)
    p = torch.exp(s - m)
    denom = p.sum(dim=-1, keepdim=True)

    if quantize_p:
        p = p.clamp(-FP8_MAX, FP8_MAX).to(FP8).float()

    out = torch.matmul(p, v) * dv
    out = out / denom.clamp_min(1e-30)

    return torch.where(denom <= 0, torch.zeros_like(out), out)


def fa_golden_online(
    q_fp8,
    k_fp8,
    v_fp8,
    deq_q,
    deq_k,
    deq_v,
    *,
    s2_base_size=256,
    causal=True,
    softmax_scale=None,
    quantize_p=True,
    q_offset=0,
    q_positions=None,
    s1_full=None,
    quant_scale_p=1.0,
):
    """按 KV 分块计算与设备流水一致的在线 Softmax 参考结果。

    对每个 KV 块 ``j``：

    ``m_new=max(m_old,rowmax(S_j)-ln(quant_scale_p))``；
    ``corr=exp(m_old-m_new)``；
    ``P_j=cast_fp8(exp(S_j-m_new))``；
    ``l=l*corr+rowsum(exp(S_j-m_new))``；
    ``acc=acc*corr+(P_j@V_j)*deq_v``；最后 ``O=acc/l``。

    ``q_offset`` 和 ``s1_full`` 用于只计算部分 Q 行，同时保持其在完整
    序列中的因果位置，避免长序列 golden 占用过多 CPU 时间和内存。
    """
    q = q_fp8.float()
    k = k_fp8.float()
    v = v_fp8.float()
    batch_size, num_query_heads, query_length, head_dim = q.shape
    num_kv_heads, kv_length = k.shape[1], k.shape[2]
    if softmax_scale is None:
        softmax_scale = 1.0 / math.sqrt(head_dim)

    k = broadcast_kv(num_query_heads, num_kv_heads, k)
    v = broadcast_kv(num_query_heads, num_kv_heads, v)
    dk = broadcast_kv(num_query_heads, num_kv_heads, deq_k.float())
    dv = broadcast_kv(
        num_query_heads, num_kv_heads, deq_v.float().expand(1, num_kv_heads, 1, 1)
    )
    dq = deq_q.float()

    m = torch.full(
        (batch_size, num_query_heads, query_length, 1), NEG_MAX, dtype=torch.float32
    )
    softmax_sum = torch.zeros(
        (batch_size, num_query_heads, query_length, 1), dtype=torch.float32
    )
    acc = torch.zeros(
        (batch_size, num_query_heads, query_length, head_dim), dtype=torch.float32
    )

    if q_positions is None:
        q_positions = torch.arange(q_offset, q_offset + query_length)
    qi = q_positions.view(1, 1, -1, 1)
    delta = kv_length - (query_length if s1_full is None else s1_full)
    for start in range(0, kv_length, s2_base_size):
        stop = min(start + s2_base_size, kv_length)
        kj = k[:, :, start:stop, :]
        vj = v[:, :, start:stop, :]
        dkj = dk[:, :, start:stop, :]

        s = torch.matmul(q, kj.transpose(-1, -2))
        s = s * (dq * softmax_scale) * dkj.transpose(-1, -2)

        if causal:
            ki = torch.arange(start, stop).view(1, 1, 1, -1)
            s = s.masked_fill(ki > (qi + delta), NEG_MAX)

        m_new = torch.maximum(
            m, s.amax(dim=-1, keepdim=True) - math.log(float(quant_scale_p))
        )
        corr = torch.exp(m - m_new)
        p = torch.exp(s - m_new)
        softmax_sum = softmax_sum * corr + p.sum(dim=-1, keepdim=True)
        if quantize_p:
            p = p.clamp(-FP8_MAX, FP8_MAX).to(FP8).float()
        acc = acc * corr + torch.matmul(p, vj) * dv
        m = m_new

    out = acc / softmax_sum.clamp_min(1e-30)
    return torch.where(softmax_sum <= 0, torch.zeros_like(out), out)


def make_block_table(seq_lens, block_size, num_blocks=None, seed=1234):
    """随机生成物理块映射表。"""
    per_batch = [math.ceil(s / block_size) for s in seq_lens]
    total = sum(per_batch)
    n = num_blocks or total
    g = torch.Generator().manual_seed(seed)
    order = torch.randperm(n, generator=g)[:total]
    table = torch.full((len(seq_lens), max(per_batch)), -1, dtype=torch.int64)
    i = 0
    for b, cnt in enumerate(per_batch):
        table[b, :cnt] = order[i : i + cnt]
        i += cnt
    return table


def pack_kv_cache(
    data_fp8, scale_f32, seq_lens, block_size, block_table, num_blocks=None
):
    """构造 ``[num_blocks,Nkv,block_size+4,D]`` 的 uint8 PA 缓存。

    前 ``block_size`` 行保存 FP8 数据；末 4 行的字节重新解释为
    ``block_size`` 个 FP32 K 反量化尺度。V 缓存不传 ``scale_f32``。
    """
    batch_size, num_kv_heads, _, head_dim = data_fp8.shape
    per_batch = [math.ceil(s / block_size) for s in seq_lens]
    nb = num_blocks or sum(per_batch)
    rows = block_size + SCALE_ROWS
    cache = torch.zeros(nb, num_kv_heads, rows, head_dim, dtype=torch.uint8)

    assert rows * head_dim % 4 == 0
    scale_off = block_size * head_dim // 4
    flat = cache.reshape(nb, num_kv_heads, rows * head_dim)
    view_f32 = flat.view(torch.float32)

    for b in range(batch_size):
        for blk in range(per_batch[b]):
            pid = int(block_table[b, blk])
            s0 = blk * block_size
            s1 = min(s0 + block_size, seq_lens[b])
            n = s1 - s0
            if n <= 0:
                continue
            cache[pid, :, :n, :] = data_fp8[b, :, s0:s1, :].view(torch.uint8)
            if scale_f32 is not None:
                view_f32[pid, :, scale_off : scale_off + n] = scale_f32[b, :, s0:s1, 0]

    return flat.reshape(nb, num_kv_heads, rows, head_dim).contiguous()


def cache_f32_view(cache_u8):
    """以 FP32 视图访问同一缓存中的尺度区域，不复制底层存储。"""
    nb, nkv, rows, d = cache_u8.shape
    return (
        cache_u8.reshape(nb, nkv, rows * d)
        .view(torch.float32)
        .reshape(nb, nkv, rows * d // 4 // d, d)
    )


def gen_case(
    batch_size,
    num_query_heads,
    num_kv_heads,
    query_length,
    kv_length,
    head_dim,
    *,
    block_size=128,
    seed=0,
    causal=True,
):
    """生成输入、尺度、缓存与参考结果。"""
    g = torch.Generator().manual_seed(seed)
    q16 = torch.randn(
        batch_size, num_query_heads, query_length, head_dim, generator=g
    ).half()
    k16 = torch.randn(batch_size, num_kv_heads, kv_length, head_dim, generator=g).half()
    v16 = torch.randn(batch_size, num_kv_heads, kv_length, head_dim, generator=g).half()

    sq, sk, sv = per_token_scale(q16), per_token_scale(k16), per_head_scale(v16)
    q8, k8, v8 = quantize(q16, sq), quantize(k16, sk), quantize(v16, sv)
    dq, dk, dv = 1.0 / sq, 1.0 / sk, 1.0 / sv

    out = fa_golden(q8, k8, v8, dq, dk, dv, causal=causal)

    table = make_block_table([kv_length] * batch_size, block_size)
    k_cache = pack_kv_cache(k8, dk, [kv_length] * batch_size, block_size, table)
    v_cache = pack_kv_cache(v8, None, [kv_length] * batch_size, block_size, table)

    return {
        "q_fp8": q8,
        "k_fp8": k8,
        "v_fp8": v8,
        "deq_q": dq,
        "deq_k": dk,
        "deq_v": dv,
        "block_table": table,
        "k_cache": k_cache,
        "v_cache": v_cache,
        "golden": out,
    }


BLOCK_SIZE = 128
ULP_TOL = 6.0
FP16_RTOL = 0.005
FP16_ATOL = 0.000025
FAIL_RATIO_LIMIT = 0.005
PASS_PERCENT_LIMIT = (1.0 - FAIL_RATIO_LIMIT) * 100.0
MAX_RELATIVE_ERROR_LIMIT = 10.0
RELATIVE_FLOOR = (1.0 / (1 << 14)) / FP16_RTOL
RELATIVE_EPSILON = 1e-10


@dataclass(frozen=True)
class AttentionCase:
    name: str
    q_lengths: tuple[int, ...]
    kv_lengths: tuple[int, ...]
    heads: tuple[int, int]
    layout: str = "TND"
    mask_mode: str = "on"
    p_scale: float = 1.0
    tensor_p_scale: bool = False
    sample_reference: bool = False
    block_dim: int | None = None
    softmax_scale: float | None = None


CASES = (
    # Network shapes: TND input/output, right-aligned causal attention.
    AttentionCase(
        "network_prefill_q20480_kv20480",
        (20480,),
        (20480,),
        (16, 2),
        sample_reference=True,
    ),
    AttentionCase(
        "network_prefill_q65536_kv71680",
        (65536, 65536),
        (71680, 71680),
        (16, 2),
        sample_reference=True,
    ),
    # Typical shapes: cover both Q layouts, mask modes, and sequence tails.
    AttentionCase(
        "normal_prefill_bnsd", (512, 512), (1536, 1024), (16, 2), layout="BNSD"
    ),
    AttentionCase(
        "normal_prefill_tnd_ragged",
        (64, 257, 511),
        (320, 640, 768),
        (8, 2),
        p_scale=3.0,
        tensor_p_scale=True,
    ),
    AttentionCase(
        "typical_full_attention_mqa",
        (257, 1024, 513, 768),
        (127, 512, 63, 63),
        (52, 1),
        mask_mode="off",
    ),
    AttentionCase("typical_causal_kv_tail", (256,), (4095,), (36, 12), p_scale=128.0),
    AttentionCase(
        "typical_full_attention_bnsd",
        (512, 512),
        (384, 769),
        (16, 4),
        layout="BNSD",
        mask_mode="off",
        p_scale=448.0,
    ),
    AttentionCase(
        "typical_causal_minimum",
        (1,),
        (1,),
        (1, 1),
        block_dim=1,
    ),
    AttentionCase(
        "typical_causal_mixed_tails",
        (1, 31, 63, 64, 65, 127, 128),
        (32, 542, 94, 95, 128, 255, 129),
        (8, 1),
        p_scale=0.5,
        block_dim=2,
        softmax_scale=0.125,
    ),
    AttentionCase(
        "typical_full_attention_tensor_p",
        (64, 129),
        (128, 384),
        (16, 2),
        mask_mode="off",
        p_scale=3.0,
        tensor_p_scale=True,
        block_dim=16,
    ),
    # Preserve the original TND coverage with one case per combined scenario.
    AttentionCase(
        "typical_causal_mha_tile_boundary",
        (128, 129, 513),
        (256, 385, 576),
        (2, 2),
        p_scale=3.0,
        block_dim=8,
    ),
    AttentionCase(
        "typical_causal_decode_p448",
        (1,),
        (256,),
        (8, 4),
        p_scale=448.0,
        block_dim=4,
    ),
    AttentionCase(
        "typical_full_attention_mha_p0p5",
        (127, 256, 384),
        (382, 512, 640),
        (2, 2),
        mask_mode="off",
        p_scale=0.5,
        block_dim=12,
    ),
    AttentionCase(
        "typical_full_attention_single_core",
        (1,),
        (256,),
        (1, 1),
        mask_mode="off",
        block_dim=1,
    ),
    # Performance shapes adapted from the performance reference cases.
    AttentionCase(
        "perf_prefill_q2048_kv16384", (2048,), (16384,), (20, 2), sample_reference=True
    ),
    AttentionCase(
        "perf_decode_q1_kv4096_b4",
        (1, 1, 1, 1),
        (4096, 4096, 4096, 4096),
        (8, 8),
        mask_mode="off",
    ),
)


# 精度判定
def _fp16_ulp(value):
    if value <= 0 or not math.isfinite(value):
        return 2.0**-24
    return max(2.0 ** (math.floor(math.log2(value)) - 10), 2.0**-24)


def _ascendc_fp16_metrics(got, expected):
    """计算 AscendC FIA 的 FP16 精度指标。

    元素使用 ``rtol=0.005``、``atol=2.5e-5`` 判定；整体要求通过率
    不低于 99.5%，且失败元素最大归一化相对误差小于 10。
    """
    real = got.detach().cpu().to(torch.float32).flatten()
    expect = expected.detach().cpu().to(torch.float32).flatten()
    if real.numel() != expect.numel():
        raise ValueError(
            f"output size mismatch: npu={real.numel()} golden={expect.numel()}"
        )
    if real.numel() == 0:
        return {
            "passed": True,
            "pass_percent": 100.0,
            "fail_count": 0,
            "total": 0,
            "max_relative_error": 0.0,
            "max_abs_error": 0.0,
        }

    close = torch.isclose(real, expect, rtol=FP16_RTOL, atol=FP16_ATOL, equal_nan=True)
    mismatch = ~close
    fail_count = int(mismatch.sum().item())
    total = real.numel()
    pass_percent = (total - fail_count) / total * 100.0

    diff_abs = torch.abs(real - expect)
    denominator = torch.maximum(torch.abs(real), torch.abs(expect))
    denominator = (
        torch.maximum(
            denominator,
            torch.tensor(RELATIVE_FLOOR, dtype=torch.float32),
        )
        + RELATIVE_EPSILON
    )
    relative_error = (diff_abs / denominator)[mismatch]
    relative_error = torch.where(
        torch.isnan(relative_error) | torch.isinf(relative_error),
        torch.tensor(float("inf"), dtype=torch.float32),
        relative_error,
    )
    max_relative_error = (
        float(relative_error.max().item()) if relative_error.numel() else 0.0
    )
    max_abs_error = float(diff_abs.max().item())
    passed = (
        pass_percent >= PASS_PERCENT_LIMIT
        and max_relative_error < MAX_RELATIVE_ERROR_LIMIT
    )
    return {
        "passed": passed,
        "pass_percent": pass_percent,
        "fail_count": fail_count,
        "total": total,
        "max_relative_error": max_relative_error,
        "max_abs_error": max_abs_error,
    }


def _assert_close(got, expected, label):
    got = got.cpu().float()
    expected = expected.float()
    metrics = _ascendc_fp16_metrics(got, expected)
    scale = max(expected.abs().max().item(), 1e-30)
    ulp = metrics["max_abs_error"] / _fp16_ulp(scale)
    LOGGER.info(
        f"{label}: pass={metrics['pass_percent']:.6f}% "
        f"fail={metrics['fail_count']}/{metrics['total']} "
        f"max_re={metrics['max_relative_error']:.6g} "
        f"max_abs={metrics['max_abs_error']:.6g} "
        f"fp16_ulp={ulp:.3f} (diagnostic only)"
    )
    assert metrics["passed"], (
        f"{label}: AscendC FP16 comparison failed: "
        f"pass={metrics['pass_percent']:.6f}% "
        f"(required >= {PASS_PERCENT_LIMIT:.1f}%), "
        f"max_re={metrics['max_relative_error']:.6g} "
        f"(required < {MAX_RELATIVE_ERROR_LIMIT:g})"
    )


@dataclass(frozen=True)
class AttentionInputs:
    q: tuple[torch.Tensor, ...]
    dq: tuple[torch.Tensor, ...]
    k: torch.Tensor
    v: torch.Tensor
    dk: torch.Tensor
    dv: torch.Tensor
    k_cache: torch.Tensor
    v_cache: torch.Tensor
    block_table: torch.Tensor


def make_inputs(case, *, seed=123):
    """Generate quantized Q/K/V and paged storage for both test backends."""
    batch = len(case.q_lengths)
    nq, nkv = case.heads
    s2 = max(case.kv_lengths)
    generator = torch.Generator().manual_seed(seed)
    q8_parts, dq_parts = [], []
    for length in case.q_lengths:
        q = torch.randn(1, nq, length, 128, generator=generator).half()
        scale = per_token_scale(q)
        q8_parts.append(quantize(q, scale))
        dq_parts.append(scale.reciprocal())

    k = torch.randn(batch, nkv, s2, 128, generator=generator).half()
    v = torch.randn(batch, nkv, s2, 128, generator=generator).half()
    sk = per_token_scale(k)
    sv = per_head_scale(v)
    k8, v8, dk, dv = quantize(k, sk), quantize(v, sv), sk.reciprocal(), sv.reciprocal()
    table = make_block_table(case.kv_lengths, BLOCK_SIZE, seed=seed + 1234)

    return AttentionInputs(
        tuple(q8_parts),
        tuple(dq_parts),
        k8,
        v8,
        dk,
        dv,
        pack_kv_cache(k8, dk, case.kv_lengths, BLOCK_SIZE, table),
        pack_kv_cache(v8, None, case.kv_lengths, BLOCK_SIZE, table),
        table,
    )


def dsl_arguments(case, data):
    actual_seq = None
    if case.layout == "BNSD":
        q = torch.cat(data.q, dim=0)
        dq = torch.cat(data.dq, dim=0)
    else:
        q = torch.cat([x[0].transpose(0, 1) for x in data.q], dim=0).contiguous()
        dq = torch.cat([x[0] for x in data.dq], dim=1).contiguous()
        actual_seq = list(accumulate(case.q_lengths))
    p_scale = case.p_scale
    if case.tensor_p_scale:
        p_scale = torch.tensor([p_scale], dtype=torch.float32)
    args = (
        q,
        data.k_cache,
        data.v_cache,
        data.block_table,
        dq,
        data.dv.reshape(-1),
        max(case.q_lengths),
        max(case.kv_lengths),
        case.heads[1],
    )
    # The common KV length uses the default S2 for every batch.
    uniform_kv = len(set(case.kv_lengths)) == 1
    kwargs = dict(
        scale=case.softmax_scale,
        block_dim=case.block_dim,
        layout=case.layout,
        actual_seq=actual_seq,
        actual_seq_kv=None if uniform_kv else case.kv_lengths,
        mask_mode=case.mask_mode,
        quant_scale_p=p_scale,
    )
    return args, kwargs


def check_output(case, data, output):
    nq = case.heads[0]
    assert output.dtype == torch.float16
    if case.layout == "BNSD":
        assert output.shape == (len(case.q_lengths), nq, max(case.q_lengths), 128)
    else:
        assert output.shape == (sum(case.q_lengths), nq, 128)

    token_start = 0
    for batch, (qlen, kvlen) in enumerate(zip(case.q_lengths, case.kv_lengths)):
        token_end = token_start + qlen
        actual = (
            output[batch, :, :qlen]
            if case.layout == "BNSD"
            else output[token_start:token_end].transpose(0, 1)
        )
        token_start = token_end
        q, dq = data.q[batch], data.dq[batch]
        q_positions = None
        if case.sample_reference:
            # Preserve absolute causal positions and scan the full KV context.
            q_positions = torch.tensor(
                sorted({0, min(127, qlen - 1), min(128, qlen - 1), qlen // 2, qlen - 1})
            )
            q = q.view(torch.uint8).index_select(2, q_positions).view(FP8)
            dq = dq.index_select(2, q_positions)
            actual = actual.index_select(1, q_positions.to(actual.device))
        batch_end = batch + 1
        expected = fa_golden_online(
            q,
            data.k[batch:batch_end, :, :kvlen],
            data.v[batch:batch_end, :, :kvlen],
            dq,
            data.dk[batch:batch_end, :, :kvlen],
            data.dv,
            causal=case.mask_mode == "on",
            softmax_scale=case.softmax_scale,
            q_positions=q_positions,
            s1_full=qlen,
            quant_scale_p=case.p_scale,
        )
        _assert_close(actual, expected[0], f"{case.name}/batch-{batch}")


@pytest.mark.npu
@pytest.mark.parametrize("case", CASES, ids=lambda case: case.name)
def test_flash_attn_fp8_fullquant(case):
    data = make_inputs(case)
    args, kwargs = dsl_arguments(case, data)
    check_output(case, data, flash_attn_fp8_fullquant(*args, **kwargs))
