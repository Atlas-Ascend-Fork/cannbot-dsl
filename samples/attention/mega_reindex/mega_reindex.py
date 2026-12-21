# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


# fmt: off

"""DeepSeek V4.1 L24/L28/L32/L36 candidate-consumer indexer mega kernel."""

import functools
import math

import cannbotdsl as cbd
import torch

from .reindex_front import FrontPhases, FrontWorkspace
from .reindex_query import TailQueryPhase, get_query_tile_config
from .reindex_runtime import (CANDIDATE_BLOCK_SIZE, CANDIDATE_CAPACITY, DTYPES, HEAD_DIM, HEAD_SCALE_GROUPS,
                              HIDDEN_SIZE, INPUT_SCALE_PAIRS, MAX_KV_LENGTH, MAX_PA_PAGE_SIZE, MX_SCALE_PAIR, NUM_HEADS,
                              PA_PAGE_ALIGNMENT, PA_RECORD_BYTES, PACKED_HEAD_DIM, Q_LORA_RANK, QUERY_DIM,
                              QUERY_SCALE_PAIRS, SCALE_DTYPE, SCALE_DTYPES, SCORE_TILE_TOKENS, TOPK_ALIGNMENT,
                              ResourceCheckedProgram, check, check_nz, check_platform, signature)
from .reindex_tail import CandidatePhase, LongPaReadPhase, PaReadPhase, TailScorePhase, TailTopkPhase


class MegaReindexTailWorkspace:
    """Workspace with logical kv_s and candidate-bounded storage_kv_s for long PA."""

    def __init__(self, rows, kv_s, device, *, topk=512):
        self.rows, self.kv_s, self.topk = rows, kv_s, topk
        self.device = torch.device(device)
        # Long PA addresses logical KV through the candidate table; only the
        # bounded candidate set needs score/mask storage. Keep kv_s unchanged.
        self.storage_kv_s = min(kv_s, MAX_KV_LENGTH)
        self.padded = (self.storage_kv_s + SCORE_TILE_TOKENS - 1) // SCORE_TILE_TOKENS * SCORE_TILE_TOKENS

        def alloc(shape, dtype):
            return torch.empty(shape, device=device, dtype=dtype)

        self.q = alloc((rows, NUM_HEADS, PACKED_HEAD_DIM), torch.uint8)
        self.q_scale = alloc((rows, NUM_HEADS, HEAD_SCALE_GROUPS // MX_SCALE_PAIR, MX_SCALE_PAIR), torch.uint8)
        self.score = alloc((rows, self.padded), torch.bfloat16)
        self.indices = alloc((rows, topk), torch.int32)
        self.bias = alloc((0,), torch.float32)
        self.block_mask = alloc((rows, self.padded // CANDIDATE_BLOCK_SIZE), torch.uint8)
        self.visible_lengths = alloc((rows,), torch.int32)


class MegaReindex:
    """``dynamic_rows`` binds every token-dependent extent at runtime.

    The phases then read T from ``x.shape[0]``; only compile-time choices
    such as the long-PA ``inline_mask`` epilogue keep the constructor rows.
    """

    def __init__(self, rows, batch, length, topk, norm_eps, softmax_scale, cube_cores=None, dynamic_rows=False):
        self.cube_cores = check_platform() if cube_cores is None else cube_cores
        self.dynamic_rows = bool(dynamic_rows)
        self.rows, self.batch, self.padded = (
            rows, batch, (length + SCORE_TILE_TOKENS - 1) // SCORE_TILE_TOKENS * SCORE_TILE_TOKENS,)
        front = FrontPhases(rows, norm_eps, softmax_scale, self.cube_cores)
        self.front = front
        self.query_core_count = front.query.core_count
        qt = get_query_tile_config(self.cube_cores)
        self.t_query = TailQueryPhase(rows, QUERY_DIM, Q_LORA_RANK, qt, self.cube_cores)
        self.f_quant, self.f_query, self.f_weight, self.f_norm = (front.quant, front.query, front.weight, front.norm,)
        self.t_candidates = CandidatePhase(rows, batch, length, self.cube_cores)
        self.t_score = TailScorePhase(rows, batch, length, self.cube_cores)
        self.t_topk = TailTopkPhase(rows, self.padded, topk, self.cube_cores)
        self.row_phases = (
            front,
            self.t_query,
            self.t_candidates,
            self.t_score,
            self.t_topk,
        )

    @cbd.jit
    def bind_rows(self, rows):
        """Bind every non-structural token extent from the runtime T."""
        self.rows = rows
        for phase in self.row_phases:
            phase.bind_rows(rows)

    @cbd.kernel
    def mega_reindex_kernel(self, f_x: cbd.Tensor, f_ww: cbd.Tensor, f_w: cbd.Tensor, f_xq: cbd.Tensor,
                            f_xs: cbd.Tensor, f_a: cbd.Tensor, f_sa: cbd.Tensor, f_b: cbd.Tensor, f_sb: cbd.Tensor,
                            f_qa: cbd.Tensor, f_bias: cbd.Tensor, f_g: cbd.Tensor, f_qr: cbd.Tensor, f_rq: cbd.Tensor,
                            f_rs: cbd.Tensor, f_weights: cbd.Tensor, t_q: cbd.Tensor, t_a: cbd.Tensor, t_b: cbd.Tensor,
                            t_sa: cbd.Tensor, t_sb: cbd.Tensor, t_bias: cbd.Tensor, t_freq: cbd.Tensor,
                            t_qs: cbd.Tensor, t_k: cbd.Tensor, t_ks: cbd.Tensor, t_w: cbd.Tensor, t_mask: cbd.Tensor,
                            t_visible: cbd.Tensor, t_score: cbd.Tensor, t_indices: cbd.Tensor, t_q_address, t_k_address,
                            t_candidates: cbd.Tensor, t_counts: cbd.Tensor, t_cuq: cbd.Tensor, t_cuk: cbd.Tensor,
                            t_usedq: cbd.Tensor, t_usedk: cbd.Tensor):
        if self.dynamic_rows:
            self.bind_rows(f_x.shape[0])
        self.f_quant.phase(f_x, f_ww, f_w, f_xq, f_xs)
        cbd.global_sync_all()
        cbd.onchip_rewind()
        if cbd.get_block_idx() < self.query_core_count:
            self.f_query.phase(f_qa, f_a, f_b, f_sa, f_sb, f_bias)
        else:
            self.f_weight.phase(f_x, f_ww, f_w, f_xq, f_xs)
        # Independent Vector work overlaps front Cube projections.
        # All lanes join the following barrier before workspace reuse.
        self.t_candidates.phase(t_candidates, t_counts, t_cuq, t_cuk, t_usedq, t_usedk, t_mask, t_visible)
        cbd.global_sync_all()
        cbd.onchip_rewind()
        self.f_norm.phase(f_qa.view((self.rows * Q_LORA_RANK,)), f_g, f_qr, f_rq, f_rs, f_w, f_weights)
        cbd.global_sync_all()
        cbd.onchip_rewind()
        self.t_query.phase(t_q, t_a, t_b, t_sa, t_sb, t_bias, t_freq, t_qs)
        cbd.global_sync_all()
        cbd.onchip_rewind()
        self.t_score.phase(t_q_address,
                           t_qs.view((self.rows * NUM_HEADS, HEAD_SCALE_GROUPS // MX_SCALE_PAIR, MX_SCALE_PAIR)),
                           t_k_address, t_ks.view((self.batch * self.t_score.length, 2, 2)), t_w, t_mask, t_visible,
                           t_score)
        cbd.global_sync_all()
        cbd.onchip_rewind()
        self.t_topk.phase(t_score.view((self.rows * self.padded,)), t_indices)

    @cbd.host
    def run(self, f_x, f_ww, f_w, f_xq, f_xs, f_a, f_sa, f_b, f_sb, f_qa, f_bias, f_g, f_qr, f_rq, f_rs, f_weights, t_q,
            t_a, t_b, t_sa, t_sb, t_bias, t_freq, t_qs, t_k, t_ks, t_w, t_mask, t_visible, t_score, t_indices,
            t_q_address, t_k_address, t_candidates, t_counts, t_cuq, t_cuk, t_usedq, t_usedk):
        self.mega_reindex_kernel[self.cube_cores](f_x, f_ww, f_w, f_xq, f_xs, f_a, f_sa, f_b, f_sb, f_qa, f_bias, f_g,
                                 f_qr, f_rq, f_rs, f_weights, t_q, t_a, t_b, t_sa, t_sb, t_bias, t_freq, t_qs, t_k,
                                 t_ks, t_w, t_mask, t_visible, t_score, t_indices, t_q_address, t_k_address,
                                 t_candidates, t_counts, t_cuq, t_cuk, t_usedq, t_usedk)


class MegaReindexPA(MegaReindex):
    def __init__(self, rows, batch, length, topk, norm_eps, softmax_scale, page_size, cube_cores=None, pages=None,
                 dynamic_rows=False):
        super().__init__(rows, batch, length, topk, norm_eps, softmax_scale, cube_cores, dynamic_rows)
        self.long_pa = pages is not None and pages * page_size > MAX_KV_LENGTH
        if self.long_pa:
            self.pa_read = LongPaReadPhase(rows, batch, page_size, pages, self.cube_cores)
            self.t_score = TailScorePhase(rows, rows, length, self.cube_cores, compact=True)
            self.t_topk = TailTopkPhase(rows, self.padded, topk, self.cube_cores, remap=True)
        else:
            self.pa_read = PaReadPhase(batch, length, page_size, self.cube_cores)
        self.row_phases = (
            (self.front, self.t_query, self.t_candidates)
            + ((self.pa_read,) if self.long_pa else ())
            + (self.t_score, self.t_topk)
        )

    @cbd.kernel
    def mega_reindex_kernel(self, f_x: cbd.Tensor, f_ww: cbd.Tensor, f_w: cbd.Tensor, f_xq: cbd.Tensor,
                            f_xs: cbd.Tensor, f_a: cbd.Tensor, f_sa: cbd.Tensor, f_b: cbd.Tensor, f_sb: cbd.Tensor,
                            f_qa: cbd.Tensor, f_bias: cbd.Tensor, f_g: cbd.Tensor, f_qr: cbd.Tensor, f_rq: cbd.Tensor,
                            f_rs: cbd.Tensor, f_weights: cbd.Tensor, t_q: cbd.Tensor, t_a: cbd.Tensor, t_b: cbd.Tensor,
                            t_sa: cbd.Tensor, t_sb: cbd.Tensor, t_bias: cbd.Tensor, t_freq: cbd.Tensor,
                            t_qs: cbd.Tensor, t_k: cbd.Tensor, t_ks: cbd.Tensor, t_w: cbd.Tensor, t_mask: cbd.Tensor,
                            t_visible: cbd.Tensor, t_score: cbd.Tensor, t_indices: cbd.Tensor, t_q_address, t_k_address,
                            t_candidates: cbd.Tensor, t_counts: cbd.Tensor, t_cuq: cbd.Tensor, t_cuk: cbd.Tensor,
                            t_usedq: cbd.Tensor, t_usedk: cbd.Tensor, pa_k: cbd.Tensor, pa_table: cbd.Tensor,
                            pa_map: cbd.Tensor):
        if self.dynamic_rows:
            self.bind_rows(f_x.shape[0])
        self.f_quant.phase(f_x, f_ww, f_w, f_xq, f_xs)
        cbd.global_sync_all()
        cbd.onchip_rewind()
        if cbd.get_block_idx() < self.query_core_count:
            self.f_query.phase(f_qa, f_a, f_b, f_sa, f_sb, f_bias)
        else:
            self.f_weight.phase(f_x, f_ww, f_w, f_xq, f_xs)
        # Independent Vector work overlaps front Cube projections.
        # All lanes join the following barrier before workspace reuse.
        if cbd.const_expr(self.long_pa):
            self.pa_read.phase(t_candidates, t_counts, t_cuq, t_usedq, t_usedk, pa_k, pa_table, t_k, t_ks, t_mask,
                               t_visible, pa_map, t_score)
        if cbd.const_expr(not self.long_pa):
            self.t_candidates.phase(t_candidates, t_counts, t_cuq, t_cuk, t_usedq, t_usedk, t_mask, t_visible)
            self.pa_read.phase(pa_k, pa_table, t_usedk, t_k, t_ks)
        cbd.global_sync_all()
        cbd.onchip_rewind()
        self.f_norm.phase(f_qa.view((self.rows * Q_LORA_RANK,)), f_g, f_qr, f_rq, f_rs, f_w, f_weights)
        cbd.global_sync_all()
        cbd.onchip_rewind()
        if cbd.const_expr(self.long_pa):
            self.pa_read.gather(pa_k, pa_table, t_k, t_ks, t_mask, pa_map, t_counts, 0, 64)
        self.t_query.phase(t_q, t_a, t_b, t_sa, t_sb, t_bias, t_freq, t_qs)
        cbd.global_sync_all()
        cbd.onchip_rewind()
        self.t_score.phase(t_q_address,
                           t_qs.view((self.rows * NUM_HEADS, HEAD_SCALE_GROUPS // MX_SCALE_PAIR, MX_SCALE_PAIR)),
                           t_k_address, t_ks.view((self.t_score.batch * self.t_score.length, 2, 2)), t_w, t_mask,
                           t_visible, t_score, t_counts, pa_map)
        cbd.global_sync_all()
        cbd.onchip_rewind()
        self.t_topk.phase(t_score.view((self.rows * self.padded,)), t_indices, pa_map, t_counts)

    @cbd.host
    def run(self, f_x, f_ww, f_w, f_xq, f_xs, f_a, f_sa, f_b, f_sb, f_qa, f_bias, f_g, f_qr, f_rq, f_rs, f_weights, t_q,
            t_a, t_b, t_sa, t_sb, t_bias, t_freq, t_qs, t_k, t_ks, t_w, t_mask, t_visible, t_score, t_indices,
            t_q_address, t_k_address, t_candidates, t_counts, t_cuq, t_cuk, t_usedq, t_usedk, pa_k, pa_table, pa_map):
        self.mega_reindex_kernel[self.cube_cores](f_x, f_ww, f_w, f_xq, f_xs, f_a, f_sa, f_b, f_sb, f_qa, f_bias, f_g,
                                 f_qr, f_rq, f_rs, f_weights, t_q, t_a, t_b, t_sa, t_sb, t_bias, t_freq, t_qs, t_k,
                                 t_ks, t_w, t_mask, t_visible, t_score, t_indices, t_q_address, t_k_address,
                                 t_candidates, t_counts, t_cuq, t_cuk, t_usedq, t_usedk, pa_k, pa_table, pa_map)


def prepare_front(x, wqa, descale_wqa, ww, norm_weight, *, softmax_scale=1 / 64, norm_eps=1e-20, workspace=None):
    """Validate front tensors and return (kernel_arguments, workspace).

    x[T,5120] and norm_weight[1280] are BF16. WQA[5120,1280] is FP8
    E4M3 or its byte view in FRACTAL_NZ [5120,1280]; descale_wqa[80,1280,2]
    is ND paired E8M0 bytes, ordered by K-group, output channel, scale pair.
    ww[32,5120] is unscaled BF16 FRACTAL_NZ. weights are
    BF16((FP32(x) @ FP32(ww).T) * softmax_scale).
    No CPU/numeric fallback. attn_norm is outside this operator.
    """
    if x.ndim != 2 or x.shape[0] < 1:
        raise ValueError("x must be [T,5120], T>0")
    t, dev = x.shape[0], x.device
    check(x, "x", (t, HIDDEN_SIZE), torch.bfloat16, dev)
    check(wqa, "wqa", (HIDDEN_SIZE, Q_LORA_RANK), (torch.uint8, torch.int8, torch.float8_e4m3fn), dev)
    check_nz(wqa, "wqa")
    check(descale_wqa, "descale_wqa", (INPUT_SCALE_PAIRS, Q_LORA_RANK, 2), SCALE_DTYPES, dev)
    check(ww, "ww", (NUM_HEADS, HIDDEN_SIZE), torch.bfloat16, dev)
    check_nz(ww, "ww")
    check(norm_weight, "norm_weight", (Q_LORA_RANK,), torch.bfloat16, dev)
    if not math.isfinite(norm_eps) or norm_eps <= 0:
        raise ValueError("norm_eps must be finite and positive")
    if not math.isfinite(softmax_scale):
        raise ValueError("softmax_scale must be finite")
    ws = workspace if workspace is not None else FrontWorkspace(t, dev)
    if ws.rows != t or ws.device != dev:
        raise ValueError("workspace T/device mismatch")
    args = (x, ww, ws.w_raw, ws.xq.flatten(), ws.xs.flatten(), ws.xq.view(torch.int8), ws.xs.view(SCALE_DTYPE),
            wqa.view(torch.int8), descale_wqa.view(SCALE_DTYPE), ws.qa, ws.bias, norm_weight, ws.qr.flatten(),
            ws.rq.flatten(), ws.rs.flatten(), ws.w,)
    return args, ws


def prepare_tail(qr, descale_qr, wqb, descale_wqb, weights, rope, key, descale_key, candidate_block_indices,
                 candidate_block_length, *, cu_seqlens_q, cu_seqlens_k=None, seqused_q, seqused_k,
                 candidate_block_size=8, mask_mode=3, cmp_ratio=1, topk=512, workspace=None):
    """Validate tail tensors and return (kernel_arguments, workspace).

    T=qr.shape[0], B=seqused_q.numel(), kv_s=key.shape[0]//B, S=T//B.
    key[B*kv_s,1,64] is repository-native packed MXFP4 E2M1 storage;
    descale_key[B*kv_s,1,2,2] is its E8M0 scale (four groups per D=128).
    wqb[4096,1280] is preprocessed FRACTAL_NZ; descale_wqb[4096,20,2]
    remains ND E8M0 bytes, with scale groups along K=1280.
    rope[T,32,2] holds (cos,sin) for adjacent-pair RoPE on the last 64 dims.
    Candidates[T,1,2048] contain unique batch-local eight-token block IDs
    in each row's valid prefix. Counts[T,1] specify the prefix length.
    Equal-capacity Q/K batches only: cu_q[b]=b*S, cu_k[b]=b*kv_s.
    seqused_q/k may shorten each batch. Only mask_mode=3, cmp_ratio=1.
    Valid indices are ascending, ties prefer lower positions; missing slots
    and inactive queries return -1. No external dense mask or metadata.
    """
    if (candidate_block_size, mask_mode, cmp_ratio) != (CANDIDATE_BLOCK_SIZE, 3, 1):
        raise ValueError("supported: candidate_block_size=8, mask_mode=3, cmp_ratio=1")
    if qr.ndim != 2 or key.ndim != 3 or seqused_q.ndim != 1:
        raise ValueError("qr [T,1280], key [B*kv_s,1,64], seqused_q [B] required")
    t, b = qr.shape[0], seqused_q.numel()
    if b < 1 or key.shape[0] % b:
        raise ValueError("key.shape[0] must equal B*kv_s")
    length = key.shape[0] // b
    if b < 1 or t < 1 or t % b or (t // b) % 2:
        raise ValueError("T must be B*S with positive even S for the paired-token score template")
    if (not isinstance(topk, int) or topk < TOPK_ALIGNMENT or topk % TOPK_ALIGNMENT
        or not topk <= length <= MAX_KV_LENGTH):
        raise ValueError("require 64-aligned topk, 64<=topk<=kv_s<=16384")
    dev = qr.device
    fp8 = (torch.uint8, torch.int8, torch.float8_e4m3fn)
    for x, name, shape, dtype in (
        (qr, "qr", (t, Q_LORA_RANK), fp8), (descale_qr, "descale_qr", (t, QUERY_SCALE_PAIRS, 2), SCALE_DTYPES),
        (wqb, "wqb", (QUERY_DIM, Q_LORA_RANK), fp8),
        (descale_wqb, "descale_wqb", (QUERY_DIM, QUERY_SCALE_PAIRS, 2), SCALE_DTYPES),
        (weights, "weights", (t, NUM_HEADS), torch.bfloat16), (rope, "rope", (t, HEAD_DIM // 4, 2), torch.float32),
        (key, "key", (b * length, 1, PACKED_HEAD_DIM), torch.uint8),
        (descale_key, "descale_key", (b * length, 1, 2, 2), SCALE_DTYPES),
        (candidate_block_indices, "candidate_block_indices", (t, 1, CANDIDATE_CAPACITY), torch.int32),
        (candidate_block_length, "candidate_block_length", (t, 1), torch.int32),
        (cu_seqlens_q, "cu_seqlens_q", (b + 1,), torch.int32), (cu_seqlens_k, "cu_seqlens_k", (b + 1,), torch.int32),
        (seqused_q, "seqused_q", (b,), torch.int32), (seqused_k, "seqused_k", (b,), torch.int32),):
        check(x, name, shape, dtype, dev)
    ws = workspace if workspace is not None else MegaReindexTailWorkspace(t, length, dev, topk=topk)
    check_nz(wqb, "wqb")
    storage_length = getattr(ws, "storage_kv_s", ws.kv_s)
    if (ws.rows, storage_length, ws.topk, ws.device) != (t, length, topk, dev):
        raise ValueError("workspace T/storage_kv_s/topk/device mismatch: "
                         f"got {(ws.rows, storage_length, ws.topk, ws.device)}, " f"expected {(t, length, topk, dev)}")
    padded = (length + SCORE_TILE_TOKENS - 1) // SCORE_TILE_TOKENS * SCORE_TILE_TOKENS
    if ws.padded != padded:
        raise ValueError("workspace padded capacity mismatch; recreate the workspace")
    check(ws.score, "workspace.score", (t, padded), torch.bfloat16, dev)
    check(ws.indices, "workspace.indices", (t, topk), torch.int32, dev)
    if not hasattr(ws, "block_mask"):
        ws.block_mask = torch.empty((t, ws.padded // CANDIDATE_BLOCK_SIZE), dtype=torch.uint8, device=dev)
    check(ws.block_mask, "workspace.block_mask", (t, ws.padded // CANDIDATE_BLOCK_SIZE), torch.uint8, dev)
    args = (ws.q.view(t, NUM_HEADS * PACKED_HEAD_DIM), qr.view(torch.int8), wqb.view(torch.int8),
            descale_qr.view(SCALE_DTYPE), descale_wqb.view(SCALE_DTYPE), ws.bias, rope.flatten(),
            ws.q_scale.view(t, NUM_HEADS * HEAD_SCALE_GROUPS), key, descale_key.view(SCALE_DTYPE), weights,
            ws.block_mask, ws.visible_lengths, ws.score, ws.indices.flatten(), ws.q.data_ptr(), key.data_ptr(),
            candidate_block_indices, candidate_block_length, cu_seqlens_q, cu_seqlens_k, seqused_q, seqused_k,)
    return args, ws


def prepare_pa(x, key, scale, table, usedq, usedk, cuk, ws, topk):
    if key is None or key.ndim != 3 or key.shape[2] != PA_RECORD_BYTES or key.shape[0] < 1:
        raise ValueError("PA k must be UINT8 [P,page_size/8,544]")
    if scale is not None:
        raise ValueError("PA embeds scale in k; descale_k/descale_key must be None")
    page_size = key.shape[1] * CANDIDATE_BLOCK_SIZE
    if page_size < PA_PAGE_ALIGNMENT or page_size > MAX_PA_PAGE_SIZE or page_size % PA_PAGE_ALIGNMENT:
        raise ValueError("PA page_size must be a multiple of 16 in [16,1024]")
    if usedq.ndim != 1 or usedq.numel() < 1:
        raise ValueError("seqused_q must be [B], B>0")
    batch = usedq.numel()
    if table is None or table.ndim != 2 or table.shape[0] != batch or table.shape[1] < 1:
        raise ValueError("PA requires block_table INT32 [B,max_pages]")
    check(table, "block_table", tuple(table.shape), torch.int32, x.device)
    check(usedk, "seqused_k", (batch,), torch.int32, x.device)
    if key.dtype != torch.uint8 or key.device != x.device:
        raise ValueError("PA k must be UINT8 on the same NPU")
    if key.stride(2) != 1 or key.stride(1) != PA_RECORD_BYTES or key.stride(0) < key.shape[1] * PA_RECORD_BYTES:
        raise ValueError("PA k inner axes must be contiguous; pages cannot overlap")
    logical_capacity = table.shape[1] * page_size
    long_pa = logical_capacity > MAX_KV_LENGTH
    if long_pa and key.stride(0) % 8:
        raise ValueError("long PA requires an 8-byte-aligned physical page stride")
    if logical_capacity > 1_048_704:
        raise ValueError("long PA capacity exceeds the prototype limit")
    length = min(logical_capacity, MAX_KV_LENGTH)
    if (not isinstance(topk, int) or topk < TOPK_ALIGNMENT or topk % TOPK_ALIGNMENT
        or not topk <= length <= MAX_KV_LENGTH):
        raise ValueError("require 64-aligned topk, 64<=topk<=PA capacity<=16384")
    if cuk is not None:
        raise ValueError("PA does not accept cu_seqlens_k; use seqused_k")
    ws = ws if ws is not None else MegaReindexTailWorkspace(x.shape[0], length, x.device, topk=topk)
    if (ws.rows, ws.topk, ws.device) != (x.shape[0], topk, x.device) or ws.kv_s not in (length, logical_capacity):
        raise ValueError("PA workspace T/capacity/topk/device mismatch: "
                         f"got {(ws.rows, ws.kv_s, ws.topk, ws.device)}, "
                         f"expected T={x.shape[0]}, kv_s={length} or {logical_capacity}, "
                         f"topk={topk}, device={x.device}")
    if getattr(ws, "storage_kv_s", ws.kv_s) != length:
        raise ValueError("PA workspace storage capacity mismatch; recreate the workspace")
    backing_batch = x.shape[0] if long_pa else batch
    sig = (batch, length, long_pa)
    if getattr(ws, "_pa_signature", None) != sig:
        ws.pa_key = torch.empty((backing_batch * length, 1, PACKED_HEAD_DIM), dtype=torch.uint8, device=x.device)
        ws.pa_scale = torch.empty((backing_batch * length, 1, 2, 2), dtype=torch.uint8, device=x.device)
        ws.pa_cuk = torch.arange(batch + 1, dtype=torch.int32, device=x.device) * length
        ws.pa_map = (torch.empty((x.shape[0], CANDIDATE_CAPACITY + 1), dtype=torch.int32, device=x.device) if long_pa
                     else ws.visible_lengths)
        ws._pa_signature = sig
    return (ws.pa_key[: batch * length], ws.pa_scale[: batch * length], ws.pa_cuk, ws, (key, table, ws.pa_map),
            page_size,)


@functools.lru_cache(maxsize=32)
def compile_mega_reindex(
    rows,
    batch,
    length,
    topk,
    norm_eps,
    softmax_scale,
    device,
    specs,
    page_size,
    cube_cores,
):
    # A Dim in the contract marks a dynamic launcher: every token count of
    # the bucket shares it and the kernel binds T at runtime.
    dynamic = any(
        isinstance(size, cbd.Dim)
        for spec in specs
        if spec[0] == "tensor"
        for size in spec[1]
    )
    op = (
        MegaReindexPA(
            rows,
            batch,
            length,
            topk,
            norm_eps,
            softmax_scale,
            page_size,
            cube_cores,
            specs[-2][1][1],
            dynamic,
        )
        if page_size
        else MegaReindex(
            rows,
            batch,
            length,
            topk,
            norm_eps,
            softmax_scale,
            cube_cores,
            dynamic,
        )
    )

    def spec(i, s):
        if s[0] == "int64":
            return cbd.dtypes.int64
        _, shape, dtype, stride = s
        if i in (1, 7, 18):
            return cbd.TensorSpec(shape, DTYPES[dtype], storage_format="nz")
        return cbd.TensorSpec(shape, DTYPES[dtype], stride=stride)

    with torch.npu.device(device):
        return cbd.compile(op.run, *(spec(i, s) for i, s in enumerate(specs)))


def prepare_mega_reindex(x, wqa, descale_wqa, ww, norm_weight, wqb, descale_wqb, rope, key=None, descale_key=None, *,
                         front_workspace=None, tail_workspace=None, norm_eps=1e-20, softmax_scale=1 / 64, topk=512,
                         candidate_block_indices, candidate_block_length, cu_seqlens_q, cu_seqlens_k=None, seqused_q,
                         seqused_k, candidate_block_size=8, mask_mode=3, cmp_ratio=1, layout_k="TND", block_table=None,
                         k=None, descale_k=None, dynamic_shapes=True):
    """Validate inputs and return (program, args, front_workspace, tail_workspace).

    ``dynamic_shapes`` compiles one launcher per token schedule bucket whose
    token-indexed extents are ``cbd.Dim``; ``False`` compiles one per T.
    """
    if k is not None:
        if key is not None:
            raise ValueError("provide only one of key and k")
        key = k
    if descale_k is not None:
        if descale_key is not None:
            raise ValueError("provide only one of descale_key and descale_k")
        descale_key = descale_k
    pa_args = ()
    page_size = 0
    if layout_k == "PA_BBND":
        key, descale_key, cu_seqlens_k, tail_workspace, pa_args, page_size = prepare_pa(
            x, key, descale_key, block_table, seqused_q, seqused_k, cu_seqlens_k, tail_workspace, topk)
    elif layout_k == "TND":
        if block_table is not None:
            raise ValueError("TND does not accept block_table")
        if key is None or descale_key is None or cu_seqlens_k is None:
            raise ValueError("TND requires key, descale_key and cu_seqlens_k")
        if descale_key.dtype == getattr(torch, "float8_e8m0fnu", None):
            descale_key = descale_key.view(torch.uint8)
    else:
        raise ValueError("layout_k must be TND or PA_BBND")
    fa, fw = prepare_front(x, wqa, descale_wqa, ww, norm_weight, workspace=front_workspace, norm_eps=norm_eps,
                           softmax_scale=softmax_scale)
    ta, tw = prepare_tail(fw.rq, fw.rs, wqb, descale_wqb, fw.w, rope, key, descale_key, candidate_block_indices,
                          candidate_block_length, cu_seqlens_q=cu_seqlens_q, cu_seqlens_k=cu_seqlens_k,
                          seqused_q=seqused_q, seqused_k=seqused_k, candidate_block_size=candidate_block_size,
                          mask_mode=mask_mode, cmp_ratio=cmp_ratio, workspace=tail_workspace, topk=topk)
    if page_size and block_table.shape[1] * page_size > MAX_KV_LENGTH:
        ta = ta[:8] + (tw.pa_key, tw.pa_scale.view(SCALE_DTYPE)) + ta[10:]
    args = fa + ta + pa_args
    batch = seqused_q.numel()
    rows, length = x.shape[0], key.shape[0] // batch
    long_pa = bool(page_size and block_table.shape[1] * page_size > MAX_KV_LENGTH)
    # Resource limits are dynamic and must not be hidden by the compile cache.
    with torch.npu.device(x.device):
        cube_cores = check_platform()
        compile_rows, specs = rows, signature(args)
        if dynamic_shapes:
            # Every token count of one schedule bucket shares a launcher.
            _, low, high = rows_bucket(rows, batch, long_pa)
            compile_rows = low
            specs = dynamic_signature(
                args,
                rows,
                batch,
                length,
                topk,
                page_size,
                long_pa,
                low,
                high,
            )
        compiler = functools.partial(
            compile_mega_reindex,
            compile_rows,
            batch,
            length,
            topk,
            norm_eps,
            softmax_scale,
            x.device.index,
            specs,
            page_size,
        )
        program = compiler(cube_cores)
    return ResourceCheckedProgram(program, x.device, cube_cores, compiler), args, fw, tw


def mega_reindex(x, wqa, descale_wqa, ww, norm_weight, wqb, descale_wqb, rope, key=None, descale_key=None, *,
                 front_workspace=None, tail_workspace=None, norm_eps=1e-20, softmax_scale=1 / 64, topk=512,
                 candidate_block_indices, candidate_block_length, cu_seqlens_q, cu_seqlens_k=None, seqused_q,
                 seqused_k, candidate_block_size=8, mask_mode=3, cmp_ratio=1, layout_k="TND", block_table=None, k=None,
                 descale_k=None, dynamic_shapes=True):
    """Run L24/L28/L32/L36 candidate-consumer stages in one NPU kernel.

    Returns INT32 indices[T, topk]. Reuse both workspaces on one stream; the
    returned buffer is overwritten by the next invocation with that workspace.
    Exclude first compilation and workspace allocation from performance timing.
    T is a dynamic dimension: token counts that share one schedule bucket
    reuse the compiled launcher, so a new T does not compile again.
    """
    program, args, fw, tw = prepare_mega_reindex(x, wqa, descale_wqa, ww, norm_weight, wqb, descale_wqb, rope, key,
                                                 descale_key, front_workspace=front_workspace,
                                                 tail_workspace=tail_workspace, norm_eps=norm_eps,
                                                 softmax_scale=softmax_scale, topk=topk,
                                                 candidate_block_indices=candidate_block_indices,
                                                 candidate_block_length=candidate_block_length,
                                                 cu_seqlens_q=cu_seqlens_q, cu_seqlens_k=cu_seqlens_k,
                                                 seqused_q=seqused_q, seqused_k=seqused_k,
                                                 candidate_block_size=candidate_block_size, mask_mode=mask_mode,
                                                 cmp_ratio=cmp_ratio, layout_k=layout_k, block_table=block_table, k=k,
                                                 descale_k=descale_k, dynamic_shapes=dynamic_shapes)
    program(*args)
    return tw.indices


def _native_signature(rows, batch, length, topk, page_size=0, long_pa=False):
    """Describe the prepare_front/prepare_tail ABI without allocating tensors.

    ``rows`` is T or one ``cb.Dim`` standing for every token count of a
    schedule bucket. ``long_pa`` selects the per-row K/scale backing and the
    candidate mapping of the long-PA read.
    """
    bf16, f32 = torch.bfloat16, torch.float32
    u8, i8, i32, scale = torch.uint8, torch.int8, torch.int32, SCALE_DTYPE
    padded = (length + SCORE_TILE_TOKENS - 1) // SCORE_TILE_TOKENS * SCORE_TILE_TOKENS
    # Long PA gathers candidate blocks into per-query backing storage.
    backing = rows if long_pa else batch
    fields = [((rows, HIDDEN_SIZE), bf16), ((NUM_HEADS, HIDDEN_SIZE), bf16), ((rows, NUM_HEADS), f32),
              ((rows * HIDDEN_SIZE,), u8), ((rows * INPUT_SCALE_PAIRS * 2,), u8), ((rows, HIDDEN_SIZE), i8),
              ((rows, INPUT_SCALE_PAIRS, 2), scale), ((HIDDEN_SIZE, Q_LORA_RANK), i8),
              ((INPUT_SCALE_PAIRS, Q_LORA_RANK, 2), scale), ((rows, Q_LORA_RANK), bf16), ((0,), f32),
              ((Q_LORA_RANK,), bf16), ((rows * Q_LORA_RANK,), bf16), ((rows * Q_LORA_RANK,), u8),
              ((rows * QUERY_SCALE_PAIRS * 2,), u8), ((rows, NUM_HEADS), bf16),
              ((rows, NUM_HEADS * PACKED_HEAD_DIM), u8), ((rows, Q_LORA_RANK), i8), ((QUERY_DIM, Q_LORA_RANK), i8),
              ((rows, QUERY_SCALE_PAIRS, 2), scale), ((QUERY_DIM, QUERY_SCALE_PAIRS, 2), scale), ((0,), f32),
              ((rows * HEAD_DIM // 2,), f32), ((rows, NUM_HEADS * HEAD_SCALE_GROUPS), u8),
              ((backing * length, 1, PACKED_HEAD_DIM), u8), ((backing * length, 1, 2, 2), scale),
              ((rows, NUM_HEADS), bf16), ((rows, padded // CANDIDATE_BLOCK_SIZE), u8), ((rows,), i32),
              ((rows, padded), bf16), ((rows * topk,), i32), None, None, ((rows, 1, CANDIDATE_CAPACITY), i32),
              ((rows, 1), i32), ((batch + 1,), i32), ((batch + 1,), i32), ((batch,), i32), ((batch,), i32)]
    if page_size:
        # Long PA passes its candidate mapping as pa_map; short PA reuses
        # visible_lengths.
        pa_map = (rows, CANDIDATE_CAPACITY + 1) if long_pa else (rows,)
        fields.extend(
            [
                ((batch * length // page_size, page_size // 8, PA_RECORD_BYTES), u8),
                ((batch, length // page_size), i32),
                (pa_map, i32),
            ]
        )
    result = []
    for field in fields:
        if field is None:
            result.append(("int64",))
            continue
        shape, dtype = field
        stride, step = [], 1
        for size in reversed(shape[1:]):
            stride.append(step)
            step *= size
        stride.append(step)
        result.append(("tensor", shape, dtype, tuple(reversed(stride))))
    return tuple(result)


def rows_schedule(rows, long_pa):
    """Compile-time choices that depend on the token count.

    Long PA keeps its validated inline-mask score epilogue for T=6 only;
    every other extent is bound at runtime.
    """
    return (bool(long_pa and rows == 6),)


def rows_buckets(batch, long_pa, scan=128):
    """Return ``(signature, low, high)`` for every T=B*S with even S.

    Token counts with one signature share a launcher. ``high`` is ``None``
    for the open-ended last bucket, whose schedule is constant from ``scan``
    onward. Long PA is the only split, so the bound always exceeds it.
    """
    step = 2 * batch
    buckets = []
    for rows in range(step, max(scan, 6 + 2 * step) + 1, step):
        signature = rows_schedule(rows, long_pa)
        if buckets and buckets[-1][0] == signature:
            buckets[-1][2] = rows
        else:
            buckets.append([signature, rows, rows])
    buckets[-1][2] = None
    return tuple((signature, low, high) for signature, low, high in buckets)


def rows_bucket(rows, batch, long_pa):
    """Return the bucket of ``rows``; T must be B*S with a positive even S."""
    step = 2 * batch
    if rows < step or rows % step:
        raise ValueError("T must be B*S with a positive even S")
    for bucket in rows_buckets(batch, long_pa):
        _, low, high = bucket
        if low <= rows and (high is None or rows <= high):
            return bucket
    raise ValueError("T must be B*S with a positive even S")


def bucket_signature(batch, length, topk, page_size, long_pa, low, high):
    """Tensor-free launcher contract of one token bucket."""
    return _native_signature(
        cbd.Dim("T", min=low, max=high, multiple_of=2 * batch),
        batch,
        length,
        topk,
        page_size,
        long_pa,
    )


def dynamic_signature(args, rows, batch, length, topk, page_size, long_pa, low, high):
    """Launcher contract of one token bucket for validated arguments.

    An argument whose runtime ABI equals the tensor-free model takes the
    model's ``Dim`` extent. Anything else, such as a padded page stride,
    stays concrete so the compile cache keeps distinguishing it.
    """
    model = bucket_signature(batch, length, topk, page_size, long_pa, low, high)
    static = _native_signature(rows, batch, length, topk, page_size, long_pa)
    return tuple(m if a == s else a for a, s, m in zip(signature(args), static, model))


@cbd.aot.export("mega_reindex")
def export_mega_reindex():
    """Publish TND and PA128 profiles with a dynamic T using the runtime factory.

    Every profile is a static geometry; all even S of one geometry share the
    published schedule buckets, so ``seq_len`` is validated but selects no
    specialization. CANNBOTDSL_DS41_PROFILES may override the defaults with a
    mega_reindex list. Publication creates TensorSpecs only; it never
    allocates or launches tensors.
    """
    import json
    import os

    device = 0
    defaults = dict(
        batch=1, seq_len=8, length=8192, topk=512, norm_eps=1e-20, softmax_scale=1 / 64, page_size=0, cube_cores=32)
    profiles = [dict(page_size=page) for page in (0, 128)]
    path = os.environ.get("CANNBOTDSL_DS41_PROFILES")
    if path:
        with open(path, encoding="utf-8") as stream:
            profiles = json.load(stream).get("mega_reindex", profiles)
    compile_mega_reindex.cache_clear()
    try:
        published = set()
        for profile in profiles:
            unknown = set(profile) - set(defaults)
            if unknown:
                raise ValueError(f"Unknown mega_reindex profile fields: {sorted(unknown)}")
            config = dict(defaults, **profile)
            batch, seq, length, topk, page, cores = (
                config[name]
                for name in ("batch", "seq_len", "length", "topk", "page_size", "cube_cores")
            )
            if (any(type(v) is not int for v in (batch, seq, length, topk, page, cores)) or batch < 1 or seq < 2
                or seq % 2 or cores < 2 or topk < TOPK_ALIGNMENT or topk % TOPK_ALIGNMENT
                or not topk <= length <= MAX_KV_LENGTH or (page and (page < PA_PAGE_ALIGNMENT or page > MAX_PA_PAGE_SIZE
                or page % PA_PAGE_ALIGNMENT or length % page)) or not math.isfinite(config["norm_eps"])
                or config["norm_eps"] <= 0 or not math.isfinite(config["softmax_scale"])):
                raise ValueError(f"Invalid mega_reindex export profile: {config}")
            geometry = (
                batch,
                length,
                topk,
                page,
                cores,
                config["norm_eps"],
                config["softmax_scale"],
            )
            if geometry in published:
                continue
            published.add(geometry)
            # Native capacities never reach the long-PA split.
            for _, low, high in rows_buckets(batch, False):
                specs = bucket_signature(batch, length, topk, page, False, low, high)
                program = compile_mega_reindex(
                    low,
                    batch,
                    length,
                    topk,
                    config["norm_eps"],
                    config["softmax_scale"],
                    device,
                    specs,
                    page,
                    cores,
                )
                program.close()
                compile_mega_reindex.cache_clear()
    finally:
        compile_mega_reindex.cache_clear()
