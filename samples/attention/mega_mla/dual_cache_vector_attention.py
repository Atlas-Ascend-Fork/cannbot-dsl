# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


# fmt: off

"""BF16 vector attention over window and compressed paged caches.

Two-pass tiling like `fused_attention_core.py`: K/V gathered per tile (BN=64)
while full-length score[K]/p[K] stay small.  Token ``l`` is in the window when
``l < win_len`` (= win_pages*page_size), else it indexes the compressed cache at
``l - win_len``.

Baked-in lessons:
  * invalid K/V rows are zeroed from a **GM zero tensor** via ``mem_copy``
    (bf16 vstore zeroing is unreliable);
  * ``-1`` lanes keep ``score = -inf`` (score is only written for valid keys);
  * the bf16 output uses ``vstore_pack(B32_TO_B16)``.
"""

from __future__ import annotations

import cannbotdsl as cbd
import cannbotdsl.reg as reg


NEG_INF = -1.7e38
VECTOR_CHUNK_ELEMENTS = 64  # Logical feature elements processed per SIMD chunk.


class DualCacheVectorAttentionKernel:
    def __init__(self, m: int, d: int, k: int, page_size: int, win_pages: int, cmp_pages: int, bn: int = 64):
        if d % VECTOR_CHUNK_ELEMENTS or k % bn:
            raise ValueError("D a multiple of 64 and K a multiple of BN")
        self.m, self.d, self.k, self.page_size = m, d, k, page_size
        self.win_pages, self.cmp_pages = win_pages, cmp_pages
        self.win_len = win_pages * page_size
        self.bn = bn
        self.dc = d // VECTOR_CHUNK_ELEMENTS
        self.ntile = k // bn
        self.n_chunk = k // VECTOR_CHUNK_ELEMENTS

    @cbd.jit
    def _zero_bf16_kv_rows(self, buf, rows, zero_gm):
        for j in range(rows):
            cbd.mem_copy(cbd.tile_slice(buf, (1, self.d), (j, 0)), zero_gm)

    @cbd.jit
    def _initialize_masked_scores(self, score_ub):
        with cbd.vf(mode="simd"):
            full = reg.full_mask()
            for c in range(self.n_chunk):
                reg.vstore(score_ub, c * VECTOR_CHUNK_ELEMENTS, reg.vdups(NEG_INF, cbd.dtypes.float32, mask=full), full)
            reg.vmem_bar("vst_vld")

    @cbd.jit
    def _upcast_query(self, qb_ub, q_ub):
        with cbd.vf(mode="simd"):
            full = reg.full_mask()
            for c in range(self.dc):
                reg.vstore(q_ub, c * VECTOR_CHUNK_ELEMENTS, reg.vcast(
                           reg.vload_unpack(qb_ub, c * VECTOR_CHUNK_ELEMENTS, unpack_mode=reg.UnpackMode.B16_TO_B32),
                           cbd.dtypes.float32, mask=full), full)
            reg.vmem_bar("vst_vld")

    @cbd.jit
    def _compute_scaled_query_key_dot(self, keyb_ub, j, q_ub, score_ub, base):
        with cbd.vf(mode="simd"):
            full = reg.full_mask()
            acc = reg.vdups(0.0, cbd.dtypes.float32, mask=full)
            for c in range(self.dc):
                kb = reg.vcast(reg.vload_unpack(
                               keyb_ub, j * self.d + c * VECTOR_CHUNK_ELEMENTS, unpack_mode=reg.UnpackMode.B16_TO_B32),
                               cbd.dtypes.float32, mask=full)
                acc = reg.vadd(acc, reg.vmul(reg.vload(q_ub, c * VECTOR_CHUNK_ELEMENTS), kb, mask=full), mask=full)
            s = reg.vreduce_sum(acc, mask=full)
            s = reg.vmuls(s, 1.0 / (self.d**0.5), mask=full)
            reg.vstore_first(score_ub, base + j, s)
            reg.vmem_bar("vst_vld")

    @cbd.jit
    def _compute_sink_softmax_statistics(self, score_ub, sink_ub, p_ub, denom_ub):
        with cbd.vf(mode="simd"):
            full = reg.full_mask()
            m = reg.vdups(NEG_INF, cbd.dtypes.float32, mask=full)
            for c in range(self.n_chunk):
                m = reg.vmax(m, reg.vreduce_max(reg.vload(score_ub, c * VECTOR_CHUNK_ELEMENTS), mask=full), mask=full)
            sink_b = reg.vload_broadcast(sink_ub, 0)
            m = reg.vdup(reg.vmax(m, sink_b, mask=full), mask=full)
            s = reg.vdups(0.0, cbd.dtypes.float32, mask=full)
            for c in range(self.n_chunk):
                p = reg.vexp_sub(reg.vload(score_ub, c * VECTOR_CHUNK_ELEMENTS), m, mask=full)
                reg.vstore(p_ub, c * VECTOR_CHUNK_ELEMENTS, p, full)
                s = reg.vadd(s, reg.vreduce_sum(p, mask=full), mask=full)
            reg.vstore_first(denom_ub, 0, reg.vadd(s, reg.vexp_sub(sink_b, m, mask=full), mask=full))
            reg.vmem_bar("vst_vld")

    @cbd.jit
    def _accumulate_weighted_values(self, valb_ub, p_ub, base, res_acc_ub):
        with cbd.vf(mode="simd"):
            full = reg.full_mask()
            for c in range(self.dc):
                res = reg.vload(res_acc_ub, c * VECTOR_CHUNK_ELEMENTS)
                for j in range(self.bn):
                    pj = reg.vload_broadcast(p_ub, base + j)
                    vj = reg.vcast(
                        reg.vload_unpack(
                        valb_ub, j * self.d + c * VECTOR_CHUNK_ELEMENTS, unpack_mode=reg.UnpackMode.B16_TO_B32),
                        cbd.dtypes.float32, mask=full)
                    res = reg.vadd(res, reg.vmul(vj, pj, mask=full), mask=full)
                reg.vstore(res_acc_ub, c * VECTOR_CHUNK_ELEMENTS, res, full)
            reg.vmem_bar("vst_vld")

    @cbd.jit
    def _normalize_attention_output(self, res_acc_ub, denom_ub, outb_ub):
        with cbd.vf(mode="simd"):
            full = reg.full_mask()
            denom_b = reg.vload_broadcast(denom_ub, 0)
            for c in range(self.dc):
                out = reg.vdiv(reg.vload(res_acc_ub, c * VECTOR_CHUNK_ELEMENTS), denom_b, mask=full)
                reg.vstore_pack(outb_ub, c * VECTOR_CHUNK_ELEMENTS,
                                reg.vcast(out, cbd.dtypes.bfloat16, mask=full, reg_layout=cbd.RegLayout.ZERO), full,
                                pack_mode=reg.PackMode.B32_TO_B16)
            reg.vmem_bar("vst_vld")

    @cbd.kernel
    def dual_cache_vector_attention_kernel(self, out_gm: cbd.Tensor, q_gm: cbd.Tensor, wkc_gm: cbd.Tensor,
                                           wvc_gm: cbd.Tensor, wbt_gm: cbd.Tensor, ckc_gm: cbd.Tensor,
                                           cvc_gm: cbd.Tensor, cbt_gm: cbd.Tensor, idx_gm: cbd.Tensor,
                                           sink_gm: cbd.Tensor, zero_gm: cbd.Tensor):
        _m, d, k, ps, bn = self.m, self.d, self.k, self.page_size, self.bn
        qb_ub = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.bfloat16, cbd.make_layout((1, d)))
        keyb_ub = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.bfloat16, cbd.make_layout((bn, d)))
        valb_ub = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.bfloat16, cbd.make_layout((bn, d)))
        q_ub = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.float32, cbd.make_layout((1, d)))
        score_ub = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.float32, cbd.make_layout((k,)))
        p_ub = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.float32, cbd.make_layout((k,)))
        res_acc_ub = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.float32, cbd.make_layout((1, d)))
        outb_ub = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.bfloat16, cbd.make_layout((1, d)))
        denom_ub = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.float32, cbd.make_layout((1, 1)))
        sink_ub = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.float32, cbd.make_layout((1, 1)))

        # One block per query head/row: the 64 heads are independent (shared
        # KV), so distribute them over the AIV cores instead of serializing.
        row = cbd.get_block_idx()
        cbd.mem_copy(qb_ub, cbd.tile_slice(q_gm, (1, d), (row, 0)))
        cbd.mem_copy(sink_ub, cbd.tile_slice(sink_gm, (1, 1), (0, row)))
        self._upcast_query(qb_ub, q_ub)
        self._initialize_masked_scores(score_ub)
        with cbd.vf(mode="simd"):
            _full = reg.full_mask()
            for _c in range(self.dc):
                reg.vstore(
                    res_acc_ub, _c * VECTOR_CHUNK_ELEMENTS, reg.vdups(0.0, cbd.dtypes.float32, mask=_full), _full)
            reg.vmem_bar("vst_vld")
        # Zero K/V rows once.  Invalid lanes are already masked (score -inf ->
        # p = 0), so a per-tile re-zero is unnecessary: valid rows get
        # overwritten on gather and invalid rows stay 0 / finite stale data.
        self._zero_bf16_kv_rows(keyb_ub, bn, zero_gm)
        self._zero_bf16_kv_rows(valb_ub, bn, zero_gm)
        # Pass 1: gather K tiles and score valid keys.
        for t in range(self.ntile):
            for j in range(bn):
                logical = cbd.dtypes.int32(idx_gm[row, t * bn + j])
                if logical >= 0:
                    if logical < self.win_len:
                        page = cbd.dtypes.int32(wbt_gm[cbd.dtypes.int64(logical // ps)])
                        phys = cbd.dtypes.int64(page * ps + cbd.dtypes.int32(logical % ps))
                        cbd.mem_copy(cbd.tile_slice(keyb_ub, (1, d), (j, 0)), cbd.tile_slice(wkc_gm, (1, d), (phys, 0)))
                    else:
                        cidx = logical - self.win_len
                        page = cbd.dtypes.int32(cbt_gm[cbd.dtypes.int64(cidx // ps)])
                        phys = cbd.dtypes.int64(page * ps + cbd.dtypes.int32(cidx % ps))
                        cbd.mem_copy(cbd.tile_slice(keyb_ub, (1, d), (j, 0)), cbd.tile_slice(ckc_gm, (1, d), (phys, 0)))
                    self._compute_scaled_query_key_dot(keyb_ub, j, q_ub, score_ub, t * bn)
        self._compute_sink_softmax_statistics(score_ub, sink_ub, p_ub, denom_ub)
        # Pass 2: re-gather V tiles and accumulate.
        for t in range(self.ntile):
            for j in range(bn):
                logical = cbd.dtypes.int32(idx_gm[row, t * bn + j])
                if logical >= 0:
                    if logical < self.win_len:
                        page = cbd.dtypes.int32(wbt_gm[cbd.dtypes.int64(logical // ps)])
                        phys = cbd.dtypes.int64(page * ps + cbd.dtypes.int32(logical % ps))
                        cbd.mem_copy(cbd.tile_slice(valb_ub, (1, d), (j, 0)), cbd.tile_slice(wvc_gm, (1, d), (phys, 0)))
                    else:
                        cidx = logical - self.win_len
                        page = cbd.dtypes.int32(cbt_gm[cbd.dtypes.int64(cidx // ps)])
                        phys = cbd.dtypes.int64(page * ps + cbd.dtypes.int32(cidx % ps))
                        cbd.mem_copy(cbd.tile_slice(valb_ub, (1, d), (j, 0)), cbd.tile_slice(cvc_gm, (1, d), (phys, 0)))
            self._accumulate_weighted_values(valb_ub, p_ub, t * bn, res_acc_ub)
        self._normalize_attention_output(res_acc_ub, denom_ub, outb_ub)
        cbd.mem_copy(cbd.tile_slice(out_gm, (1, d), (row, 0)), outb_ub)
