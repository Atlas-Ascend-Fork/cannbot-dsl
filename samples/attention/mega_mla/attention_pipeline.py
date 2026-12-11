# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


# fmt: off

"""Token-local QK, online sink Softmax and PV pipeline with paired AIVs.

The Cube and Vector engines share bounded rings. Online maxima and sums
rescale prior PV accumulators when later KV tiles extend the Softmax domain.
"""

from __future__ import annotations

import cannbotdsl as cbd
import cannbotdsl.reg as reg


if __package__:
    from .attention_geometry import HEAD_DIM
    from .dual_cache_vector_attention import NEG_INF, VECTOR_CHUNK_ELEMENTS
else:
    from attention_geometry import HEAD_DIM
    from dual_cache_vector_attention import NEG_INF, VECTOR_CHUNK_ELEMENTS

D = HEAD_DIM


class _SmallKAttentionMatmul:
    """Token-local M32/M64, N128 QK/PV engine with L0 double buffering."""

    def __init__(self, tile_m=64, tile_n=128, tile_d=D):
        self.tile_m, self.tile_n, self.tile_d = tile_m, tile_n, tile_d
        # Stream 128-wide slices from resident L1.  QK and PV now have the
        # same B tile [128,128], so one 32-KiB-slot L0B channel can be shared;
        # depth=2 consumes the full 64-KiB L0B budget.
        self.l0_k = 128
        self.pv_n = 128
        self.q_l1 = cbd.RingBuffer(cbd.MemLoc.L1, cbd.dtypes.bfloat16, cbd.make_layout((tile_m, tile_d)), depth=1)
        # QK writes and reads a slot; delayed PV is its last consumer.
        # Three slots cover the two-tick QK -> PV lag plus current producer.
        self.kv_l1 = cbd.RingBuffer(cbd.MemLoc.L1, cbd.dtypes.bfloat16, cbd.make_layout((tile_n, tile_d)), depth=3)
        self.qk_l0a = cbd.RingBuffer(cbd.MemLoc.L0A, cbd.dtypes.bfloat16, cbd.make_layout((tile_m, self.l0_k)), depth=2)
        self.l0b = cbd.RingBuffer(cbd.MemLoc.L0B, cbd.dtypes.bfloat16, cbd.make_layout((tile_n, self.l0_k)), depth=2)
        self.qk_l0c = cbd.RingBuffer(cbd.MemLoc.L0C, cbd.dtypes.float32, cbd.make_layout((tile_m, tile_n)), depth=2)
        self.pv_l0a = cbd.RingBuffer(cbd.MemLoc.L0A, cbd.dtypes.bfloat16, cbd.make_layout((tile_m, tile_n)), depth=2)
        self.pv_l0c = cbd.RingBuffer(cbd.MemLoc.L0C, cbd.dtypes.float32, cbd.make_layout((tile_m, self.pv_n)), depth=2)

    def load_query(self, q_gm):
        cbd.mem_copy(self.q_l1.next_write(), q_gm)
        return self.q_l1.next_read()

    def compute_query_key(self, k_gm, qk_ub, q_slot):
        k_slot = self.kv_l1.next_write()
        cbd.mem_copy(k_slot, k_gm)
        acc = self.qk_l0c.next_write()
        for ki in range(self.tile_d // self.l0_k):
            q_l1_slice = cbd.tile_slice(q_slot, (self.tile_m, self.l0_k), (0, ki))
            k_l1_slice = cbd.tile_slice(k_slot, (self.tile_n, self.l0_k), (0, ki))
            cbd.mem_copy(self.qk_l0a.next_write(), q_l1_slice)
            cbd.mem_copy(self.l0b.next_write(), k_l1_slice)
            cbd.matmul(acc, self.qk_l0a.next_read(), self.l0b.next_read(), init=(ki == 0))
        cbd.mem_copy(qk_ub, (self.qk_l0c.next_read())[: self.tile_m, : self.tile_n].partition(dim=0, alignment=16))

    def compute_probability_value(self, p_l1, pv_ub):
        v_slot = self.kv_l1.next_read()
        cbd.mem_copy(self.pv_l0a.next_write(), p_l1)
        p_slot = self.pv_l0a.next_read()
        for di in range(self.tile_d // self.pv_n):
            v_l1_slice = cbd.tile_slice(v_slot, (self.tile_n, self.pv_n), (0, di))
            cbd.mem_copy(self.l0b.next_write(), (v_l1_slice).permute((1, 0)))
            acc = self.pv_l0c.next_write()
            cbd.matmul(acc, p_slot, self.l0b.next_read(), init=True)
            cbd.mem_copy(pv_ub.next_write(),
                         (self.pv_l0c.next_read())[: self.tile_m, : self.pv_n].partition(dim=0, alignment=16))


@cbd.jit
def _mask_index_prefix(idx_ub, width, valid_length):
    """只在 UB 将有效前缀之外置 -1；不改写调用方的索引。"""
    with cbd.vf(mode="simd"):
        full = reg.full_mask()
        invalid = reg.vdups(-1, cbd.dtypes.int32, mask=full)
        for col in range(0, width, 64):
            remaining = cbd.dtypes.int32(valid_length - col)
            if remaining < 0:
                remaining = cbd.dtypes.int32(0)
            prefix, _ = reg.update_mask(remaining, elem_bits=32)
            index = reg.vload(idx_ub, col)
            reg.vstore(idx_ub, col, reg.vselect(index, invalid, cond_mask=prefix), full)
        reg.vmem_bar("vst_vld")


class _SmallKAttentionVector:
    """Two-AIV half-M online softmax and online output accumulation."""

    def __init__(self, tile_vec_m=32, tile_n=128, tile_d=D):
        self.tile_vec_m = tile_vec_m
        self.tile_m = tile_vec_m * 2
        self.tile_n, self.tile_d = tile_n, tile_d
        self.subblock = cbd.get_subblock_id()
        self.sm_max = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.float32, cbd.make_layout((tile_vec_m, 1)))
        self.sm_sum = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.float32, cbd.make_layout((tile_vec_m, 1)))
        self.sm_exp = [
            cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.float32, cbd.make_layout((tile_vec_m, 1)))
            for _ in range(3)
        ]
        self.tmp_max = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.float32, cbd.make_layout((tile_vec_m, 1)))
        self.tmp_sum = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.float32, cbd.make_layout((tile_vec_m, 1)))
        self.res_o = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.float32, cbd.make_layout((tile_vec_m, tile_d)))
        self.p_ub = cbd.RingBuffer(cbd.MemLoc.UB, cbd.dtypes.bfloat16, cbd.make_layout((tile_vec_m, tile_n)), depth=2,
                                   data_format="nz", physical_layout=cbd.make_layout(
                                   ((tile_n + 15) // 16, (tile_vec_m + 15) // 16, 16, 16),
                                   stride=(((tile_vec_m + 15) // 16) * 256 + 16, 256, 16, 1)))
        self.o_ub = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.bfloat16, cbd.make_layout((tile_vec_m, tile_d)))
        self.idx_ub = cbd.RingBuffer(cbd.MemLoc.UB, cbd.dtypes.int32, cbd.make_layout((1, tile_n)), depth=2)
        self.sink_ub = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.float32, cbd.make_layout((1, tile_vec_m)))

    @cbd.jit
    def load_sink(self, attn_sink_gm, head0):
        if self.subblock == 0:
            cbd.mem_copy(self.sink_ub, attn_sink_gm[0:1, head0:head0 + self.tile_vec_m])
        else:
            cbd.mem_copy(self.sink_ub, attn_sink_gm[0:1, head0 + self.tile_vec_m:head0 + self.tile_m])

    @cbd.jit
    def _mask_invalid_kv_positions(self, qk_ub, idx_ub):
        with cbd.vf(mode="simd"):
            stride = qk_ub.physical_layout.stride[0]
            for col in range(0, self.tile_n, 64):
                lanes, _ = reg.update_mask(64, elem_bits=32)
                idx = reg.vload(idx_ub, col)
                zero = reg.vdups(0, cbd.dtypes.int32, mask=lanes)
                invalid = reg.vlt(idx, zero, mask=lanes)
                neg = reg.vdups(NEG_INF, cbd.dtypes.float32, mask=lanes)
                for row in range(self.tile_vec_m):
                    off = row * stride + col
                    s = reg.vload(qk_ub, off)
                    reg.vstore(qk_ub, off, reg.vselect(neg, s, cond_mask=invalid), lanes)
            reg.vmem_bar("vst_vld")

    def _probability_nz_strides(self):
        # A step along N1 crosses all M1 blocks plus one padded 16-element
        # block: 33 for Mv=32 and 17 for the T16 Mv=16 specialization.
        m1 = self.tile_vec_m // 16
        return 16, 256, 16, m1 * 16 + 1

    def _pack_exponential_probability_row(
        self, qk_ub, p_ub, base, nz_off, max_buf, row, half_mask, b16_mask, full, block_stride):
        mx = reg.vload_broadcast(max_buf, row)
        ve, vo = reg.vload_deinterleave(qk_ub, base, width="b32")
        ve = reg.vexp_sub(ve, mx, mask=half_mask)
        vo = reg.vexp_sub(vo, mx, mask=half_mask)
        he = reg.vcast(ve, cbd.dtypes.bfloat16, mask=half_mask, reg_layout=cbd.RegLayout.ZERO)
        ho = reg.vcast(vo, cbd.dtypes.bfloat16, mask=half_mask, reg_layout=cbd.RegLayout.ONE)
        merged = reg.vbitwise_or(he, ho, mask=b16_mask)
        reg.vstore_strided(p_ub, nz_off, merged, b16_mask, block_stride=block_stride, repeat_stride=0)
        return ve, vo

    @cbd.jit
    def initialize_softmax_state(self, qk_ub, idx_ub, p_ub):
        self._mask_invalid_kv_positions(qk_ub, idx_ub)
        with cbd.vf(mode="simd"):
            lanes, _ = reg.update_mask(64, elem_bits=32)
            rowmask, _ = reg.update_mask(self.tile_vec_m, elem_bits=32)
            stride = qk_ub.physical_layout.stride[0]
            for row in range(self.tile_vec_m):
                base = row * stride
                val0 = reg.vload(qk_ub, base)
                val1 = reg.vload(qk_ub, base + 64)
                reg.vstore_first(self.sm_max, row, reg.vreduce_max(reg.vmax(val0, val1, mask=lanes), mask=lanes))
            reg.vmem_bar("vst_vld")
            old = reg.vload(self.sm_max, 0)
            attn_sink = reg.vload(self.sink_ub, 0)
            reg.vstore(self.sm_max, 0, reg.vmax(old, attn_sink, mask=rowmask), rowmask)
            reg.vmem_bar("vst_vld")
            m0, s_m1, s_m0, block_stride = self._probability_nz_strides()
            half, _ = reg.update_mask((self.tile_n + 1) // 2, elem_bits=32)
            b16, _ = reg.update_mask(self.tile_n, elem_bits=16)
            full, _ = reg.update_mask(64, elem_bits=32)
            for row in range(self.tile_vec_m):
                base = row * stride
                nz_off = (row // m0) * s_m1 + (row % m0) * s_m0
                ve, vo = self._pack_exponential_probability_row(
                    qk_ub, p_ub, base, nz_off, self.sm_max, row, half, b16, full, block_stride)
                rsum = reg.vreduce_sum(reg.vadd(ve, vo, mask=full), mask=half)
                reg.vstore_first(self.sm_sum, row, rsum)
            reg.vmem_bar("vst_vld")
            run_m = reg.vload(self.sm_max, 0)
            run_l = reg.vload(self.sm_sum, 0)
            sink_l = reg.vexp_sub(attn_sink, run_m, mask=rowmask)
            reg.vstore(self.sm_sum, 0, reg.vadd(run_l, sink_l, mask=rowmask), rowmask)
            reg.vmem_bar("vst_vld")

    @cbd.jit
    def update_softmax_state(self, qk_ub, idx_ub, p_ub, slot):
        self._mask_invalid_kv_positions(qk_ub, idx_ub)
        sm_exp = self.sm_exp[slot]
        with cbd.vf(mode="simd"):
            lanes, _ = reg.update_mask(64, elem_bits=32)
            rowmask, _ = reg.update_mask(self.tile_vec_m, elem_bits=32)
            stride = qk_ub.physical_layout.stride[0]
            for row in range(self.tile_vec_m):
                base = row * stride
                val0 = reg.vload(qk_ub, base)
                val1 = reg.vload(qk_ub, base + 64)
                reg.vstore_first(self.tmp_max, row, reg.vreduce_max(reg.vmax(val0, val1, mask=lanes), mask=lanes))
            reg.vmem_bar("vst_vld")
            old_m = reg.vload(self.sm_max, 0)
            new_m = reg.vmax(old_m, reg.vload(self.tmp_max, 0), mask=rowmask)
            reg.vstore(self.tmp_max, 0, new_m, rowmask)
            reg.vmem_bar("vst_vld")
            m0, s_m1, s_m0, block_stride = self._probability_nz_strides()
            half, _ = reg.update_mask((self.tile_n + 1) // 2, elem_bits=32)
            b16, _ = reg.update_mask(self.tile_n, elem_bits=16)
            full, _ = reg.update_mask(64, elem_bits=32)
            for row in range(self.tile_vec_m):
                base = row * stride
                nz_off = (row // m0) * s_m1 + (row % m0) * s_m0
                ve, vo = self._pack_exponential_probability_row(
                    qk_ub, p_ub, base, nz_off, self.tmp_max, row, half, b16, full, block_stride)
                rsum = reg.vreduce_sum(reg.vadd(ve, vo, mask=full), mask=half)
                reg.vstore_first(self.tmp_sum, row, rsum)
            reg.vmem_bar("vst_vld")
            new_m = reg.vload(self.tmp_max, 0)
            alpha = reg.vexp_sub(old_m, new_m, mask=rowmask)
            reg.vstore(sm_exp, 0, alpha, rowmask)
            reg.vstore(self.sm_max, 0, new_m, rowmask)
            old_l = reg.vload(self.sm_sum, 0)
            tile_l = reg.vload(self.tmp_sum, 0)
            reg.vstore(self.sm_sum, 0, reg.vmadd(old_l, alpha, tile_l, mask=rowmask), rowmask)
            reg.vmem_bar("vst_vld")

    def store_probability_tile(self, p_l1):
        cbd.mem_copy((p_l1)[: self.tile_m, : self.tile_n].partition(dim=0, alignment=16, part_id=self.subblock),
                     self.p_ub.next_read())

    def initialize_output_chunk(self, pv_ub, d_idx):
        dst = cbd.tile_slice(self.res_o, (self.tile_vec_m, 128), (0, d_idx))
        cbd.mem_copy(dst, pv_ub)

    @cbd.jit
    def accumulate_output_chunk(self, pv_ub, slot, d_idx):
        sm_exp = self.sm_exp[slot]
        with cbd.vf(mode="simd"):
            for row in range(self.tile_vec_m):
                alpha = reg.vload_broadcast(sm_exp, row)
                res_base = row * self.tile_d + d_idx * 128
                pv_base = row * 128
                for col in range(0, 128, VECTOR_CHUNK_ELEMENTS):
                    mask, _ = reg.update_mask(128 - col, elem_bits=32)
                    val = reg.vmadd(
                        reg.vload(self.res_o, res_base + col), alpha, reg.vload(pv_ub, pv_base + col), mask=mask)
                    reg.vstore(self.res_o, res_base + col, val, mask)
            reg.vmem_bar("vst_vld")

    @cbd.jit
    def normalize_final_output_chunk(self, pv_ub, slot, d_idx):
        sm_exp = self.sm_exp[slot]
        with cbd.vf(mode="simd"):
            for row in range(self.tile_vec_m):
                alpha = reg.vload_broadcast(sm_exp, row)
                denom = reg.vload_broadcast(self.sm_sum, row)
                res_base = row * self.tile_d + d_idx * 128
                pv_base = row * 128
                for col in range(0, 128, VECTOR_CHUNK_ELEMENTS):
                    mask, _ = reg.update_mask(128 - col, elem_bits=32)
                    val = reg.vmadd(
                        reg.vload(self.res_o, res_base + col), alpha, reg.vload(pv_ub, pv_base + col), mask=mask)
                    reg.vstore(self.res_o, res_base + col, reg.vdiv(val, denom, mask=mask), mask)
            reg.vmem_bar("vst_vld")

    @cbd.jit
    def store_attention_output(self, out_tile):
        with cbd.vf(mode="simd"):
            full = reg.full_mask()
            for row in range(self.tile_vec_m):
                base = row * self.tile_d
                for col in range(0, self.tile_d, VECTOR_CHUNK_ELEMENTS):
                    off = base + col
                    val = reg.vcast(
                        reg.vload(self.res_o, off), cbd.dtypes.bfloat16, mask=full, reg_layout=cbd.RegLayout.ZERO)
                    reg.vstore_pack(self.o_ub, off, val, full, pack_mode=reg.PackMode.B32_TO_B16)
            reg.vmem_bar("vst_vld")
        if self.subblock == 0:
            cbd.mem_copy(out_tile[0:self.tile_vec_m, 0:self.tile_d], self.o_ub)
        else:
            cbd.mem_copy(out_tile[self.tile_vec_m:self.tile_m, 0:self.tile_d], self.o_ub)


class _SmallKAttentionPipeline:
    """Per-token M32/M64 head-tile QK -> online softmax -> PV pipeline."""

    def __init__(self, k, tile_m=64):
        self.k = k
        self.tile_m, self.tile_vm = tile_m, tile_m // 2
        self.tile_n, self.tile_d = 128, D
        self.mm = _SmallKAttentionMatmul(self.tile_m, self.tile_n, self.tile_d)
        self.vec = _SmallKAttentionVector(self.tile_vm, self.tile_n, self.tile_d)
        self.qk_ub = cbd.RingBuffer(
            cbd.MemLoc.UB, cbd.dtypes.float32, cbd.make_layout((self.tile_vm, self.tile_n)), depth=2)
        self.pv_ub = cbd.RingBuffer(cbd.MemLoc.UB, cbd.dtypes.float32, cbd.make_layout((self.tile_vm, self.mm.pv_n)),
                                    depth=self.tile_d // self.mm.pv_n)
        self.p_l1 = cbd.RingBuffer(
            cbd.MemLoc.L1, cbd.dtypes.bfloat16, cbd.make_layout((self.tile_m, self.tile_n)), depth=2)

    @cbd.jit
    def run_attention_head_tile(self, q_tile, kv_tile, win_idx_tile, cmp_idx_tile, win_len, win_valid, cmp_valid,
                                use_lengths, attn_sink_gm, out_tile, head0):
        q_slot = self.mm.load_query(q_tile)
        self.vec.load_sink(attn_sink_gm, head0)
        tiles = self.k // self.tile_n
        for tick in range(tiles + 3):
            if tick < tiles:
                n0 = tick * self.tile_n
                self.mm.compute_query_key(
                    kv_tile[n0:n0 + self.tile_n, 0:self.tile_d], self.qk_ub.next_write(), q_slot)
            if tick >= 1 and tick - 1 < tiles:
                nt = tick - 1
                n0 = nt * self.tile_n
                idx_write = self.vec.idx_ub.next_write()
                valid_length = cbd.dtypes.int32(win_valid - n0)
                if n0 < win_len:
                    cbd.mem_copy(idx_write, win_idx_tile[0:1, n0:n0 + self.tile_n])
                else:
                    cmp_n0 = n0 - win_len
                    cbd.mem_copy(idx_write, cmp_idx_tile[0:1, cmp_n0:cmp_n0 + self.tile_n])
                    valid_length = cbd.dtypes.int32(cmp_valid - cmp_n0)
                idx_read = self.vec.idx_ub.next_read()
                if use_lengths:
                    _mask_index_prefix(idx_read, self.tile_n, valid_length)
                qk_read = self.qk_ub.next_read()
                p_write = self.vec.p_ub.next_write()
                if nt == 0:
                    self.vec.initialize_softmax_state(qk_read, idx_read, p_write)
                else:
                    self.vec.update_softmax_state(qk_read, idx_read, p_write, nt % 3)
                self.vec.store_probability_tile(self.p_l1.next_write())
            if tick >= 2 and tick - 2 < tiles:
                self.mm.compute_probability_value(self.p_l1.next_read(), self.pv_ub)
            if tick >= 3 and tick - 3 < tiles:
                nt = tick - 3
                for di in range(self.tile_d // self.mm.pv_n):
                    pv_read = self.pv_ub.next_read()
                    if nt == 0:
                        self.vec.initialize_output_chunk(pv_read, di)
                    elif nt + 1 == tiles:
                        self.vec.normalize_final_output_chunk(pv_read, nt % 3, di)
                    else:
                        self.vec.accumulate_output_chunk(pv_read, nt % 3, di)
        self.vec.store_attention_output(out_tile)
