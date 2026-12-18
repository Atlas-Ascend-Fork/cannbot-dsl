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

from cannbotdsl import (
    from_tensor,
    make_layout,
    get_mem_size,
    MemLoc,
    RegLayout,
    dtypes,
    tile_slice as tile_view,
    is_aic,
)
from cannbotdsl.buffer import Buffer
from cannbotdsl.ring_buffer import RingBuffer
from cannbotdsl.lang import const_expr
from cannbotdsl.lang.jit import jit
from cannbotdsl.lang.vf import vf
from cannbotdsl.ops import reg as rr
from cannbotdsl.ops.arch import get_subblock_id, get_block_num
from cannbotdsl.ops.matmul import matmul
from cannbotdsl.ops.cube import set_mmad_direction
from cannbotdsl.ops.memcpy import mem_copy, copy_options
from cannbotdsl.ops.sync import vec_sync_all

if __package__:
    from .attention_geometry import HEAD_DIM, select_merge_rows
    from .sparse_mla_attention import MqsmlaKernel
else:
    from attention_geometry import HEAD_DIM, select_merge_rows
    from sparse_mla_attention import MqsmlaKernel

D = HEAD_DIM


# Shared indexed codec and online KV-split pipeline for logical M8/M16.
class _SplitKvCodec(MqsmlaKernel):
    def __init__(self):
        pass


class _SplitKvAttention:
    def __init__(
        self,
        tokens,
        heads,
        parts,
        k=640,
        win_len=128,
        tile_n=64,
        indexed=True,
        batch_consistency=False,
        dynamic_shapes=False,
    ):
        self.tokens, self.heads, self.parts = tokens, heads, parts
        self.indexed = indexed
        self.dynamic_shapes = dynamic_shapes
        self.batch_consistency = batch_consistency
        self.h, self.n, self.k, self.win_len = heads, tile_n, k, win_len
        self.split_heads = heads >= 32
        self.vh = heads // 2 if self.split_heads else heads
        self.vd = D if self.split_heads else D // 2
        accum_depth = min(2, get_mem_size("l0c") // (heads * (tile_n + D) * 4))
        self.sub = get_subblock_id()
        self.codec = _SplitKvCodec()
        self.q_l1 = Buffer(
            MemLoc.L1, dtypes.bfloat16, make_layout((self.h, D)), data_format="nz"
        )
        self.kv = RingBuffer(
            MemLoc.L1,
            dtypes.bfloat16,
            make_layout((tile_n, D)),
            depth=3,
            data_format="nz",
        )
        self.p = RingBuffer(
            MemLoc.L1,
            dtypes.bfloat16,
            make_layout((self.h, tile_n)),
            depth=2,
            data_format="nz",
        )
        self.a = RingBuffer(
            MemLoc.L0A, dtypes.bfloat16, make_layout((self.h, 128)), depth=2
        )
        self.b = Buffer(
            MemLoc.L0B, dtypes.bfloat16, make_layout((D, tile_n)), data_format="nz"
        )
        self.qkc = RingBuffer(
            MemLoc.L0C,
            dtypes.float32,
            make_layout((self.h, tile_n)),
            depth=accum_depth,
        )
        self.pvc = RingBuffer(
            MemLoc.L0C,
            dtypes.float32,
            make_layout((self.h, D)),
            depth=accum_depth,
        )
        self.scores = RingBuffer(
            MemLoc.UB,
            dtypes.float32,
            make_layout((self.vh, tile_n), stride=(128, 1)),
            depth=accum_depth,
            physical_layout=make_layout((self.vh, 128)),
        )
        self.pv = RingBuffer(
            MemLoc.UB,
            dtypes.float32,
            make_layout((self.vh, self.vd)),
            depth=accum_depth,
        )
        self.idx = RingBuffer(
            MemLoc.UB, dtypes.int32, make_layout((1, tile_n)), depth=3
        )
        self.raw = RingBuffer(MemLoc.UB, dtypes.uint8, make_layout((16, 544)), depth=2)
        self.nz = RingBuffer(
            MemLoc.UB, dtypes.bfloat16, make_layout((32, 17, 16)), depth=2
        )
        self.zero = Buffer(MemLoc.UB, dtypes.uint8, make_layout((1, 544)))
        self.prob = Buffer(
            MemLoc.UB,
            dtypes.bfloat16,
            make_layout((tile_n // 16, (max(16, self.vh) + 1) * 16)),
        )
        self.m = Buffer(MemLoc.UB, dtypes.float32, make_layout((self.vh,)))
        self.l = Buffer(MemLoc.UB, dtypes.float32, make_layout((self.vh,)))
        self.alpha = RingBuffer(
            MemLoc.UB, dtypes.float32, make_layout((self.vh,)), depth=3
        )
        self.o = Buffer(MemLoc.UB, dtypes.float32, make_layout((self.vh, self.vd)))
        self.sink = Buffer(MemLoc.UB, dtypes.float32, make_layout((1, self.vh)))
        self.stats = Buffer(MemLoc.UB, dtypes.float32, make_layout((self.vh, 8)))

        if not indexed:
            self.decoded_rows = RingBuffer(
                MemLoc.UB, dtypes.bfloat16, make_layout((16, D)), depth=1
            )

    def _pack_exponential_probability_row(
        self,
        qk_ub,
        p_ub,
        base,
        nz_off,
        max_buf,
        row,
        half_mask,
        b16_mask,
        full,
        block_stride,
    ):
        mx = rr.vload_broadcast(max_buf, row)
        ve, vo = rr.vload_deinterleave(qk_ub, base, width="b32")
        ve = rr.vexp_sub(ve, mx, mask=half_mask)
        vo = rr.vexp_sub(vo, mx, mask=half_mask)
        he = rr.vcast(ve, dtypes.bfloat16, mask=half_mask, reg_layout=RegLayout.ZERO)
        ho = rr.vcast(vo, dtypes.bfloat16, mask=half_mask, reg_layout=RegLayout.ONE)
        merged = rr.vbitwise_or(he, ho, mask=b16_mask)
        rr.vstore_strided(
            p_ub, nz_off, merged, b16_mask, block_stride=block_stride, repeat_stride=0
        )
        return ve, vo

    @jit
    def initialize(self, sinks, part):
        mem_copy(
            self.sink,
            tile_view(sinks, (1, self.vh), (0, self.sub))
            if self.split_heads
            else sinks,
        )
        vec_sync_all()
        with vf(mode="simd"):
            f = rr.full_mask()
            rm, _ = rr.update_mask(self.vh, elem_bits=32)
            zero = rr.vdups(0.0, dtypes.float32, mask=f)
            m = rr.vload(self.sink, 0)
            finite_floor = rr.vdups(-3.4028234663852886e38, dtypes.float32, mask=f)
            has_sink = rr.vge(m, finite_floor, mask=rm)
            m = rr.vmax(m, finite_floor, mask=f)
            # Keep +inf as a dominating sink without inf - inf in the
            # online softmax update or the subsequent split-KV merge.
            m = rr.vmins(m, 3.4028234663852886e38, mask=f)
            mass = zero
            if part == 0:
                mass = rr.vselect(
                    rr.vdups(1.0, dtypes.float32, mask=f), zero, cond_mask=has_sink
                )
            rr.vstore(self.m, 0, m, rm)
            rr.vstore(self.l, 0, mass, rm)
            for off in range(0, self.vh * self.vd, 64):
                rr.vstore(self.o, off, zero, f)
            b = rr.vdups(0, dtypes.uint8, mask=rr.full_mask(elem_bits=8))
            for off in range(0, 544, 256):
                mask, _ = rr.update_mask(min(256, 544 - off), elem_bits=8)
                rr.vstore(self.zero, off, b, mask)
            rr.vmem_bar("vst_vld")

    @jit
    def _copy_raw_row(self, raw, cache, indices, first, row, row_bytes):
        index = dtypes.int64(indices[0, first + row])
        if index >= 0:
            page = index // cache.shape[1]
            offset = index % cache.shape[1]
            mem_copy(
                tile_view(raw, (1, row_bytes), (row, 0)),
                tile_view(
                    cache[page, None, None],
                    (1, row_bytes),
                    (offset, 0),
                ),
                options=copy_options(l2_cache_ctl=0),
            )
        else:
            mem_copy(
                tile_view(raw, (1, row_bytes), (row, 0)), self.zero[0:1, 0:row_bytes]
            )

    @jit
    def _gather_raw_rows(self, raw, cache, indices, first, row_bytes):
        if const_expr(
            not self.dynamic_shapes
            and cache.stride[0] == cache.shape[1] * row_bytes
            and not self.batch_consistency
        ):
            data = cache.view(cache.shape[0] * cache.shape[1] * row_bytes)
            for pair in range(8):
                i0 = dtypes.int64(indices[0, first + pair * 2])
                i1 = dtypes.int64(indices[0, first + pair * 2 + 1])
                if i0 >= 0 and i1 >= 0 and i0 != i1:
                    lo, hi = min(i0, i1) * row_bytes, max(i0, i1) * row_bytes
                    mem_copy(
                        tile_view(raw, (2, row_bytes), (pair, 0)),
                        (
                            data[lo:lo + row_bytes,].view(1, row_bytes),
                            data[hi:hi + row_bytes,].view(1, row_bytes),
                        ),
                        options=copy_options(l2_cache_ctl=0),
                    )
                else:
                    self._copy_raw_row(raw, cache, indices, first, pair * 2, row_bytes)
                    self._copy_raw_row(
                        raw, cache, indices, first, pair * 2 + 1, row_bytes
                    )
        else:
            for row in range(16):
                self._copy_raw_row(raw, cache, indices, first, row, row_bytes)

    @jit
    def gather_decode(self, kv_slot, win, cmp, wi, ci, token, nt, indices):
        n = self.n
        start = nt * n
        if start < self.win_len:
            mem_copy(indices, tile_view(wi, (1, n), (token, nt)))
        else:
            mem_copy(indices, tile_view(ci, (1, n), (token, nt - self.win_len // n)))
        vec_sync_all()
        for chunk in range(n // 32):
            if const_expr(self.indexed):
                raw = self.raw.next_write()
                first = self.sub * (n // 2) + chunk * 16
                if start < self.win_len:
                    self._gather_raw_rows(raw, win, indices, first, 544)
                else:
                    self._gather_raw_rows(raw, cmp, indices, first, 320)
                data = self.raw.next_read()
                decoded = self.nz.next_write()
                if start < self.win_len:
                    self.codec._antiquant_vf_fp8_g32(data, decoded)
                else:
                    self.codec._antiquant_vf_fp4_g16(data, decoded)
            else:
                first = self.sub * (n // 2) + chunk * 16
                if start < self.win_len:
                    raw = self.raw.next_write()
                    self._gather_raw_rows(raw, win, indices, first, 544)
                    self.codec._antiquant_vf_fp8_g32(
                        self.raw.next_read(), self.nz.next_write()
                    )
                else:
                    raw = self.decoded_rows.next_write()
                    for r in range(16):
                        index = dtypes.int32(indices[0, first + r])
                        if index >= 0:
                            pg = dtypes.int64(index // cmp.shape[1])
                            off = dtypes.int64(index % cmp.shape[1])
                            mem_copy(
                                tile_view(raw, (1, D), (r, 0)),
                                tile_view(cmp[pg, None, None], (1, D), (off, 0)),
                            )
                        else:
                            mem_copy(tile_view(raw, (1, D), (r, 0)), self.zero_gm)
                    data = self.decoded_rows.next_read()
                    decoded = self.nz.next_write()
                    with vf(mode="simd"):
                        mask, _ = rr.update_mask(128, elem_bits=16)
                        for row in range(16):
                            for col in range(0, D, 128):
                                self.codec._v0_store(
                                    decoded,
                                    row,
                                    col,
                                    rr.vload(data, row * D + col),
                                    mask,
                                )
            src = from_tensor(
                self.nz.next_read(),
                layout=make_layout((32, 256), stride=(272, 1)),
                data_format="nd",
            )
            dst = from_tensor(
                kv_slot, layout=make_layout((32, n * 16)), data_format="nd"
            )
            mem_copy(tile_view(dst, (32, 256), (0, self.sub * (n // 32) + chunk)), src)

    @jit
    def query_key(self, kv_slot):
        set_mmad_direction("n")
        acc = self.qkc.next_write()
        for k in range(4):
            a = self.a.next_write()
            b = from_tensor(self.b, layout=make_layout((self.n, 128)), data_format="nz")
            mem_copy(a, tile_view(self.q_l1, (self.h, 128), (0, k)))
            mem_copy(b, tile_view(kv_slot, (self.n, 128), (0, k)))
            matmul(acc, self.a.next_read(), b, init=k == 0)
        s = self.scores.next_write()
        c = self.qkc.next_read()
        if const_expr(self.split_heads):
            mem_copy(s, c.partition(dim=0))
        else:
            mem_copy(s, c, options=copy_options(dst_subblock=0))
            mem_copy(s, c, options=copy_options(dst_subblock=1))

    @jit
    def softmax(self, score, p_slot, indices):
        alpha_slot = self.alpha.next_write()
        with vf(mode="simd"):
            f = rr.full_mask()
            mask, _ = rr.update_mask(self.n, elem_bits=32)
            im = rr.vload(indices, 0)
            valid = rr.vge(im, rr.vdups(0, dtypes.int32, mask=f), mask=mask)
            for row in range(self.vh):
                base = row * 128
                neg_inf = rr.vreinterpret(
                    rr.vdups(4286578688, dtypes.uint32, mask=f), dtypes.float32
                )
                s = rr.vselect(rr.vload(score, base), neg_inf, cond_mask=valid)
                old = rr.vload_broadcast(self.m, row)
                mx = rr.vmax(old, rr.vreduce_max(s, mask=mask), mask=f)
                alpha = rr.vexp_sub(old, mx, mask=f)
                rr.vstore_first(self.m, row, mx)
                rr.vstore_first(alpha_slot, row, alpha)
                rr.vstore(score, base, s, mask)
            rr.vmem_bar("vst_vld")
        with vf(mode="simd"):
            f = rr.full_mask()
            half, _ = rr.update_mask(self.n // 2, elem_bits=32)
            b16, _ = rr.update_mask(self.n, elem_bits=16)
            for row in range(self.vh):
                ve, vo = self._pack_exponential_probability_row(
                    score,
                    self.prob,
                    row * 128,
                    row * 16,
                    self.m,
                    row,
                    half,
                    b16,
                    f,
                    max(16, self.vh) + 1,
                )
                total = rr.vreduce_sum(rr.vadd(ve, vo, mask=f), mask=half)
                mass = rr.vmadd(
                    rr.vload_broadcast(self.l, row),
                    rr.vload_broadcast(alpha_slot, row),
                    total,
                    mask=f,
                )
                rr.vstore_first(self.l, row, mass)
            rr.vmem_bar("vst_vld")
        self.pack_probability(p_slot)

    @jit
    def pack_probability(self, p_slot):
        src = from_tensor(
            self.prob,
            layout=make_layout(
                (self.n // 16, self.vh * 16), stride=((max(16, self.vh) + 1) * 16, 1)
            ),
            data_format="nd",
        )
        dst = from_tensor(
            p_slot,
            layout=make_layout((self.n // 16, max(16, self.h) * 16)),
            data_format="nd",
        )
        if const_expr(self.split_heads):
            mem_copy(tile_view(dst, (self.n // 16, self.vh * 16), (0, self.sub)), src)
        else:
            count = self.n // 32
            mem_copy(
                tile_view(dst, (count, self.h * 16), (self.sub, 0)),
                tile_view(src, (count, self.h * 16), (self.sub, 0)),
            )

    @jit
    def probability_value(self, p_slot, kv_slot):
        set_mmad_direction("n")
        a = from_tensor(
            self.a.next_write(), layout=make_layout((self.h, self.n)), data_format="nz"
        )
        mem_copy(a, p_slot)
        a = from_tensor(
            self.a.next_read(), layout=make_layout((self.h, self.n)), data_format="nz"
        )
        b = self.b
        mem_copy(b, kv_slot.permute((1, 0)))
        c = self.pvc.next_write()
        matmul(c, a, b, init=True, unit_flag=3)
        mem_copy(
            self.pv.next_write(),
            self.pvc.next_read().partition(dim=0 if self.split_heads else 1),
            options=copy_options(unit_flag=3),
        )

    @jit
    def update_output(self, pv, alpha_slot):
        with vf(mode="simd"):
            f = rr.full_mask()
            for row in range(self.vh):
                alpha = rr.vload_broadcast(alpha_slot, row)
                for col in range(0, self.vd, 64):
                    off = row * self.vd + col
                    value = rr.vmadd(
                        rr.vload(self.o, off), alpha, rr.vload(pv, off), mask=f
                    )
                    rr.vstore(self.o, off, value, f)
            rr.vmem_bar("vst_vld")

    @jit
    def run(self, q, win, cmp, wi, ci, sinks, partial, stats, block, zero_gm):
        self.zero_gm = zero_gm
        for job in range(block, self.tokens * self.parts, get_block_num()):
            token, part = (job // self.parts, job % self.parts)
            query_group = token
            tiles = (self.k // self.n - part + self.parts - 1) // self.parts
            if is_aic():
                mem_copy(
                    self.q_l1,
                    tile_view(
                        q.view(self.tokens * self.heads, D),
                        (self.h, D),
                        (query_group, 0),
                    ),
                )
                current = self.kv.next_read()
                self.query_key(current)
                for step in range(1, tiles):
                    previous = current
                    current = self.kv.next_read()
                    self.query_key(current)
                    self.probability_value(self.p.next_read(), previous)
                self.probability_value(self.p.next_read(), current)
            else:
                self.initialize(sinks, part)
                for tick in range(tiles + 2):
                    if tick < tiles:
                        nt = part + tick * self.parts
                        self.gather_decode(
                            self.kv.next_write(),
                            win,
                            cmp,
                            wi,
                            ci,
                            token,
                            nt,
                            self.idx.next_write(),
                        )
                    if tick >= 1 and tick - 1 < tiles:
                        self.softmax(
                            self.scores.next_read(),
                            self.p.next_write(),
                            self.idx.next_read(),
                        )
                    if tick >= 2 and tick - 2 < tiles:
                        self.update_output(self.pv.next_read(), self.alpha.next_read())
                dest = tile_view(
                    partial.view(self.tokens * self.parts * self.h, D),
                    (self.h, D),
                    (job, 0),
                )
                mem_copy(
                    dest.partition(dim=0 if self.split_heads else 1, part_id=self.sub),
                    self.o,
                )
                if self.split_heads or self.sub == 0:
                    with vf(mode="simd"):
                        for row in range(self.vh):
                            rr.vstore_first(
                                self.stats, row * 8, rr.vload_broadcast(self.m, row)
                            )
                            rr.vstore_first(
                                self.stats, row * 8 + 1, rr.vload_broadcast(self.l, row)
                            )
                        rr.vmem_bar("vst_vld")
                    mem_copy(
                        tile_view(
                            stats.view(self.tokens * self.parts * self.h, 8),
                            (self.vh, 8),
                            (job * 2 + self.sub if self.split_heads else job, 0),
                        ),
                        self.stats,
                    )


class _SplitKvAttentionMerge:
    def __init__(self, heads, tokens, parts, workers, dynamic_shapes=False):
        rows = (
            1
            if dynamic_shapes
            else select_merge_rows(tokens, heads, parts, workers, get_mem_size("ub"))
        )
        self.heads, self.tokens, self.parts, self.rows = (heads, tokens, parts, rows)
        self.stats = Buffer(MemLoc.UB, dtypes.float32, make_layout((parts * rows, 8)))
        self.partial = Buffer(MemLoc.UB, dtypes.float32, make_layout((parts * rows, D)))
        self.coeff = Buffer(MemLoc.UB, dtypes.float32, make_layout((rows, parts)))
        self.out = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((rows, D)))

    @jit
    def run(self, partial, stats, out, vec):
        groups = self.heads // self.rows
        token, head = (vec // groups, vec % groups * self.rows)
        total = self.tokens * self.parts * self.heads
        for part in range(self.parts):
            row = (token * self.parts + part) * self.heads + head
            mem_copy(
                tile_view(self.stats, (self.rows, 8), (part, 0)),
                tile_view(stats.view(total, 8), (self.rows, 8), (row // self.rows, 0)),
            )
            mem_copy(
                tile_view(self.partial, (self.rows, D), (part, 0)),
                tile_view(
                    partial.view(total, D), (self.rows, D), (row // self.rows, 0)
                ),
            )
        vec_sync_all()
        with vf(mode="simd"):
            f = rr.full_mask()
            for row in range(self.rows):
                mx = rr.vload_broadcast(self.stats, row * 8)
                for part in range(self.parts):
                    mx = rr.vmax(
                        mx,
                        rr.vload_broadcast(self.stats, (part * self.rows + row) * 8),
                        mask=f,
                    )
                denom = rr.vdups(0.0, dtypes.float32, mask=f)
                for part in range(self.parts):
                    off = (part * self.rows + row) * 8
                    c = rr.vexp_sub(rr.vload_broadcast(self.stats, off), mx, mask=f)
                    denom = rr.vmadd(
                        c, rr.vload_broadcast(self.stats, off + 1), denom, mask=f
                    )
                    rr.vstore_first(self.coeff, row * self.parts + part, c)
                denom = rr.vmax(denom, rr.vdups(1.0, dtypes.float32), mask=f)
                inv_denom = rr.vdiv(rr.vdups(1.0, dtypes.float32), denom, mask=f)
                rr.vmem_bar("vst_vld")
                for col in range(0, D, 64):
                    acc = rr.vdups(0.0, dtypes.float32, mask=f)
                    for part in range(self.parts):
                        acc = rr.vmadd(
                            rr.vload(self.partial, (part * self.rows + row) * D + col),
                            rr.vload_broadcast(self.coeff, row * self.parts + part),
                            acc,
                            mask=f,
                        )
                    val = rr.vcast(
                        rr.vmul(acc, inv_denom, mask=f),
                        dtypes.bfloat16,
                        mask=f,
                        reg_layout=RegLayout.ZERO,
                    )
                    rr.vstore_pack(
                        self.out,
                        row * D + col,
                        val,
                        f,
                        pack_mode=rr.PackMode.B32_TO_B16,
                    )
                rr.vmem_bar("vst_vld")
        mem_copy(
            tile_view(
                out.view(self.tokens * self.heads, D),
                (self.rows, D),
                ((token * self.heads + head) // self.rows, 0),
            ),
            self.out,
        )
