# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# fmt: off

"""Mainline MLA tile pipeline after the Mega MLA prologue.

Matmul, online softmax/PV and delay scheduling follow master0ffe1fe.
The adapter preserves Mega MLA physical-index/-1 semantics and pre-scaled Q.
Whole queries stay on one AIC pair; no FD metadata or expanded-KV GM staging.
"""

from types import SimpleNamespace
import cannbotdsl
from cannbotdsl import dtypes, MemLoc, is_aic, CArray, datastruct, make_layout
from cannbotdsl.ring_buffer import RingBuffer
from cannbotdsl.buffer import Buffer
from cannbotdsl import from_tensor as reinterpret
from cannbotdsl.tensor import tile_slice
from cannbotdsl.lang.constexpr import const_expr, range_constexpr
from cannbotdsl.lang.jit import jit
from cannbotdsl.lang.vf import vf
from cannbotdsl.ops import reg as rr
from cannbotdsl.ops.arch import get_subblock_id, get_block_idx
from cannbotdsl.ops.matmul import matmul
from cannbotdsl.ops.cube import set_mmad_direction
from cannbotdsl.ops.memcpy import mem_copy, copy_options
from cannbotdsl.ops.sync import vec_sync_all

if __package__:
    from .squeeze_store import squeeze_begin, squeeze_store
else:
    from squeeze_store import squeeze_begin, squeeze_store


_NZ_ROW = 16

_NZ_PAD_ROWS = 17

_NZ_CHUNK = _NZ_PAD_ROWS * _NZ_ROW


D = 512  # Logical head dimension: nope[448] followed by rope[64].


TILE_N = 128  # KV tokens per S2 task.

KV_ROW_BYTES_ORI = 544

KV_ROW_BYTES_CMP = 320


ROW_BF16_ORI = KV_ROW_BYTES_ORI // 2  # ORI row width in BF16 elements.

SCALE_BF16_OFF_ORI = 256  # ORI scale offset in BF16 elements.

SCALE_BF16_OFF_CMP = 128  # CMP scale offset in BF16 elements.


_ROW_BF16 = ROW_BF16_ORI  # Both input pools use the ORI 544-byte UB row stride.

_SCALE_BF16_OFF = SCALE_BF16_OFF_ORI  # ORI scale offset in the shared input layout.

_VL = 128  # BF16 vector width for dequantization.

_TILE_ROWS = 16  # Rows per dequantization subtile and per NZ face.


TILE = 64


_KV_RING = 3  # KV slots shared by QK and PV.


_KV_NUM_PER_LOOP = 128

_TILE_SIZE = 64

_COMBINE_DIM = _ROW_BF16 * 2


_DMA_SOURCE_STRIDE_MAX_BYTES = (1 << 39) - 1


def _i64(gm, *idx):
    raw = gm[idx] if len(idx) > 1 else gm[idx[0]]
    # Extend int32 GM indices to int64 before physical-address multiplication.
    return dtypes.int64(raw)


class Matmul:
    """Load Q/KV into L1, compute QK and PV, and send results through FIXPIPE.

    Q uses two full-head 384-column slots and one shared 128-column tail.
    Lower/upper KV each use three [64,512] slots, live through QK and PV.
    C1/C2 share four L0A and four L0B slots. QK has one [64,128]
    accumulator; PV reuses two or four [64,64] accumulators across eight columns.
    """

    def __init__(self, tile_cube_m, tile_vec_m, tile_n, pv_count=4):
        self.tile_cube_m = tile_cube_m
        self.tile_vec_m = tile_vec_m
        self.tile_n = tile_n
        self.tile_d = D
        self.padded_m = (tile_cube_m + _NZ_ROW - 1) // _NZ_ROW * _NZ_ROW

        self.q_l1 = [
            Buffer(
                MemLoc.L1,
                dtypes.bfloat16,
                make_layout((tile_cube_m, width)),
                data_format="nz",
            )
            for width in (384, 384, 128)
        ]
        self.kv_channels = [
            RingBuffer(
                MemLoc.L1,
                dtypes.bfloat16,
                make_layout((tile_n // 2 * D,)),
                data_format="nd",
                depth=_KV_RING,
            )
        ]
        self.p_l1 = RingBuffer(
            MemLoc.L1, dtypes.bfloat16, make_layout((self.padded_m, tile_n)), depth=1
        )
        self.kv_channels.append(
            RingBuffer(
                MemLoc.L1,
                dtypes.bfloat16,
                make_layout((tile_n // 2 * D,)),
                data_format="nd",
                depth=_KV_RING,
            )
        )
        self.l0a = RingBuffer(
            MemLoc.L0A,
            dtypes.bfloat16,
            make_layout((tile_cube_m, 128)),
            depth=4,
            data_format="nz",
            physical_layout=make_layout(
                (8, self.padded_m // 16, 16, 16),
                stride=(self.padded_m * 16, 256, 16, 1),
            ),
        )
        self.l0b = [
            Buffer(
                MemLoc.L0B,
                dtype=dtypes.bfloat16,
                data_format="nz",
                layout=make_layout((tile_n, 64)),
                physical_layout=make_layout(
                    (4, tile_n // 16, 16, 16), stride=(tile_n * 16, 256, 16, 1)
                ),
            )
            for _ in range(4)
        ]
        # Independent PV column accumulators overlap MMAD and FIXPIPE after
        # paired gather removes the vector-side bottleneck.
        pv_slots = [
            Buffer(MemLoc.L0C, dtypes.float32, make_layout((tile_cube_m, TILE)))
            for _ in range(pv_count)
        ]
        self.l0c_pv = [pv_slots[col % pv_count] for col in range(8)]
        self.l0c_qk = Buffer(
            MemLoc.L0C, dtypes.float32, make_layout((tile_cube_m, tile_n))
        )

    @jit
    def load_q_wide(self, q_tile_gm, job, load_d_tail):
        q = q_tile_gm.view(self.tile_cube_m, self.tile_d)
        target = self.q_l1[0]
        start, width = 0, 384
        if const_expr(load_d_tail):
            target = self.q_l1[2]
            start, width = 384, 128
        elif job % 2 != 0:
            target = self.q_l1[1]
        mem_copy(
            target,
            q[0:self.tile_cube_m, start:start + width],
            copy_options(l2_cache_ctl=4),
        )

    @jit
    def bmm1_fanout_q(self, job, kv_lower_rows_l1, kv_upper_rows_l1):
        set_mmad_direction("n")
        q = self.q_l1[0]
        for col in range_constexpr(8):
            a_raw = self.l0a.next_write()
            a_slot = reinterpret(
                a_raw, layout=make_layout((self.tile_cube_m, 64)), data_format="nz"
            )
            if const_expr(col < 6):
                q_col = col
                if job % 2 == 0:
                    q = self.q_l1[0]
                else:
                    q = self.q_l1[1]
            else:
                q = self.q_l1[2]
                q_col = col - 6
            mem_copy(
                a_slot,
                tile_slice(q, (self.tile_cube_m, 64), (0, q_col)),
            )
            b_slot = reinterpret(
                self.l0b[col % 4],
                layout=make_layout((self.tile_n, 64)),
                data_format="nz",
            )
            mem_copy(
                tile_slice(b_slot, (self.tile_n // 2, 64), (0, 0)),
                tile_slice(
                    reinterpret(
                        kv_lower_rows_l1,
                        layout=make_layout((self.tile_n // 2, D)),
                        data_format="nz",
                    ),
                    (self.tile_n // 2, 64),
                    (0, col),
                ),
            )
            mem_copy(
                tile_slice(b_slot, (self.tile_n // 2, 64), (1, 0)),
                tile_slice(
                    reinterpret(
                        kv_upper_rows_l1,
                        layout=make_layout((self.tile_n // 2, D)),
                        data_format="nz",
                    ),
                    (self.tile_n // 2, 64),
                    (0, col),
                ),
            )
            matmul(
                self.l0c_qk,
                a_slot,
                b_slot,
                init=(col == 0),
                unit_flag=3 if col == 7 else 2,
            )

    def store_s(self, buf_score):
        mem_copy(
            buf_score, self.l0c_qk.partition(dim=0), options=copy_options(unit_flag=3)
        )

    @jit
    def compute_pv_fanout(
        self, p_l1, results, kv_lower_rows_l1, kv_upper_rows_l1, is_first
    ):
        set_mmad_direction("n")
        a_slot = self.l0a.next_write()
        for col in range_constexpr(8):
            b_slot = reinterpret(
                self.l0b[col % 4],
                layout=make_layout((64, self.tile_n)),
                data_format="nz",
            )
            mem_copy(
                reinterpret(
                    b_slot,
                    layout=make_layout((64, self.tile_n // 2)),
                    offset=0,
                    data_format="nz",
                ),
                tile_slice(
                    reinterpret(
                        kv_lower_rows_l1,
                        layout=make_layout((self.tile_n // 2, D)),
                        data_format="nz",
                    ),
                    (self.tile_n // 2, 64),
                    (0, col),
                ).permute(1, 0),
            )
            mem_copy(
                reinterpret(
                    b_slot,
                    layout=make_layout((64, self.tile_n // 2)),
                    offset=64 * (self.tile_n // 2) * 2,
                    data_format="nz",
                ),
                tile_slice(
                    reinterpret(
                        kv_upper_rows_l1,
                        layout=make_layout((self.tile_n // 2, D)),
                        data_format="nz",
                    ),
                    (self.tile_n // 2, 64),
                    (0, col),
                ).permute(1, 0),
            )
            if const_expr(col == 0):
                mem_copy(
                    a_slot,
                    tile_slice(p_l1, (self.tile_cube_m, self.tile_n), (0, 0)),
                )
            matmul(self.l0c_pv[col], a_slot, b_slot, init=True, unit_flag=0)
            acc_target, pv_target = results[(col // 4) * 2], results[(col // 4) * 2 + 1]
            if is_first == 1:
                mem_copy(
                    tile_slice(acc_target, (self.tile_vec_m, 64), (0, col % 4)),
                    self.l0c_pv[col].partition(dim=0),
                    options=copy_options(unit_flag=0),
                )
            else:
                mem_copy(
                    tile_slice(pv_target, (self.tile_vec_m, 64), (0, col % 4)),
                    self.l0c_pv[col].partition(dim=0),
                    options=copy_options(unit_flag=0),
                )


class Vector:
    def __init__(
        self, tile_vec_m, tile_n, tile_d, subblock_idx, sinks_span, packed_output=False
    ):
        self.sinks_span = sinks_span
        self.tile_vec_m = tile_vec_m
        self.tile_n = tile_n
        self.tile_d = tile_d
        self.subblock_idx = subblock_idx
        self.packed_output = packed_output

        # Double-buffer max/sum by query and exp by task tick.
        state_rows = max(tile_vec_m, 32)
        self.sm_max_tb = [
            Buffer(MemLoc.UB, dtypes.float32, make_layout((state_rows, 2)))
            for _ in range(2)
        ]
        self.sm_sum_tb = [
            Buffer(MemLoc.UB, dtypes.float32, make_layout((state_rows, 2)))
            for _ in range(2)
        ]
        self.sm_exp_tb = [
            Buffer(MemLoc.UB, dtypes.float32, make_layout((state_rows, 2)))
            for _ in range(2)
        ]

        # Main-loop output views are bound independently for each 256-column half.

        self.sinks_ub = Buffer(
            MemLoc.UB,
            dtypes.float32,
            make_layout((1, 64 if tile_vec_m < 32 else self.sinks_span)),
        )

    def bind_result(self, results):
        self.result_views = results
        # Each FP32 partial row has 1024 bytes. Lower-half BF16 packing uses
        # its first 512 bytes; after that update, the upper-half output may
        # fill the released gap. The two halves then form contiguous heads.
        self.out_halves = [
            reinterpret(
                results[1] if self.packed_output else results[half * 2 + 1],
                dtypes.bfloat16,
                layout=make_layout((self.tile_vec_m, 256), stride=(512, 1)),
                offset=half * 512 if self.packed_output else 0,
            )
            for half in range(2)
        ]

    @jit
    def softmax_rest_full(
        self,
        job,
        tile,
        scale,
        first,
        all_valid,
        buf_score,
        buf_p,
        valid_tile_kv_rows,
        has_sink,
        invalid_indices,
    ):
        sm_max = self.sm_max_tb[job % 2]
        sm_sum = self.sm_sum_tb[job % 2]
        sm_exp = self.sm_exp_tb[tile % 2]
        # VF softmax: reduce QK scores, update online state and pack BF16 P in NZ order.
        with vf(mode="simd"):
            mask = rr.full_mask(elem_bits=32)
            mask16 = rr.full_mask(elem_bits=16)
            # Keep two FP32 copies per head for the interleaved online softmax state.
            two_lanes, _ = rr.update_mask(2, elem_bits=32)
            softmax_state_offset = 0
            if const_expr(first and has_sink):
                sink = rr.vload(self.sinks_ub)
                neg_inf = rr.veqs(
                    rr.vreinterpret(sink, dtypes.uint32), 0xFF800000, mask=mask
                )
                pos_inf = rr.veqs(
                    rr.vreinterpret(sink, dtypes.uint32), 0x7F800000, mask=mask
                )
                unscaled_sink_reg = rr.vmuls(sink, 1.0 / scale, mask=mask)
                unscaled_sink_reg = rr.vdups(
                    (-3.4028234663852886e38),
                    dtypes.float32,
                    mask=neg_inf,
                    mode="merging",
                    merge=unscaled_sink_reg,
                )
                unscaled_sink_reg = rr.vdups(
                    -(-3.4028234663852886e38),
                    dtypes.float32,
                    mask=pos_inf,
                    mode="merging",
                    merge=unscaled_sink_reg,
                )
                replicated, unused = rr.vinterleave(
                    unscaled_sink_reg, unscaled_sink_reg
                )
                rr.vstore(sm_max, softmax_state_offset, replicated, mask)
                initial_sum = rr.vdups(1.0, dtypes.float32)
                initial_sum = rr.vdups(
                    0.0, dtypes.float32, mask=neg_inf, mode="merging", merge=initial_sum
                )
                replicated, unused = rr.vinterleave(initial_sum, initial_sum)
                rr.vstore(sm_sum, softmax_state_offset, replicated, mask)
                # Order these state stores before the following state loads.
                rr.vmem_bar("vst_vld")
            if const_expr(not first or has_sink):
                old_max = rr.vload(sm_max, softmax_state_offset)
                rr.vmem_bar("vld_vst")
                old_sum = rr.vload(sm_sum, softmax_state_offset)
                old_max = rr.vmuls(old_max, scale, mask=mask)

            neg_inf_reg = rr.vreinterpret(
                rr.vdups(0xFF800000, dtypes.uint32), dtypes.float32
            )
            if const_expr(not all_valid):
                even_index_reg = rr.vmuls(rr.varange(0, dtypes.int32), 2, mask=mask)
                odd_index_reg = rr.vadds(even_index_reg, 1, mask=mask)
                invalid_even = rr.vges(
                    even_index_reg, dtypes.int32(valid_tile_kv_rows), mask=mask
                )
                invalid_odd = rr.vges(
                    odd_index_reg, dtypes.int32(valid_tile_kv_rows), mask=mask
                )
            if const_expr(invalid_indices is not None):
                index_even, index_odd = rr.vload_deinterleave(invalid_indices, 0)
                holes_even = rr.vlts(index_even, 0, mask=mask)
                holes_odd = rr.vlts(index_odd, 0, mask=mask)
            max_cursor = squeeze_begin(sm_max)
            # Explicit int32 loop values select the VF scalar ABI.
            for query_head_row in cannbotdsl.range(
                dtypes.int32(0),
                dtypes.int32(self.tile_vec_m),
                dtypes.int32(1),
                unroll=1,
            ):
                score_even_reg, score_odd_reg = rr.vload_deinterleave(
                    buf_score, query_head_row * TILE_N
                )
                if const_expr(invalid_indices is not None):
                    score_even_reg = rr.vselect(
                        neg_inf_reg, score_even_reg, cond_mask=holes_even
                    )
                    score_odd_reg = rr.vselect(
                        neg_inf_reg, score_odd_reg, cond_mask=holes_odd
                    )
                if const_expr(not all_valid):
                    score_even_reg = rr.vselect(
                        neg_inf_reg, score_even_reg, cond_mask=invalid_even
                    )
                    score_odd_reg = rr.vselect(
                        neg_inf_reg, score_odd_reg, cond_mask=invalid_odd
                    )
                row_max_reg = rr.vmax(
                    rr.vreduce_max(score_even_reg, mask=mask),
                    rr.vreduce_max(score_odd_reg, mask=mask),
                    mask=mask,
                )
                row_max_reg = rr.vdup(row_max_reg, mask=mask)
                if const_expr(first and not has_sink):
                    prior_max_reg = rr.vdups((-3.4028234663852886e38), dtypes.float32)
                else:
                    prior_max_reg = rr.vload_broadcast(
                        sm_max, softmax_state_offset + 2 * query_head_row
                    )
                row_max_reg = rr.vmax(row_max_reg, prior_max_reg, mask=mask)
                squeeze_store(
                    sm_max, softmax_state_offset, row_max_reg, max_cursor, mask=two_lanes
                )
            rr.vsqueeze_and_storeunalign_finalize(
                sm_max, softmax_state_offset, max_cursor
            )
            rr.vmem_bar("vst_vld")
            if const_expr(not first or has_sink):
                row_max_reg = rr.vmuls(
                    rr.vload(sm_max, softmax_state_offset),
                    scale,
                    mask=mask,
                )
                rescale_factor_reg = rr.vexp_sub(old_max, row_max_reg, mask=mask)
                rr.vstore(
                    sm_exp,
                    0,
                    rescale_factor_reg,
                    mask,
                )
            sum_cursor = squeeze_begin(sm_sum)
            for query_head_row in cannbotdsl.range(
                dtypes.int32(0),
                dtypes.int32(self.tile_vec_m),
                dtypes.int32(1),
                unroll=1,
            ):
                score_even_reg, score_odd_reg = rr.vload_deinterleave(
                    buf_score, query_head_row * TILE_N
                )
                if const_expr(invalid_indices is not None):
                    score_even_reg = rr.vselect(
                        neg_inf_reg, score_even_reg, cond_mask=holes_even
                    )
                    score_odd_reg = rr.vselect(
                        neg_inf_reg, score_odd_reg, cond_mask=holes_odd
                    )
                if const_expr(not all_valid):
                    score_even_reg = rr.vselect(
                        neg_inf_reg, score_even_reg, cond_mask=invalid_even
                    )
                    score_odd_reg = rr.vselect(
                        neg_inf_reg, score_odd_reg, cond_mask=invalid_odd
                    )
                row_max_reg = rr.vmuls(
                    rr.vload_broadcast(
                        sm_max, softmax_state_offset + 2 * query_head_row
                    ),
                    scale,
                    mask=mask,
                )
                exp_even_reg = rr.vexp_sub(
                    rr.vmuls(score_even_reg, scale, mask=mask), row_max_reg, mask=mask
                )
                exp_odd_reg = rr.vexp_sub(
                    rr.vmuls(score_odd_reg, scale, mask=mask), row_max_reg, mask=mask
                )
                row_sum_reg = rr.vadd(
                    rr.vreduce_sum(exp_even_reg, mask=mask),
                    rr.vreduce_sum(exp_odd_reg, mask=mask),
                    mask=mask,
                )
                row_sum_reg = rr.vdup(row_sum_reg, mask=mask)
                squeeze_store(
                    sm_sum, softmax_state_offset, row_sum_reg, sum_cursor, mask=two_lanes
                )
                p_even_reg = rr.vcast(
                    exp_even_reg,
                    dtypes.bfloat16,
                    mask=mask,
                    rounding="rn",
                    reg_layout=rr.RegLayout.ZERO,
                )
                p_odd_reg = rr.vcast(
                    exp_odd_reg,
                    dtypes.bfloat16,
                    mask=mask,
                    rounding="rn",
                    reg_layout=rr.RegLayout.ONE,
                )
                packed_p_reg = rr.vadd(p_even_reg, p_odd_reg, mask=mask16)
                rr.vstore_strided(
                    buf_p,
                    query_head_row * _NZ_ROW,
                    packed_p_reg,
                    mask16,
                    block_stride=self.tile_vec_m + 1,
                    repeat_stride=0,
                )
            rr.vsqueeze_and_storeunalign_finalize(
                sm_sum, softmax_state_offset, sum_cursor
            )
            if const_expr(not first or has_sink):
                rr.vmem_bar("vst_vld")
                row_sum_reg = rr.vmadd(
                    old_sum,
                    rescale_factor_reg,
                    rr.vload(sm_sum, softmax_state_offset),
                    mask=mask,
                )
                rr.vstore(sm_sum, softmax_state_offset, row_sum_reg, mask)

    @jit
    def finalize_softmax_state(self, sum_idx: int):
        # Compact the duplicated denominator for the final output normalization.
        sm_sum = self.sm_sum_tb[sum_idx]
        with vf(mode="simd"):
            mask, _ = rr.update_mask(self.tile_vec_m, elem_bits=32)
            total = rr.vload(sm_sum, 0)
            total, unused = rr.vdeinterleave(total, total)
            rr.vstore(sm_sum, 0, total, mask)
            rr.vmem_bar("vst_vld")

    @jit
    def update_o(
        self, half, first, last, exp_idx: int, sum_idx: int, pack_output=False
    ):
        sm_exp = self.sm_exp_tb[exp_idx]
        sm_sum = self.sm_sum_tb[sum_idx]
        accumulator = self.result_views[half * 2]
        partial = self.result_views[half * 2 + 1]
        out = self.out_halves[half]
        with vf(mode="simd"):
            mask = rr.full_mask(elem_bits=32)
            for row in range(self.tile_vec_m):
                alpha = rr.vdups(1.0, dtypes.float32)
                denorm = rr.vdups(1.0, dtypes.float32)
                if const_expr(not first):
                    alpha = rr.vload_broadcast(sm_exp, row * 2)
                if const_expr(last):
                    denorm = rr.vdiv(
                        rr.vdups(1.0, dtypes.float32),
                        rr.vmax(
                            rr.vload_broadcast(sm_sum, row),
                            rr.vdups(1.0, dtypes.float32),
                            mask=mask,
                        ),
                        mask=mask,
                    )
                for col in range_constexpr(4):
                    offset = row * 256 + col * 64
                    if const_expr(first):
                        value = rr.vload(accumulator, offset)
                    else:
                        value = rr.vload(partial, offset)
                        old = rr.vmul(rr.vload(accumulator, offset), alpha, mask=mask)
                        value = rr.vadd(old, value, mask=mask)
                    if const_expr(last):
                        value = rr.vmul(value, denorm, mask=mask)
                    if const_expr(pack_output):
                        packed = rr.vcast(
                            value, dtypes.bfloat16, mask=mask, rounding="rn"
                        )
                        rr.vstore_pack(
                            out,
                            row * 512 + col * 64,
                            packed,
                            mask,
                            pack_mode=rr.PackMode.B32_TO_B16,
                        )
                    else:
                        rr.vstore(accumulator, offset, value, mask)

    def finalize_o(self, o_tile_gm, half):
        # Copy each completed half immediately. The output RingBuffer owns the
        # V-to-MTE3 dependency and protects this alias from the next PV write.
        heads = tile_slice(
            o_tile_gm, (self.tile_vec_m, self.tile_d), (self.subblock_idx, 0)
        )
        mem_copy(
            tile_slice(heads, (self.tile_vec_m, 256), (0, half)),
            self.out_halves[half],
            options=copy_options(l2_cache_ctl=4),
        )


@datastruct
class PipelineRingState:
    clock: CArray[dtypes.int64, 1]
    metadata: CArray[dtypes.int64, 64]


class SlotMajorDelayLineGroup:
    def __init__(self):
        self.state = PipelineRingState(clock=[0], metadata=[0] * 64)
        self.fields = ("m", "n", "t", "last", "first", "sum_slot", "valid", "ori_tiles")

    def push(self, **kwargs):
        metadata_slot_offset = self.state.clock[0] % 8 * 8
        for i, field in enumerate(self.fields):
            self.state.metadata[metadata_slot_offset + i] = dtypes.int64(kwargs[field])

    def tap(self, lag):
        metadata_slot_offset = (self.state.clock[0] + 8 - lag) % 8 * 8
        return SimpleNamespace(
            **{
                field: self.state.metadata[metadata_slot_offset + i]
                for i, field in enumerate(self.fields)
            }
        )

    def advance(self):
        self.state.clock[0] = (self.state.clock[0] + 1) % 8


class MqsmlaKernel:
    def __init__(
        self,
        tile_cube_m,
        tile_vec_m,
        tile_n,
        has_cmp=False,
        pv_count=4,
        packed_output=False,
        separate_pv_waits=False,
    ):
        self.tile_cube_m = tile_cube_m
        self.tile_vec_m = tile_vec_m
        self.tile_n = tile_n
        self.tile_d = D
        self.has_cmp = has_cmp
        self.separate_pv_waits = separate_pv_waits
        self.packed_output = packed_output
        # Cross-core chains: QK (AIC to AIV, depth 1), P (AIV to AIC, depth 1),
        # and PV (AIC to AIV, depth 1). UB shapes cover one AIV; P covers both halves.

        self.block_idx = get_block_idx()
        self.subblock_idx = get_subblock_id()

        self.sinks_span = tile_vec_m

        self.matmul = Matmul(tile_cube_m, tile_vec_m, tile_n, pv_count)
        self.p_l1 = self.matmul.p_l1

    @staticmethod
    def _scale_idx(grp_lane, base: int, m16):
        # Scale gather uses uint16 indices, so its arithmetic requires a 16-bit mask.
        return rr.vadd(grp_lane, rr.vdups(base, dtypes.uint16), mask=m16)

    @jit
    def _setup_main_ub(self):
        # Allocate only after address-prepass storage is dead. L1/L0 and their
        # cross-core protocols remain live across rewind; do not reset IDs.
        tile_vec_m, tile_n = self.tile_vec_m, self.tile_n
        # 两个 256 列半区分别交接，每个 channel 的前/后 32 行为累加区/部分结果。
        self.result_channels = [
            RingBuffer(
                MemLoc.UB,
                dtypes.float32,
                make_layout((2 * tile_vec_m, 256)),
                depth=1,
                data_format="nd",
            )
            for half in range(2)
        ]
        self.qk_ub = RingBuffer(
            MemLoc.UB,
            dtypes.float32,
            make_layout((tile_vec_m, tile_n)),
            depth=1,
            data_format="nd",
        )
        self.p_out = Buffer(
            MemLoc.UB, dtypes.bfloat16, make_layout(((tile_vec_m + 1) * tile_n,))
        )
        self.vector = Vector(
            tile_vec_m,
            tile_n,
            self.tile_d,
            self.subblock_idx,
            sinks_span=self.sinks_span,
            packed_output=self.packed_output,
        )

        if const_expr(tile_vec_m < 32):
            with vf(mode="simd"):
                mask = rr.full_mask(elem_bits=32)
                zero = rr.vdups(0.0, dtypes.float32, mask=mask)
                rr.vstore(self.vector.sinks_ub, 0, zero, mask)
        mem_copy(
            self.vector.sinks_ub[0:1, 0:self.sinks_span],
            tile_slice(self._sinks, (1, self.sinks_span), (0, self.subblock_idx)),
        )

        # The existing scalar PA path accepts runtime page sizes and does not
        # allocate an on-chip buffer proportional to the block-table capacity.
        ch_rows = _TILE_ROWS
        # gather 领先反量化一拍；先填当前 lower 两槽，再消费上一拍 lower，最多六槽在途。
        self.ch_batch_bytes = RingBuffer(
            MemLoc.UB, dtypes.uint8, make_layout((2 * ch_rows, _COMBINE_DIM)), depth=3
        )
        # DMA and VF share one byte RingBuffer; interpret scale bits in registers.
        # Do not create a second typed RingBuffer for the same slot.
        self._v0_out = RingBuffer(
            MemLoc.UB,
            dtypes.bfloat16,
            make_layout((D // 16, _NZ_PAD_ROWS, 16)),
            depth=2,
        )

    def _m_idx(self, m_seq: int):
        # Map the local query index with the preloaded metadata start.
        return self._m_start + m_seq

    def _cmp_tiles_rt(self, m_idx: int):
        w = self._csa_valid_w(m_idx)
        return (w + self.tile_n - 1) // self.tile_n

    @jit
    def _ori_valid_w(self, m_idx: int):
        # Prefix lengths are already represented by normalized negative indices.
        # Runtime Int64 keeps the pipelined tile predicates in the scalar ABI.
        return dtypes.int64(self._ori_idx.shape[1])

    @jit
    def _cmp_topk_len(self, m_idx: int):
        return dtypes.int64(self._cmp_idx.shape[1])

    def _ori_tiles_rt(self, m_idx: int):
        w = self._ori_valid_w(m_idx)
        return (w + self.tile_n - 1) // self.tile_n

    def _n_end_rt(self, m_idx: int):
        # Runtime query tile count: ORI tiles plus CMP tiles.
        ori_tiles = self._ori_tiles_rt(m_idx)
        if const_expr(not self.has_cmp):
            return ori_tiles
        return ori_tiles + self._cmp_tiles_rt(m_idx)

    @jit
    def _actual_n(self, m_idx: int, n):
        # Return the selected pool tile width for exponent and P masks.
        # The unselected conditional width does not describe an actual task.
        ori_w = self._ori_width(m_idx, n)
        if const_expr(not self.has_cmp):
            return ori_w
        ori_tiles = self._ori_tiles_rt(m_idx)
        cmp_tile_index = n - ori_tiles
        cmp_w = self._cmp_valid(m_idx, cmp_tile_index)
        return cmp_w if n >= ori_tiles else ori_w

    @jit
    def _ori_width(self, m_idx: int, n):
        w = self._ori_valid_w(m_idx)
        return min(self.tile_n, w - n * self.tile_n)

    def _csa_valid_w(self, m_idx: int):
        return self._cmp_topk_len(m_idx)

    @jit
    def _cmp_valid(self, m_idx: int, c):
        return min(self.tile_n, self._csa_valid_w(m_idx) - c * self.tile_n)

    @jit
    def _antiquant_vf_fp8_g32(self, kv_fp8, out):
        # ORI byte order is nope[448], rope[64], then 16 BF16 scales.
        # Dequantize four 128-value chunks through FP32 to BF16 and compact even lanes.
        # Each chunk uses four group-32 scales and writes matching NZ columns.
        subtile_rows = _TILE_ROWS
        scale_view = reinterpret(
            kv_fp8,
            layout=make_layout((_TILE_ROWS, _ROW_BF16)),
            dtype=dtypes.bfloat16,
            data_format="nd",
        )
        with vf(mode="simd"):
            m32, _ = rr.update_mask(_TILE_SIZE, elem_bits=32)
            m16, _ = rr.update_mask(_VL, elem_bits=16)
            m8, _ = rr.update_mask(256, elem_bits=8)
            row_bf16, row_fp8 = _ROW_BF16, _COMBINE_DIM

            # 每个 token 只读取一次 inline scale，四个 D chunk 复用寄存器。
            for i in range(subtile_rows):
                scale_a = rr.vreinterpret_lanes(
                    rr.vload_broadcast(
                        scale_view,
                        _SCALE_BF16_OFF + i * row_bf16,
                        mode="elem2datablock",
                    ),
                    dtypes.bfloat16,
                )
                scale_b = rr.vreinterpret_lanes(
                    rr.vload_broadcast(
                        scale_view,
                        _SCALE_BF16_OFF + i * row_bf16 + 8,
                        mode="elem2datablock",
                    ),
                    dtypes.bfloat16,
                )
                s0, s1 = rr.vinterleave(scale_a, scale_a)
                s2, s3 = rr.vinterleave(scale_b, scale_b)
                scale_vectors = (s0, s1, s2, s3)
                for j in tuple(range(D // _KV_NUM_PER_LOOP)):
                    src_j = j * _KV_NUM_PER_LOOP
                    dst_j = src_j
                    s = i * row_fp8 + src_j
                    unpacked = rr.vload_unpack(kv_fp8, s, unpack_mode="b8_to_b16")
                    fp8 = rr.vreinterpret_lanes(unpacked, dtypes.float8_e4m3fn)
                    even = rr.vcast(
                        fp8, dtypes.float32, mask=m8, reg_layout=rr.RegLayout.ZERO
                    )
                    odd = rr.vcast(
                        fp8, dtypes.float32, mask=m8, reg_layout=rr.RegLayout.TWO
                    )
                    # 有限 FP8 精确扩展到 FP32 后低16位为零；合并相邻 BF16。
                    even_bits = rr.vshr(
                        rr.vreinterpret_lanes(even, dtypes.uint32), 16, mask=m32
                    )
                    packed_bits = rr.vbitwise_or(
                        even_bits,
                        rr.vbitwise_and(
                            rr.vreinterpret_lanes(odd, dtypes.uint32),
                            rr.vdups(0xFFFF0000, dtypes.uint32),
                            mask=m32,
                        ),
                        mask=m32,
                    )
                    raw = rr.vreinterpret_lanes(packed_bits, dtypes.bfloat16)
                    svec = scale_vectors[j]
                    packed = rr.vmul(raw, svec, mask=m16)
                    self._v0_store(out, i, dst_j, packed, m16)

    @jit
    def _antiquant_vf_fp4_g16(self, kv_fp8, out):
        # CMP layout: 224 nope bytes, 32 rope bytes, and 64 scale bytes.
        # UNPACK4 + packed FP4 reinterpret + quarter-0 cast.
        # Packed FP4 consumes an 8-bit mask; each byte expands to two BF16 values.
        # Scales follow groups of 16 features, and _v0_store writes NZ17 faces.
        subtile_rows = _TILE_ROWS
        scale_view = reinterpret(
            kv_fp8,
            layout=make_layout((_TILE_ROWS, _ROW_BF16)),
            dtype=dtypes.bfloat16,
            data_format="nd",
        )
        with vf(mode="simd"):
            m16, _ = rr.update_mask(_VL, elem_bits=16)
            row_fp8 = _COMBINE_DIM
            scale_off = SCALE_BF16_OFF_CMP

            # Gather each FP4 group scale from the byte buffer and interpret it as BF16.
            fm = rr.full_mask()
            fm.elem_bits = 8
            for i in range(subtile_rows):
                for p in tuple(range(D // _KV_NUM_PER_LOOP)):
                    src_p = p * _TILE_SIZE
                    dst_p = p * _KV_NUM_PER_LOOP
                    u = rr.vload_unpack(
                        kv_fp8, src_p + i * row_fp8, unpack_mode=rr.UnpackMode.UNPACK4
                    )
                    f4 = rr.vreinterpret_lanes(u, dtypes.fp4x2_e2m1)
                    vals = rr.vcast(
                        f4, dtypes.bfloat16, mask=fm, reg_layout=rr.RegLayout.ZERO
                    )
                    scales = rr.vreinterpret_lanes(
                        rr.vload_broadcast(
                            scale_view,
                            scale_off + i * _ROW_BF16 + 8 * p,
                            mode="elem2datablock",
                        ),
                        dtypes.bfloat16,
                    )
                    packed = rr.vmul(vals, scales, mask=m16)
                    self._v0_store(out, i, dst_p, packed, m16)

    def _v0_store(self, out, i, col, val, mask):
        # i is the token row and col the D column; offsets use BF16 elements.
        # NZ17 address = (col//16)*(17*16) + i*16 + col%16.
        # Each 16-column store advances by 17 blocks of 32 bytes; row 17 is padding.
        rr.vstore_strided(
            out,
            (col // 16) * _NZ_CHUNK + i * _NZ_ROW,
            val,
            mask,
            block_stride=_NZ_PAD_ROWS,
            repeat_stride=0,
        )

    @jit
    def antiquant_copy_batch(
        self, raw_half, half, kv_lower_rows_l1, kv_upper_rows_l1, is_cmp=False
    ):
        # 消费上一拍 gather 的两个 16-token 槽；VF 写 NZ17，再由 MTE3 发布到 L1。
        subtile_rows = _TILE_ROWS
        for chunk in range_constexpr(2):
            v0_out = self._v0_out.next_write()
            rslot_bytes = tile_slice(raw_half, (_TILE_ROWS, _COMBINE_DIM), (chunk, 0))

            if const_expr(is_cmp):
                self._antiquant_vf_fp4_g16(rslot_bytes, v0_out)
            else:
                self._antiquant_vf_fp8_g32(rslot_bytes, v0_out)
            # NZ17 faces become one regular strided UB-to-L1 copy.
            src = reinterpret(
                v0_out,
                layout=make_layout((D // 16, subtile_rows * 16), stride=(_NZ_CHUNK, 1)),
            )
            lt = self.subblock_idx * 2 + chunk
            if half == 0:
                l1_nd = reinterpret(
                    kv_lower_rows_l1,
                    layout=make_layout((D // 16, self.tile_n // 2 * 16)),
                    data_format="nd",
                )
                dst = tile_slice(l1_nd, (D // 16, subtile_rows * 16), (0, lt))
                mem_copy(dst, src)
            else:
                l1_nd = reinterpret(
                    kv_upper_rows_l1,
                    layout=make_layout((D // 16, self.tile_n // 2 * 16)),
                    data_format="nd",
                )
                dst = tile_slice(l1_nd, (D // 16, subtile_rows * 16), (0, lt))
                mem_copy(dst, src)

    @jit
    def gather_quantized(self, m_seq: int, n, half, actual_n, ori_tiles):
        # 分支外只选一次 32-token 槽，两种格式共享同一生产游标。
        raw_half = self.ch_batch_bytes.next_write()
        m_idx = self._m_idx(m_seq)
        # Only scalar addressing needs a per-tile batch lookup.
        batch = None
        batch = self._batch_of(m_idx)

        if const_expr(not self.has_cmp):
            self.gather_batch(
                raw_half,
                half,
                self._pa_phys,
                self._pa_bt,
                self._pa_bs_rt,
                n * self.tile_n,
                actual_n,
                idx_tab=self._ori_idx,
                idx_row=m_idx,
                batch=batch,
                is_cmp=False,
            )
        else:
            ori_bound = ori_tiles
            if n >= ori_bound:
                cmp_tile_index = n - ori_bound
                self.gather_batch(
                    raw_half,
                    half,
                    self._pa_phys_cmp,
                    self._pa_bt_cmp,
                    self._pa_cmp_bs_rt,
                    cmp_tile_index * self.tile_n,
                    actual_n,
                    idx_tab=self._cmp_idx,
                    idx_row=m_idx,
                    batch=batch,
                    is_cmp=True,
                )
            else:
                self.gather_batch(
                    raw_half,
                    half,
                    self._pa_phys,
                    self._pa_bt,
                    self._pa_bs_rt,
                    n * self.tile_n,
                    actual_n,
                    idx_tab=self._ori_idx,
                    idx_row=m_idx,
                    batch=batch,
                    is_cmp=False,
                )

    @jit
    def stage_antiquant(self, n, ori_tiles, half, kv_lower_rows_l1, kv_upper_rows_l1):
        # 格式来自延迟 task；分支外选槽，保持每半块一次消费。
        raw_half = self.ch_batch_bytes.next_read()
        if const_expr(self.has_cmp):
            if n >= ori_tiles:
                self.antiquant_copy_batch(
                    raw_half, half, kv_lower_rows_l1, kv_upper_rows_l1, True
                )
            else:
                self.antiquant_copy_batch(
                    raw_half, half, kv_lower_rows_l1, kv_upper_rows_l1, False
                )
        else:
            self.antiquant_copy_batch(
                raw_half, half, kv_lower_rows_l1, kv_upper_rows_l1, False
            )

    @jit
    def stage_softmax(
        self,
        tick: int,
        m_seq: int,
        n,
        is_first: int,
        job: int,
        is_last: int,
        score,
        p_l1_write,
        actual_n,
        invalid_indices,
    ):
        if actual_n == self.tile_n:
            if is_first == 1:
                self.vector.softmax_rest_full(
                    job,
                    tick,
                    self._scale,
                    True,
                    True,
                    score,
                    self.p_out,
                    actual_n,
                    True,
                    invalid_indices,
                )
            else:
                self.vector.softmax_rest_full(
                    job,
                    tick,
                    self._scale,
                    False,
                    True,
                    score,
                    self.p_out,
                    actual_n,
                    True,
                    invalid_indices,
                )
        else:
            if is_first == 1:
                self.vector.softmax_rest_full(
                    job,
                    tick,
                    self._scale,
                    True,
                    False,
                    score,
                    self.p_out,
                    actual_n,
                    True,
                    invalid_indices,
                )
            else:
                self.vector.softmax_rest_full(
                    job,
                    tick,
                    self._scale,
                    False,
                    False,
                    score,
                    self.p_out,
                    actual_n,
                    True,
                    invalid_indices,
                )
        source = self.p_out.view(self.tile_n // 16, (self.tile_vec_m + 1) * 16)[
            None, 0:self.tile_vec_m * 16
        ]
        target = tile_slice(
            reinterpret(
                p_l1_write,
                layout=make_layout((self.tile_n // 16, self.matmul.padded_m * 16)),
                data_format="nd",
            ),
            (self.tile_n // 16, self.tile_vec_m * 16),
            (0, self.subblock_idx),
        )
        mem_copy(target, source)
        if is_last == 1:
            self.vector.finalize_softmax_state(job)

    def next_kv(self, write):
        return (
            (
                self.matmul.kv_channels[0].next_write(),
                self.matmul.kv_channels[1].next_write(),
            )
            if write
            else (
                self.matmul.kv_channels[0].next_read(),
                self.matmul.kv_channels[1].next_read(),
            )
        )

    def next_result(self, write):
        lo = (
            self.result_channels[0].next_write()
            if write
            else self.result_channels[0].next_read()
        )
        hi = (
            self.result_channels[1].next_write()
            if write
            else self.result_channels[1].next_read()
        )
        return (
            tile_slice(lo, (self.tile_vec_m, 256), (0, 0)),
            tile_slice(lo, (self.tile_vec_m, 256), (1, 0)),
            tile_slice(hi, (self.tile_vec_m, 256), (0, 0)),
            tile_slice(hi, (self.tile_vec_m, 256), (1, 0)),
        )

    @jit
    def matmul_qk(self, job, kv_lower_rows_l1, kv_upper_rows_l1):
        self.matmul.bmm1_fanout_q(job, kv_lower_rows_l1, kv_upper_rows_l1)
        self.matmul.store_s(self.qk_ub.next_write())

    @jit
    def cube_pv(self, kv_lower_rows_l1, kv_upper_rows_l1, m_seq: int, n, is_first: int):
        self.matmul.compute_pv_fanout(
            self.p_l1.next_read(),
            self.next_result(True),
            kv_lower_rows_l1,
            kv_upper_rows_l1,
            is_first,
        )

    @jit
    def query_tile_range(self, m_seq, row_count, s2_end):
        tiles = self._n_end_rt(self._m_idx(m_seq))
        begin = self._s2_start if m_seq == 0 else dtypes.int64(0)
        end = (s2_end if s2_end > 0 else tiles) if m_seq == row_count - 1 else tiles
        return begin, end

    @jit
    def next_query(self, m_seq, row_count, s2_end):
        stop = row_count
        while m_seq < stop:
            begin, end = self.query_tile_range(m_seq, row_count, s2_end)
            stop = m_seq if end > begin else stop
            m_seq = m_seq if end > begin else m_seq + 1
        return m_seq

    def query_view(self, m_seq):
        return self._q.view(
            self._q.shape[0] // self.tile_cube_m, self.tile_cube_m, self.tile_d
        )[self._m_idx(m_seq), None, None]

    @jit
    def pipeline_cube(self, row_count, s2_end):
        m_seq = self.next_query(dtypes.int64(0), row_count, s2_end)
        job = dtypes.int64(0)
        if m_seq < row_count:
            begin, end = self.query_tile_range(m_seq, row_count, s2_end)
            self.matmul.load_q_wide(self.query_view(m_seq), job, False)
            self.matmul.load_q_wide(self.query_view(m_seq), job, True)
            kv_lower_rows_l1, kv_upper_rows_l1 = self.next_kv(False)
            self.matmul_qk(job, kv_lower_rows_l1, kv_upper_rows_l1)
            # Advance by the next valid query rather than carrying a retained
            # KV view through a counted loop whose trip count may collapse.
            while m_seq < row_count:
                next_m = self.next_query(m_seq + 1, row_count, s2_end)
                if next_m < row_count:
                    self.matmul.load_q_wide(self.query_view(next_m), job + 1, False)
                for n in range(begin, end - 1):
                    previous_kv_lower_rows_l1, previous_kv_upper_rows_l1 = (
                        kv_lower_rows_l1,
                        kv_upper_rows_l1,
                    )
                    kv_lower_rows_l1, kv_upper_rows_l1 = self.next_kv(False)
                    self.matmul_qk(job, kv_lower_rows_l1, kv_upper_rows_l1)
                    self.cube_pv(
                        previous_kv_lower_rows_l1,
                        previous_kv_upper_rows_l1,
                        m_seq,
                        n,
                        1 if n == begin else 0,
                    )
                previous_kv_lower_rows_l1, previous_kv_upper_rows_l1 = (
                    kv_lower_rows_l1,
                    kv_upper_rows_l1,
                )
                if next_m < row_count:
                    self.matmul.load_q_wide(self.query_view(next_m), job + 1, True)
                    kv_lower_rows_l1, kv_upper_rows_l1 = self.next_kv(False)
                    self.matmul_qk(job + 1, kv_lower_rows_l1, kv_upper_rows_l1)
                self.cube_pv(
                    previous_kv_lower_rows_l1,
                    previous_kv_upper_rows_l1,
                    m_seq,
                    end - 1,
                    1 if end - begin == 1 else 0,
                )
                m_seq = next_m
                job = job + 1
                if m_seq < row_count:
                    begin, end = self.query_tile_range(m_seq, row_count, s2_end)

    @jit
    def consume_pv_results(self, results):
        with vf(mode="simd"):
            mask, _ = rr.update_mask(1, elem_bits=32)
            for half in range_constexpr(2):
                value = rr.vload(results[half * 2], 0)
                rr.vstore(results[half * 2], 0, value, mask)

    @jit
    def run_vector_pipeline_step(
        self, delay, tick, draining, kv_lower_rows_l1, kv_upper_rows_l1
    ):
        # gather(t)、反量化(t-1)、softmax(t-3)、update(t-4) 分别保留独立生命周期。
        score = self.qk_ub.next_read()
        p_l1_write = self.p_l1.next_write()
        results = self.next_result(False)
        gather = delay.tap(0)
        antiquant = delay.tap(1)
        softmax = delay.tap(3)
        update = delay.tap(4)
        if not draining:
            self.gather_quantized(gather.m, gather.n, 0, gather.valid, gather.ori_tiles)
        if tick >= 1 and antiquant.n >= 0:
            self.stage_antiquant(
                antiquant.n, antiquant.ori_tiles, 0, kv_lower_rows_l1, kv_upper_rows_l1
            )
        if tick >= 3 and softmax.n >= 0:
            self.stage_softmax(
                softmax.t,
                softmax.m,
                softmax.n,
                softmax.first,
                softmax.sum_slot,
                softmax.last,
                score,
                p_l1_write,
                softmax.valid,
            )
        if not draining:
            self.gather_quantized(gather.m, gather.n, 1, gather.valid, gather.ori_tiles)
        if tick >= 1 and antiquant.n >= 0:
            self.stage_antiquant(
                antiquant.n, antiquant.ori_tiles, 1, kv_lower_rows_l1, kv_upper_rows_l1
            )
            kv_lower_rows_l1, kv_upper_rows_l1 = self.next_kv(True)
        if tick >= 4 and update.n >= 0:
            self.vector.bind_result(results)
            if const_expr(self.separate_pv_waits):
                # The first non-final PV initializes O and skips stage_update.
                if update.first == 1 and update.last == 0:
                    self.consume_pv_results(results)
            else:
                self.consume_pv_results(results)
            for half in range_constexpr(2):
                self.stage_update(
                    update.t, update.m, update.last, update.first, update.sum_slot, half
                )
        delay.advance()
        return kv_lower_rows_l1, kv_upper_rows_l1

    @jit
    def pipeline_vector(self, row_count, s2_end):
        delay = SlotMajorDelayLineGroup()
        tick = dtypes.int64(0)
        job = dtypes.int64(0)
        kv_lower_rows_l1, kv_upper_rows_l1 = self.next_kv(True)
        for m_seq in range(row_count):
            begin, end = self.query_tile_range(m_seq, row_count, s2_end)
            m_idx = self._m_idx(m_seq)
            ori_length = self._ori_valid_w(m_idx)
            ori_tiles = (ori_length + self.tile_n - 1) // self.tile_n
            cmp_length = dtypes.int64(0)
            if const_expr(self.has_cmp):
                cmp_length = self._cmp_topk_len(m_idx)
            for n in range(begin, end):
                valid = min(self.tile_n, ori_length - n * self.tile_n)
                if const_expr(self.has_cmp):
                    if n >= ori_tiles:
                        valid = min(
                            self.tile_n, cmp_length - (n - ori_tiles) * self.tile_n
                        )
                delay.push(
                    m=m_seq,
                    n=n,
                    t=tick,
                    last=1 if n == end - 1 else 0,
                    first=1 if n == begin else 0,
                    sum_slot=job % 2,
                    valid=valid,
                    ori_tiles=ori_tiles,
                )
                kv_lower_rows_l1, kv_upper_rows_l1 = self.run_vector_pipeline_step(
                    delay, tick, False, kv_lower_rows_l1, kv_upper_rows_l1
                )
                tick = tick + 1
            job = job + (1 if end > begin else 0)
        for _ in range(4):
            delay.push(
                m=0, n=-1, t=tick, last=0, first=0, sum_slot=0, valid=0, ori_tiles=0
            )
            kv_lower_rows_l1, kv_upper_rows_l1 = self.run_vector_pipeline_step(
                delay, tick, True, kv_lower_rows_l1, kv_upper_rows_l1
            )
            tick = tick + 1


class SparseMlaAttention(MqsmlaKernel):
    def __init__(
        self,
        tile_cube_m,
        tile_vec_m,
        tile_n,
        has_cmp=False,
        batch_consistency=False,
        pv_count=4,
    ):
        super().__init__(tile_cube_m, tile_vec_m, tile_n, has_cmp, pv_count)
        self.batch_consistency = batch_consistency

    @jit
    def run(
        self,
        q_gm,
        win_gm,
        cmp_gm,
        win_indices,
        cmp_indices,
        sinks_gm,
        out_gm,
        zero_gm,
        tokens,
        grid,
        prepared_offsets=None,
        zero_scratch=None,
    ):
        # Q already carries the public prologue's BF16 1/sqrt(D) scaling.
        self.cache_byte_offsets = prepared_offsets is not None
        self._prepared_offsets = prepared_offsets
        self._scale = dtypes.float32(1.0)
        self._batch_consistency = dtypes.int32(1 if self.batch_consistency else 0)
        self._ori_page_stride, self._cmp_page_stride = (
            win_gm.stride[0],
            cmp_gm.stride[0],
        )
        self._pa_bs_rt, self._pa_cmp_bs_rt = win_gm.shape[1], cmp_gm.shape[1]
        self._q = q_gm.view(tokens * 64, 512)
        self._out = out_gm.view(tokens * 64, 512)
        self._sinks = sinks_gm.view(1, 64)
        self._pa_phys, self._pa_phys_cmp = win_gm, cmp_gm
        self._pa_bt, self._pa_bt_cmp = win_indices, cmp_indices
        self._ori_idx, self._cmp_idx = win_indices, cmp_indices
        self._s2_start = dtypes.int64(0)
        rows, tail = tokens // grid, tokens % grid
        self._m_start = self.block_idx * rows + min(self.block_idx, tail)
        row_count = dtypes.int64(rows + (1 if self.block_idx < tail else 0))
        self._setup_main_ub()
        # All local query rows remain live through the complete attention;
        # the pipeline can gather a future row while softmax reads a prior row.
        cached_rows = (tokens + grid - 1) // grid
        if const_expr(self.cache_byte_offsets):
            self.cached_offsets = Buffer(
                MemLoc.UB,
                dtypes.int32,
                make_layout((cached_rows, win_indices.shape[1] + cmp_indices.shape[1])),
            )
            self.cached_win_indices = self.cached_offsets[
                None, 0:win_indices.shape[1]
            ]
            self.cached_cmp_indices = self.cached_offsets[
                None, win_indices.shape[1]:win_indices.shape[1] + cmp_indices.shape[1]
            ]
        else:
            self.cached_win_indices = Buffer(
                MemLoc.UB,
                dtypes.int32,
                make_layout((cached_rows, win_indices.shape[1])),
            )
            self.cached_cmp_indices = Buffer(
                MemLoc.UB,
                dtypes.int32,
                make_layout((cached_rows, cmp_indices.shape[1])),
            )
        if not is_aic():
            if const_expr(tail > 0):
                if self.block_idx < tail:
                    self._copy_owned_indices(win_indices, cmp_indices, rows + 1)
                else:
                    if const_expr(rows > 0):
                        self._copy_owned_indices(win_indices, cmp_indices, rows)
            else:
                self._copy_owned_indices(win_indices, cmp_indices, rows)
        if const_expr(zero_scratch is not None):
            # Each AIV initializes and consumes its own immutable GM record.
            # qfull is dead before this call, and no new workspace is allocated.
            owner = self.block_idx * 2 + self.subblock_idx
            self.zero_record = zero_scratch.view(dtypes.uint8).view(2 * grid, 1024)[
                owner:owner + 1, 0:544
            ]
            if not is_aic():
                initial_zero = Buffer(MemLoc.UB, dtypes.uint8, make_layout((1, 544)))
                with vf(mode="simd"):
                    lanes = rr.full_mask(elem_bits=8)
                    value = rr.vdups(0, dtypes.uint8, mask=lanes)
                    for off in (0, 256, 544 - 256):
                        rr.vstore(initial_zero, off, value, lanes)
                    rr.vmem_bar("vst_vld")
                mem_copy(self.zero_record, initial_zero)
        else:
            self.zero_record = Buffer(MemLoc.UB, dtypes.uint8, make_layout((1, 544)))
            mem_copy(
                self.zero_record, zero_gm.view(dtypes.uint8).view(1, 1024)[0:1, 0:544]
            )
        vec_sync_all()
        if is_aic():
            self.pipeline_cube(row_count, dtypes.int64(0))
        else:
            self.pipeline_vector(row_count, dtypes.int64(0))

    @jit
    def _copy_owned_indices(self, win_indices, cmp_indices, count):
        # Consecutive query ownership permits one DMA per route, preserving
        # caller row strides and never reading a padded fourth query at the tail.
        if const_expr(self.cache_byte_offsets):
            mem_copy(
                self.cached_offsets[0:count, None],
                self._prepared_offsets[self._m_start:self._m_start + count, None],
            )
        else:
            mem_copy(
                self.cached_win_indices[0:count, None],
                win_indices[self._m_start:self._m_start + count, None],
            )
            mem_copy(
                self.cached_cmp_indices[0:count, None],
                cmp_indices[self._m_start:self._m_start + count, None],
            )

    @jit
    def _batch_of(self, m_idx):
        return dtypes.int64(0)

    @jit
    def gather_batch(
        self,
        raw_half,
        half,
        kv_pool,
        blk_table,
        blk_size,
        s2_start,
        n_real,
        idx_tab=None,
        idx_row=None,
        batch=None,
        is_cmp=False,
    ):
        row_bytes = 320 if const_expr(is_cmp) else 544
        # Native caches may have padding between pages. Preserve the original
        # stride-aware route there; a physical row is not a packed byte offset.
        if const_expr(kv_pool.stride[0] == blk_size * row_bytes):
            self._gather_paired_rows(
                raw_half,
                half,
                kv_pool,
                blk_table,
                blk_size,
                s2_start,
                n_real,
                idx_tab,
                idx_row,
                batch,
                is_cmp,
            )
        else:
            self._gather_native_rows(
                raw_half,
                half,
                kv_pool,
                blk_table,
                blk_size,
                s2_start,
                n_real,
                idx_tab,
                idx_row,
                batch,
                is_cmp,
            )

    @jit
    def _gather_paired_rows(
        self,
        raw_half,
        half,
        kv_pool,
        blk_table,
        blk_size,
        s2_start: int,
        n_real,
        idx_tab=None,
        idx_row=None,
        batch=None,
        is_cmp=False,
    ):
        # Each AIV handles four 16-token subblocks of a 128-token tile.
        # Pair DMA sorts KV and inline scales together; otherwise copy rows individually.
        # Tail rows repeat the last valid index; masked P excludes them from PV.
        # Both pools use 544-byte UB rows; cmp reads only its 320-byte payload.
        # Reuse launch-level hints for both paired and fallback row loads.
        kv_l2_policy = dtypes.int32(0)
        subtile_rows = _TILE_ROWS
        if const_expr(is_cmp):
            row_bytes = KV_ROW_BYTES_CMP
            page_stride = self._cmp_page_stride
        else:
            row_bytes = KV_ROW_BYTES_ORI
            page_stride = self._ori_page_stride
        # Cover physical storage including page gaps; do not flatten logical tokens.
        # mem_copy preserves the RingBuffer producer identity.
        storage_bytes = (kv_pool.shape[0] - 1) * page_stride + blk_size * row_bytes
        kv_bytes = kv_pool.view(storage_bytes)

        if const_expr(is_cmp):
            tab = self.cached_cmp_indices
        else:
            tab = self.cached_win_indices
        col_base = 0
        idx_row = idx_row - self._m_start
        # Every enqueued tile has n_real > 0. Write all subtiles, including
        # padding, so both AIVs publish one complete KV slot. QK masks padding;
        # PV uses zero probabilities there. Never publish an empty alias of KV.
        for chunk in range_constexpr(2):
            # Both AIVs publish each KV channel: 32 rows per AIV per half.
            # This keeps the retained QK/PV handoff counters consistent in the DSL.
            sub_b = half * 4 + self.subblock_idx * 2 + chunk
            sub_row = sub_b * subtile_rows
            buf = tile_slice(raw_half, (_TILE_ROWS, _COMBINE_DIM), (chunk, 0))
            # Clamp padded rows to the final token in the valid prefix before addressing.
            addresses = []
            pair_first = []
            pair_gap = []
            all_pairs_ok = dtypes.int32(1)
            index_base = col_base + s2_start + sub_row
            for pair in range_constexpr(subtile_rows // 2):
                pair_row_offset = pair * 2
                first_index_col = index_base + pair_row_offset
                second_index_col = first_index_col + 1
                first_row_index = _i64(tab, idx_row, first_index_col)
                second_row_index = _i64(tab, idx_row, second_index_col)
                if const_expr(self.cache_byte_offsets):
                    addr0, addr1 = first_row_index, second_row_index
                else:
                    addr0 = first_row_index * row_bytes
                    addr1 = second_row_index * row_bytes
                all_pairs_ok = all_pairs_ok if first_row_index >= 0 else dtypes.int32(0)
                all_pairs_ok = (
                    all_pairs_ok if second_row_index >= 0 else dtypes.int32(0)
                )
                first = min(addr0, addr1)
                gap = max(addr0, addr1) - first
                addresses.append(addr0)
                addresses.append(addr1)
                pair_first.append(first)
                pair_gap.append(gap)
                if const_expr(self.cache_byte_offsets):
                    # Packed offsets are multiples of row_bytes inside a
                    # <=2GiB pool. Distinct valid rows already satisfy both
                    # paired-DMA gap constraints; invalid rows stay masked.
                    all_pairs_ok = (
                        all_pairs_ok
                        if first_row_index != second_row_index
                        else dtypes.int32(0)
                    )
                else:
                    all_pairs_ok = (
                        (
                            all_pairs_ok
                            if gap - row_bytes <= _DMA_SOURCE_STRIDE_MAX_BYTES
                            else dtypes.int32(0)
                        )
                        if gap >= row_bytes
                        else dtypes.int32(0)
                    )
            # Deterministic level 3 requires sparse-index order, so disable pair sorting.
            all_pairs_ok = (
                dtypes.int32(0) if self._batch_consistency != 0 else all_pairs_ok
            )
            # Fill all 16 rows before publishing the slot. Reorder KV with inline scales;
            # QK/PV share that order. Duplicate tail addresses use per-row copies.
            if all_pairs_ok != 0:
                for pair in range_constexpr(subtile_rows // 2):
                    first = pair_first[pair]
                    second = first + pair_gap[pair]
                    dst = tile_slice(buf, (2, row_bytes), (pair, 0))
                    mem_copy(
                        dst,
                        (
                            kv_bytes[first:first + row_bytes,].view(1, row_bytes),
                            kv_bytes[second:second + row_bytes,].view(1, row_bytes),
                        ),
                        copy_options(l2_cache_ctl=kv_l2_policy),
                    )
            else:
                for pair_row_offset in range_constexpr(subtile_rows):
                    addr = addresses[pair_row_offset]
                    if addr >= 0:
                        row = kv_bytes[addr:addr + row_bytes,].view(1, row_bytes)
                        mem_copy(
                            tile_slice(buf, (1, row_bytes), (pair_row_offset, 0)),
                            row,
                            copy_options(l2_cache_ctl=kv_l2_policy),
                        )
                    else:
                        mem_copy(
                            tile_slice(buf, (1, row_bytes), (pair_row_offset, 0)),
                            self.zero_record[0:1, 0:row_bytes],
                        )

    @jit
    def _gather_native_rows(
        self,
        raw_half,
        half,
        kv_pool,
        blk_table,
        blk_size,
        s2_start,
        n_real,
        idx_tab=None,
        idx_row=None,
        batch=None,
        is_cmp=False,
    ):
        # Mainline16-row subtiles with disjoint32-row AIV halves. Keep sparse order.
        row_bytes = 320 if const_expr(is_cmp) else 544
        for chunk in range_constexpr(2):
            first = (half * 4 + self.subblock_idx * 2 + chunk) * 16
            buf = tile_slice(raw_half, (16, _COMBINE_DIM), (chunk, 0))
            for row in range_constexpr(16):
                col = s2_start + min(first + row, n_real - 1)
                if const_expr(is_cmp):
                    index = _i64(self.cached_cmp_indices, idx_row - self._m_start, col)
                else:
                    index = _i64(self.cached_win_indices, idx_row - self._m_start, col)
                if index >= 0:
                    page, off = index // blk_size, index % blk_size
                    mem_copy(
                        tile_slice(buf, (1, row_bytes), (row, 0)),
                        tile_slice(kv_pool[page, None, None], (1, row_bytes), (off, 0)),
                    )
                else:
                    mem_copy(
                        tile_slice(buf, (1, row_bytes), (row, 0)),
                        self.zero_record[0:1, 0:row_bytes],
                    )

    @jit
    def stage_softmax(
        self, tick, m_seq, n, is_first, job, is_last, score, p_l1_write, actual_n
    ):
        # Mainline assumes valid prefixes; Mega MLA additionally permits -1 holes.
        row = self._m_idx(m_seq)
        ori_tiles = self._ori_tiles_rt(row)
        if n >= ori_tiles:
            indices = tile_slice(
                self.cached_cmp_indices, (1, 128), (m_seq, n - ori_tiles)
            )
            MqsmlaKernel.stage_softmax(
                self,
                tick,
                m_seq,
                n,
                is_first,
                job,
                is_last,
                score,
                p_l1_write,
                actual_n,
                indices,
            )
        else:
            indices = tile_slice(self.cached_win_indices, (1, 128), (m_seq, n))
            MqsmlaKernel.stage_softmax(
                self,
                tick,
                m_seq,
                n,
                is_first,
                job,
                is_last,
                score,
                p_l1_write,
                actual_n,
                indices,
            )

    @jit
    def stage_update(self, tick, m_seq, is_last, is_first, sum_slot, half):
        # Exact ordinary-query branch from mainline; no FlashDecode partial rows.
        exp_idx = tick % 2
        if is_last == 1:
            if is_first == 1:
                self.vector.update_o(half, True, True, exp_idx, sum_slot, True)
            else:
                self.vector.update_o(half, False, True, exp_idx, sum_slot, True)
            o_tile = tile_slice(self._out, (self.tile_cube_m, 512), (self._m_idx(m_seq), 0))
            self.vector.finalize_o(o_tile, half)
        else:
            if is_first == 1:
                pass
            else:
                self.vector.update_o(half, False, False, exp_idx, sum_slot, False)


class CacheByteOffsetPlan:
    """Prepare signed byte offsets while the resident WqB/RoPE stage runs.

    Each Cube owner keeps the same consecutive queries as attention. Its two
    AIVs write disjoint 320-column halves, including every invalid -1 entry.
    The P3 global join drains these writes before attention loads the plan.
    Only the packed, signed-int32 byte-range route calls this helper.
    """

    @jit
    def prepare(self, win_indices, cmp_indices, output, tokens, grid):
        self.win_indices, self.cmp_indices, self.output = (
            win_indices,
            cmp_indices,
            output,
        )
        block = get_block_idx()
        rows, tail = tokens // grid, tokens % grid
        self.first = block * rows + min(block, tail)
        self.count = dtypes.int64(rows + (1 if block < tail else 0))
        self.win_len = win_indices.shape[1]
        self.half = (self.win_len + cmp_indices.shape[1]) // 2
        self.input = Buffer(MemLoc.UB, dtypes.int32, make_layout((self.half,)))
        self.converted = RingBuffer(
            MemLoc.UB, dtypes.int32, make_layout((self.half,)), depth=2
        )

    @jit
    def _convert(self, output, first_col):
        with vf(mode="simd"):
            mask, _ = rr.update_mask(64, elem_bits=32)
            for col in range_constexpr(self.half // 64):
                index = rr.vload(self.input, col * 64)
                valid = rr.vges(index, 0, mask=mask)
                if const_expr(first_col + col * 64 < self.win_len):
                    value = rr.vadd(
                        rr.vshl(index, 9, mask=mask),
                        rr.vshl(index, 5, mask=mask),
                        mask=mask,
                    )
                else:
                    value = rr.vadd(
                        rr.vshl(index, 8, mask=mask),
                        rr.vshl(index, 6, mask=mask),
                        mask=mask,
                    )
                value = rr.vselect(value, rr.vdups(-1, dtypes.int32), cond_mask=valid)
                rr.vstore(output, col * 64, value, mask)

    @jit
    def run_row(self, step):
        if step < self.count:
            query = self.first + step
            converted = self.converted.next_write()
            for half in range_constexpr(2):
                if get_subblock_id() == half:
                    first = half * self.half
                    win_count = max(0, min(self.half, self.win_len - first))
                    cmp_count = self.half - win_count
                    cmp_first = max(0, first - self.win_len)
                    if const_expr(win_count > 0):
                        mem_copy(
                            self.input[0:win_count,].view(1, win_count),
                            self.win_indices[
                                query:query + 1, first:first + win_count
                            ],
                        )
                    if const_expr(cmp_count > 0):
                        mem_copy(
                            self.input[win_count:self.half,].view(1, cmp_count),
                            self.cmp_indices[
                                query:query + 1, cmp_first:cmp_first + cmp_count
                            ],
                        )
                    self._convert(converted, first)
            start = get_subblock_id() * self.half
            mem_copy(
                self.output[query:query + 1, start:start + self.half],
                self.converted.next_read().view(1, self.half),
            )
