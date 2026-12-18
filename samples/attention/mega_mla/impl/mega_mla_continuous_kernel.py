# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# fmt: off

"""Q/window projection, continuous-window/FP4-cmp MLA and output projection."""

from cannbotdsl import (
    Buffer,
    MemLoc,
    Tensor,
    dtypes,
    from_tensor,
    is_aic,
    make_layout,
    CArray,
    datastruct,
)
from cannbotdsl.lang.constexpr import const_expr, range_constexpr
from cannbotdsl.lang.jit import jit
from cannbotdsl.lang.host import host
from cannbotdsl.lang.kernel import kernel
from cannbotdsl.lang.vf import vf
from cannbotdsl.ops import reg
from cannbotdsl.ops.arch import (
    get_block_idx,
    get_block_num,
    get_subblock_id,
    get_ctrl,
    set_ctrl,
)
from cannbotdsl.ops.cube import set_mmad_direction
from cannbotdsl.ops.memcpy import mem_copy, copy_options
from cannbotdsl.ops.sync import (
    PIPE,
    cube_sync_all,
    cube_sync_block_wait,
    global_sync_all,
    onchip_rewind,
    vec_sync_all,
    vec_sync_block_arrive,
    vec_sync_block_wait,
)

if __package__:
    from .mega_mla_kernel import (
        MegaMlaKernel,
        _create_projection_pipeline,
        _bind_projection_pipeline,
        _P0_CLEAR_ALL_VEC_FLAG,
        _P0_CLEAR_READY_FLAG,
        BN2,
        BK2,
        KL1_2,
        SKL1_2,
    )
    from .sparse_mla_attention import MqsmlaKernel
    from .attention_sequence_filter import AttentionSequenceFilter
else:
    from mega_mla_kernel import (
        MegaMlaKernel,
        _create_projection_pipeline,
        _bind_projection_pipeline,
        _P0_CLEAR_ALL_VEC_FLAG,
        _P0_CLEAR_READY_FLAG,
        BN2,
        BK2,
        KL1_2,
        SKL1_2,
    )
    from sparse_mla_attention import MqsmlaKernel
    from attention_sequence_filter import AttentionSequenceFilter

if __package__:
    from .rotary_position_embedding import InverseRope
    from .mx_quantization import QuantBuffers, _quant_row
    from .mla_output_projection import (
        MlaOutputProjection,
        ProjectionShape,
        ProjectionTiles,
        tiling_for_cores,
    )
else:
    from rotary_position_embedding import InverseRope
    from mx_quantization import QuantBuffers, _quant_row
    from mla_output_projection import (
        MlaOutputProjection,
        ProjectionShape,
        ProjectionTiles,
        tiling_for_cores,
    )


class AttentionOutputQuant:
    """Reuse completed result banks for whole-head inverse RoPE and MX."""

    def __init__(self, rows, m_pad):
        self.head_rows = rows
        self.rows, self.num_heads = 1, rows
        self.f = rows * 512
        self.groups = max(1, rows // 8)
        self.group_width = min(8, rows) * 512
        self.m_pad = m_pad
        # Packed BF16 occupies the lower partial bank; MX output uses the dead
        # upper partial bank. Scratch uses the dead lower accumulator. All
        # result banks remain owned until quantization and its DMA finish.
        bank_bytes = rows * 256 * 4
        f = self.f
        shapes = (
            ("scales", dtypes.uint8, (1, max(128, f // 32)), 1),
            ("reciprocal", dtypes.uint16, (f // 16,), 2),
            ("even", dtypes.uint8, (1, f // 2), 1),
            ("odd", dtypes.uint8, (1, f // 2), 1),
            # Inverse RoPE loads a full FP32 vector for 32 live coefficients.
            ("cos", dtypes.float32, (1, 64), 4),
            ("sin", dtypes.float32, (1, 64), 4),
        )
        cursor = 0
        self.scratch = []
        for name, dtype, shape, width in shapes:
            cursor = (cursor + 31) // 32 * 32
            self.scratch.append((name, dtype, shape, cursor))
            count = shape[0] * (shape[1] if len(shape) == 2 else 1)
            cursor += count * width
        assert cursor <= bank_bytes
        assert 2 * f <= bank_bytes

    def reserve_output_buffers(self):
        # Each head fills exactly one 512-byte interleaved store.
        self.q = Buffer(MemLoc.UB, dtypes.uint8, make_layout((1, self.f)))
        self.scales = Buffer(MemLoc.UB, dtypes.uint8, make_layout((1, self.f // 32)))

    _rotate_tail = InverseRope._rotate_tail
    apply_inverse_rope_from_ub = InverseRope.apply_inverse_rope_from_ub

    @jit
    def run(self, results, token, first_head, cos, sin, aq, asc, independent_output):
        f = self.f
        source = from_tensor(
            results[1], dtypes.bfloat16, make_layout((self.head_rows, 512))
        )
        scratch = {
            name: from_tensor(results[0], dtype, make_layout(shape), offset=offset)
            for name, dtype, shape, offset in self.scratch
        }
        if const_expr(independent_output):
            q, scales = self.q, self.scales
        else:
            q = from_tensor(results[3], dtypes.uint8, make_layout((1, 2 * f)))
            scales = scratch["scales"]
        c, s = scratch["cos"], scratch["sin"]
        mem_copy(c[0:1, 0:32], cos[token:token + 1, 0:32])
        mem_copy(s[0:1, 0:32], sin[token:token + 1, 0:32])
        current = source.view(1, f)
        self.apply_inverse_rope_from_ub(current, c, s, current)
        _quant_row(
            QuantBuffers(
                current,
                q,
                scales,
                scratch["reciprocal"],
                scratch["even"],
                scratch["odd"],
            ),
            f,
        )
        group = first_head // 8
        col = (first_head % 8) * 512
        # Each group is a separate row in WoA's group-major input. Keep those
        # GM row offsets explicit instead of flattening a noncontiguous view.
        for part in range_constexpr(self.groups):
            row = (group + part) * self.m_pad + token
            begin = part * self.group_width
            end = begin + self.group_width
            mem_copy(aq[row:row + 1, col:col + self.group_width], q[0:1, begin:end])
            mem_copy(
                asc[row:row + 1, col // 32:(col + self.group_width) // 32],
                scales[0:1, begin // 32:end // 32],
            )


@datastruct
class QueryControlState:
    tags: CArray[dtypes.int64, 8]
    values: CArray[dtypes.int64, 40]


class ContinuousMlaAttention(MqsmlaKernel):
    """Whole-query online attention without index loads or cache gathers."""

    def __init__(
        self,
        win_len,
        cmp_len,
        heads,
        sequence_filter,
        has_cmp=None,
        dynamic_shapes=False,
        separate_pv_waits=False,
    ):
        super().__init__(
            heads,
            heads // 2,
            128,
            cmp_len > 0 if has_cmp is None else has_cmp,
            pv_count=8 if heads == 64 else 4,
            packed_output=True,
            separate_pv_waits=separate_pv_waits,
        )
        self.win_len, self.cmp_len = win_len, cmp_len
        self.sequence_filter = sequence_filter
        self.dynamic_shapes = dynamic_shapes

    @jit
    def run(
        self,
        q,
        win,
        cmp,
        ranges,
        lengths,
        table,
        cu_q,
        used_q,
        used_win,
        query_meta,
        sinks,
        cos,
        sin,
        aq,
        asc,
        tokens,
        grid,
        m_pad,
    ):
        self._q = q.view(tokens * self.tile_cube_m, 512)
        self._aq, self._asc, self._cos, self._sin = aq, asc, cos, sin
        self.output_quant = AttentionOutputQuant(self.tile_vec_m, m_pad)
        self._sinks = sinks
        self._win, self._cmp, self._ranges = win, cmp, ranges
        self._lengths, self._table = lengths, table
        self._cu_q, self._used_q, self._used_win, self._query_meta = (
            cu_q,
            used_q,
            used_win,
            query_meta,
        )
        # A bounded per-launch control ring refreshes each Query from GM once.
        self._control_state = QueryControlState(tags=[-1] * 8, values=[0] * 40)
        self._scale = 1.0  # Query projection already applies 1/sqrt(512).
        self._s2_start = dtypes.int64(0)
        rows, tail = tokens // grid, tokens % grid
        self._m_start = self.block_idx * rows + min(self.block_idx, tail)
        count = dtypes.int64(rows + (1 if self.block_idx < tail else 0))
        self._setup_main_ub()
        self.independent_output = (
            self.tile_cube_m == 64 and not self.sequence_filter.config.paged
        )
        if const_expr(self.independent_output):
            self.output_quant.reserve_output_buffers()
        if const_expr(self.sequence_filter.config.paged):
            self._window_mask = Buffer(MemLoc.UB, dtypes.int32, make_layout((128,)))
        if is_aic():
            self.pipeline_cube(count, dtypes.int64(0))
        else:
            self.pipeline_vector(count, dtypes.int64(0))

    @jit
    def _control_slot(self, token):
        slot = token % 8
        state = self._control_state
        if state.tags[slot] != token:
            batch, active = self.sequence_filter._query(
                token, self._cu_q, self._used_q, self._query_meta
            )
            begin = dtypes.int64(self._ranges[token, 0])
            end = dtypes.int64(self._ranges[token, 1])
            capacity = self._win.shape[0] * self._win.shape[1]
            if const_expr(self.sequence_filter.config.paged):
                capacity = self._table.shape[1] * self._win.shape[1]
            # A shorter live prefix must not turn an out-of-range window into a valid one.
            live_end = end
            if const_expr(self.sequence_filter.config.has_used_win):
                live_end = min(
                    end, max(dtypes.int64(0), dtypes.int64(self._used_win[batch]))
                )
            size = (
                max(0, live_end - begin)
                if active != 0 and begin >= 0 and end <= capacity
                else dtypes.int64(0)
            )
            count = dtypes.int64(self.cmp_len)
            if const_expr(self.sequence_filter.config.has_used_cmp):
                row = (
                    token
                    if const_expr(self.sequence_filter.config.cmp_topk_per_query)
                    else batch
                )
                count = min(
                    count, max(dtypes.int64(0), dtypes.int64(self._lengths[row]))
                )
            state.values[slot * 5] = batch
            state.values[slot * 5 + 1] = begin
            state.values[slot * 5 + 2] = size
            state.values[slot * 5 + 3] = count if active != 0 else dtypes.int64(0)
            state.values[slot * 5 + 4] = dtypes.int64(active)
            state.tags[slot] = token
        return slot

    @jit
    def _query_owner(self, token):
        slot = self._control_slot(token)
        return self._control_state.values[slot * 5], self._control_state.values[
            slot * 5 + 4
        ]

    @jit
    def _window_length(self, token):
        return self._control_state.values[self._control_slot(token) * 5 + 2]

    @jit
    def _window_begin(self, token):
        return self._control_state.values[self._control_slot(token) * 5 + 1]

    @jit
    def _ori_valid_w(self, token):
        size = self._window_length(token)
        if size == 0 and self._cmp_topk_len(token) == 0:
            size = dtypes.int64(1)
        return size

    @jit
    def _cmp_topk_len(self, token):
        return self._control_state.values[self._control_slot(token) * 5 + 3]

    @jit
    def _zero_window_rows(self, destination):
        words = from_tensor(
            destination, dtypes.uint32, make_layout((destination.shape[0] * 136,))
        )
        with vf(mode="simd"):
            zero = reg.vdups(0, dtypes.uint32)
            full = reg.full_mask(elem_bits=32)
            for offset in range_constexpr(destination.shape[0] * 136 // 64):
                reg.vstore(words, offset * 64, zero, full)
            if const_expr(destination.shape[0] * 136 % 64):
                tail, _ = reg.update_mask(destination.shape[0] * 136 % 64, elem_bits=32)
                reg.vstore(words, (destination.shape[0] * 136 // 64) * 64, zero, tail)

    @jit
    def _copy_window_span(self, destination, target_row, page, offset, count):
        row_bytes = 544
        layout = make_layout((count, row_bytes))
        source = from_tensor(
            self._win,
            layout=layout,
            offset=page * self._win.stride[0] + offset * row_bytes,
        )
        target = from_tensor(destination, layout=layout, offset=target_row * row_bytes)
        mem_copy(target, source, copy_options(l2_cache_ctl=4))

    @jit
    def _copy_window_page_pair(self, destination, page, next_page, offset):
        page_size = self._win.shape[1]
        if next_page == page + 1 and self._win.stride[0] == page_size * 544:
            # Adjacent packed physical pages are one continuous source span.
            self._copy_window_span(destination, 0, page, offset, 32)
        else:
            left_rows = page_size - offset
            self._copy_window_span(destination, 0, page, offset, left_rows)
            self._copy_window_span(destination, left_rows, next_page, 0, 32 - left_rows)

    @jit
    def _copy_window_rows(self, destination, token, start, half, actual_n):
        if self._window_length(token) == 0:
            self._zero_window_rows(destination)
        else:
            if const_expr(self.sequence_filter.config.paged):
                first = (half * 2 + self.subblock_idx) * 32
                begin = self._window_begin(token) + start
                batch, active = self._query_owner(token)
                page_size = self._win.shape[1]
                logical = begin + first
                offset = logical % page_size
                if first + 32 <= actual_n and offset + 32 <= page_size:
                    page = dtypes.int64(self._table[batch, logical // page_size])
                    if page >= 0 and page < self._win.shape[0]:
                        mem_copy(
                            destination,
                            self._win[
                                page:page + 1, offset:offset + 32, 0:544
                            ].view(32, 544),
                            copy_options(l2_cache_ctl=4),
                        )
                    else:
                        self._zero_window_rows(destination)
                else:
                    page = dtypes.int64(-1)
                    next_page = dtypes.int64(-1)
                    if first + 32 <= actual_n and offset + 32 <= 2 * page_size:
                        logical_page = logical // page_size
                        page = dtypes.int64(self._table[batch, logical_page])
                        next_page = dtypes.int64(self._table[batch, logical_page + 1])
                    if (
                        page >= 0
                        and page < self._win.shape[0]
                        and next_page >= 0
                        and next_page < self._win.shape[0]
                    ):
                        self._copy_window_page_pair(
                            destination, page, next_page, offset
                        )
                    else:
                        for row in range_constexpr(32):
                            logical = begin + min(first + row, actual_n - 1)
                            page = dtypes.int64(
                                self._table[batch, logical // page_size]
                            )
                            offset = logical % page_size
                            target = destination[row:row + 1, 0:544]
                            if page >= 0 and page < self._win.shape[0]:
                                mem_copy(
                                    target,
                                    self._win[
                                        page:page + 1, offset:offset + 1, 0:544
                                    ].view(1, 544),
                                    copy_options(l2_cache_ctl=4),
                                )
                            else:
                                self._zero_window_rows(target)
            else:
                self._copy_physical_window_rows(
                    destination, token, start, half, actual_n
                )

    @jit
    def _copy_physical_window_rows(self, destination, token, start, half, actual_n):
        first = (half * 2 + self.subblock_idx) * 32
        begin = self._window_begin(token) + start
        page_size = self._win.shape[1]
        if const_expr(
            not self.dynamic_shapes and self._win.stride[0] == page_size * 544
        ):
            flat = self._win.view(self._win.shape[0] * page_size, 544)
            if first + 32 <= actual_n:
                mem_copy(
                    destination,
                    flat[begin + first:begin + first + 32, 0:544],
                    copy_options(l2_cache_ctl=4),
                )
            else:
                for row in range_constexpr(32):
                    source = begin + min(first + row, actual_n - 1)
                    mem_copy(
                        destination[row:row + 1, 0:544],
                        flat[source:source + 1, 0:544],
                        copy_options(l2_cache_ctl=4),
                    )
        else:
            source = begin + first
            page, offset = source // page_size, source % page_size
            if first + 32 <= actual_n and offset + 32 <= page_size:
                mem_copy(
                    destination,
                    self._win[page:page + 1, offset:offset + 32, 0:544].view(
                        32, 544
                    ),
                    copy_options(l2_cache_ctl=4),
                )
            elif first + 32 <= actual_n and offset + 32 <= 2 * page_size:
                self._copy_window_page_pair(destination, page, page + 1, offset)
            else:
                for row in range_constexpr(32):
                    source = begin + min(first + row, actual_n - 1)
                    page, offset = source // page_size, source % page_size
                    mem_copy(
                        destination[row:row + 1, 0:544],
                        self._win[page:page + 1, offset:offset + 1, 0:544].view(
                            1, 544
                        ),
                        copy_options(l2_cache_ctl=4),
                    )

    @jit
    def _copy_compressed_rows(self, destination, token, start, half, actual_n):
        first = (half * 2 + self.subblock_idx) * 32
        # Even an unreachable 32-row slice fails IR verification for static Kc < 32.
        if const_expr(not self.dynamic_shapes and self.cmp_len < 32):
            self._copy_compressed_tail(destination, token, start, first, actual_n)
        elif first + 32 <= actual_n:
            mem_copy(
                destination[0:32, 0:320],
                self._cmp[
                    token:token + 1, start + first:start + first + 32, 0:320
                ].view(32, 320),
                copy_options(l2_cache_ctl=4),
            )
        else:
            self._copy_compressed_tail(destination, token, start, first, actual_n)

    @jit
    def _copy_compressed_tail(self, destination, token, start, first, actual_n):
        for row in range_constexpr(32):
            col = start + min(first + row, actual_n - 1)
            mem_copy(
                destination[row:row + 1, 0:320],
                self._cmp[token:token + 1, col:col + 1, 0:320].view(1, 320),
                copy_options(l2_cache_ctl=4),
            )

    @jit
    def gather_quantized(self, m_seq, n, half, actual_n, ori_tiles):
        slot = self.ch_batch_bytes.next_write()
        token = self._m_idx(m_seq)
        if const_expr(self.has_cmp):
            if n >= ori_tiles:
                self._copy_compressed_rows(
                    slot, token, (n - ori_tiles) * 128, half, actual_n
                )
            else:
                self._copy_window_rows(slot, token, n * 128, half, actual_n)
        else:
            self._copy_window_rows(slot, token, n * 128, half, actual_n)

    @jit
    def _paged_invalid_mask(self, token, n, actual_n):
        mask_buffer = self._window_mask
        with vf(mode="simd"):
            full = reg.full_mask(elem_bits=32)
            zero = reg.vdups(0, dtypes.int32)
            reg.vstore(mask_buffer, 0, zero, full)
            reg.vstore(mask_buffer, 64, zero, full)
        length = self._window_length(token)
        if n < (length + 127) // 128:
            page_size = self._win.shape[1]
            begin = self._window_begin(token) + n * 128
            batch, active = self._query_owner(token)
            for logical_page in range(
                begin // page_size, (begin + actual_n + page_size - 1) // page_size
            ):
                page = dtypes.int64(self._table[batch, logical_page])
                if page < 0 or page >= self._win.shape[0]:
                    # The exclusive page end can exceed INT32_MAX. Intersect in
                    # int64 and narrow only the lane offsets within this tile.
                    offset = dtypes.int64(logical_page) * page_size - begin
                    first = dtypes.int32(max(dtypes.int64(0), offset))
                    stop = dtypes.int32(min(dtypes.int64(actual_n), offset + page_size))
                    with vf(mode="simd"):
                        full = reg.full_mask(elem_bits=32)
                        minus = reg.vdups(-1, dtypes.int32)
                        for part in range_constexpr(2):
                            positions = reg.varange(part * 64, dtypes.int32)
                            inside = reg.mask_and(
                                reg.vges(positions, first, mask=full),
                                reg.vlts(positions, stop, mask=full),
                                exec_mask=full,
                            )
                            previous = reg.vload(mask_buffer, part * 64)
                            reg.vstore(
                                mask_buffer,
                                part * 64,
                                reg.vselect(minus, previous, cond_mask=inside),
                                full,
                            )
        return mask_buffer

    @jit
    def stage_softmax(
        self, tick, m_seq, n, is_first, job, is_last, score, p_l1_write, actual_n
    ):
        invalid = None
        if const_expr(self.sequence_filter.config.paged):
            invalid = self._paged_invalid_mask(self._m_idx(m_seq), n, actual_n)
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
            invalid,
        )

    @jit
    def _quantize_output(self, m_seq):
        self.output_quant.run(
            self.vector.result_views,
            self._m_idx(m_seq),
            self.subblock_idx * self.tile_vec_m,
            self._cos,
            self._sin,
            self._aq,
            self._asc,
            self.independent_output,
        )

    @jit
    def stage_update(self, tick, m_seq, is_last, is_first, sum_slot, half):
        if is_last == 1:
            if is_first == 1:
                self.vector.update_o(half, True, True, tick % 2, sum_slot, True)
            else:
                self.vector.update_o(half, False, True, tick % 2, sum_slot, True)
            if const_expr(half == 1):
                self._quantize_output(m_seq)
        elif is_first != 1:
            self.vector.update_o(half, False, False, tick % 2, sum_slot, False)


class MegaMlaContinuousKernel(MegaMlaKernel):
    """One MIX kernel; projection and attention scratch have explicit phase lifetimes."""

    def __init__(
        self,
        tokens,
        heads,
        win_len,
        cmp_len,
        grid,
        layout,
        *,
        first_nz=True,
        second_nz=True,
        sequence_config=None,
        dynamic_t=False,
        static_tiling=False,
    ):
        self.tokens, self.heads, self.grid = tokens, heads, grid
        self.workspace_layout = layout
        self.win_len, self.cmp_len = win_len, cmp_len
        self.has_compressed = cmp_len > 0
        self.page_size = win_len
        self.sequence_filter = AttentionSequenceFilter(
            sequence_config, win_len, win_len, cmp_len
        )
        self._initialize_query_projection()
        self.dynamic_tokens = dynamic_t
        self.static_tiling = bool(static_tiling)
        self.proj.k2.dynamic_m = dynamic_t
        self.normalization_tokens = tokens
        m_pad = (tokens + 15) // 16 * 16
        tiling = ProjectionTiles(*tiling_for_cores(grid, t=tokens, ng=heads // 8))
        self.epilogue = MlaOutputProjection(
            ProjectionShape(tokens, heads // 8, first_nz, second_nz),
            m_pad,
            grid,
            tiling,
            # Runtime quotas need full N tiles rather than prototype-sized segments.
            balanced_n=False if dynamic_t and not self.static_tiling else None,
        )

    @jit
    def _prepare_input(
        self,
        qr,
        kv,
        x,
        x8,
        sx,
        block,
    ):
        worker, workers = block * 2 + get_subblock_id(), self.grid * 2
        zeros = Buffer(MemLoc.UB, dtypes.float32, make_layout((1, 1280)))
        with vf(mode="simd"):
            mask = reg.full_mask(elem_bits=32)
            zero = reg.vdups(0.0, dtypes.float32)
            for col in range_constexpr(20):
                reg.vstore(zeros, col * 64, zero, mask)
            reg.vmem_bar("vst_vld")
        for row in range(worker, self.tokens, workers):
            mem_copy(qr[row:row + 1, 0:1280], zeros)
            mem_copy(kv[row:row + 1, 0:512], zeros[0:1, 0:512])
        if const_expr(x.dtype == dtypes.bfloat16):
            self.proj._quantize_mxfp8_rows(
                x, x8, sx, worker, workers, self.tokens, 5120
            )
        vec_sync_all()
        vec_sync_block_arrive(PIPE.MTE3, _P0_CLEAR_ALL_VEC_FLAG, mode=0)
        vec_sync_block_wait(PIPE.S, _P0_CLEAR_ALL_VEC_FLAG, mode=0)
        vec_sync_block_arrive(PIPE.MTE3, _P0_CLEAR_READY_FLAG, mode=2)

    @jit
    def _normalize_query(self, qr, gamma, qn8, sqn, worker, workers):
        if const_expr(
            (not self.dynamic_tokens or self.static_tiling)
            and self.normalization_tokens >= 2 * workers
        ):
            self.proj._rms_norm_quantize_query_rows2(
                qr, gamma, qn8, sqn, worker, workers, self.tokens, 1280
            )
        else:
            self.proj._rms_norm_quantize_query(
                qr, gamma, qn8, sqn, worker, workers, self.tokens, 1280
            )

    @jit
    def _normalize_window(self, kv, gamma, cos, sin, slots, window, worker, workers):
        cache = window
        if const_expr(not self.dynamic_tokens):
            cache = window.flatten(1, 2).view(dtypes.int8)
        if const_expr(
            (not self.dynamic_tokens or self.static_tiling)
            and self.normalization_tokens >= 2 * workers
        ):
            self._rms_norm_rope_quantize_window_rows2(
                kv, gamma, cos, sin, slots, cache, worker, workers
            )
        else:
            self._rms_norm_rope_quantize_window_cache(
                kv, gamma, cos, sin, slots, cache, worker, workers
            )

    @kernel
    def mega_mla_continuous(
        self,
        x: Tensor,
        sx: Tensor,
        gamma: Tensor,
        wqa: Tensor,
        sqa: Tensor,
        wqb: Tensor,
        sqb: Tensor,
        win: Tensor,
        cmp: Tensor,
        sink: Tensor,
        cos: Tensor,
        sin: Tensor,
        woa: Tensor,
        soa: Tensor,
        wob: Tensor,
        sob: Tensor,
        kv_gamma: Tensor,
        wkv: Tensor,
        skv: Tensor,
        window_slots: Tensor,
        window_ranges: Tensor,
        cmp_lengths: Tensor,
        window_table: Tensor,
        cu_q: Tensor,
        used_q: Tensor,
        used_win: Tensor,
        query_meta: Tensor,
        out: Tensor,
        fp32: Tensor,
        bf16: Tensor,
        fp8: Tensor,
        e8: Tensor,
        int32: Tensor,
        byte: Tensor,
        batch_count: int = 1,
    ):
        if const_expr(self.dynamic_tokens):
            self.tokens = x.shape[0]
            if const_expr(not self.static_tiling):
                self.grid = get_block_num()
            self.query_workers = 2 * self.grid
            self.proj.m = self.tokens
            self.proj.m_tiles = (
                self.tokens + self.proj.k2.base_m - 1
            ) // self.proj.k2.base_m
            self.proj.p1_m_tiles = (self.tokens + self.proj.p1_m - 1) // self.proj.p1_m
            self.proj.k2.m = self.tokens
            projection_cache_ctl = dtypes.int32(
                4 if self.tokens <= self.proj.k2.base_m else 1
            )
            self.proj.k2.l2_cache_ctl_b = projection_cache_ctl
            self.proj.k2.l2_cache_ctl_scale_b = projection_cache_ctl
            self.sequence_filter.tokens = self.tokens
            self.sequence_filter.batches = batch_count
            self.sequence_filter.page_size = win.shape[1]
            self.page_size = win.shape[1]
            self.win_len, self.cmp_len = win.shape[1], cmp.shape[1]
            self.sequence_filter.win_len = win.shape[1]
            self.sequence_filter.cmp_len = cmp.shape[1]
            self.epilogue.t = self.tokens
            self.epilogue.m_work = self.tokens
            self.epilogue.m_pad = (self.tokens + 15) // 16 * 16
            self.epilogue.block_num = self.grid
            w = self.workspace_layout.bind(
                fp32, bf16, fp8, e8, int32, byte, self.tokens
            )
        else:
            w = self.workspace_layout.bind(fp32, bf16, fp8, e8, int32, byte)
        block = get_block_idx()
        fid = (0, 1, 2)
        saved_ctrl = get_ctrl()
        saturation = 1 << 48
        set_ctrl(saved_ctrl - (saved_ctrl // saturation % 2) * saturation)
        self._prepare_input(
            w["qr"],
            w["kv"],
            x,
            w["x8"],
            w["sx"],
            block,
        )
        if const_expr(x.dtype == dtypes.bfloat16):
            cube_sync_block_wait(PIPE.S, _P0_CLEAR_READY_FLAG, mode=2)
            self._run_qa_kv_projection(
                w["qr"], w["kv"], w["x8"], wqa, wkv, w["sx"], sqa, skv, block, False
            )
        else:
            self._run_qa_kv_projection(
                w["qr"], w["kv"], x, wqa, wkv, sx, sqa, skv, block, True
            )
        # The independent slot/Query metadata work uses P1's idle AIVs,
        # while AICs compute QA/WKV. B1 publishes all three outputs.
        self.sequence_filter.prepare_continuous_slots(
            cu_q,
            used_q,
            window_slots,
            w["safe_slots"],
            query_meta,
            block * 2 + get_subblock_id(),
            self.grid * 2,
            win.shape[0],
        )
        global_sync_all(flag_ids=fid)
        if const_expr(self.resident_projection):
            self._normalize_query(
                w["qr"],
                gamma,
                w["qn8"],
                w["sqn"],
                block * 2 + get_subblock_id(),
                self.grid * 2,
            )
        else:
            # Streamed WqB writes Qfull, which aliases KV and the safe slots.
            # Both branches must finish before that workspace can be reused.
            if get_subblock_id() == 0:
                self._normalize_query(
                    w["qr"], gamma, w["qn8"], w["sqn"], block, self.grid
                )
            else:
                self._normalize_window(
                    w["kv"], kv_gamma, cos, sin, w["safe_slots"], win, block, self.grid
                )
        vec_sync_all()
        global_sync_all(flag_ids=fid)
        onchip_rewind(reset_sync_id=True)
        pipeline = _create_projection_pipeline(
            self.proj.k2.base_m,
            BN2,
            BK2,
            KL1_2,
            SKL1_2,
            l0b_depth=2,
        )
        _bind_projection_pipeline(self.proj.k2, pipeline)
        if const_expr(self.resident_projection):
            # B2 publishes Q alone. Cube starts WqB while all AIVs finish KV.
            # Resident WqB writes C2V/QB, preserving the Qfull aliases until B3.
            if not is_aic():
                self._normalize_window(
                    w["kv"],
                    kv_gamma,
                    cos,
                    sin,
                    w["safe_slots"],
                    win,
                    block * 2 + get_subblock_id(),
                    self.grid * 2,
                )
            self._run_query_projection_rope(
                w["qfull"],
                w["qn8"],
                wqb,
                w["sqn"],
                sqb,
                cos,
                sin,
                w["qb"],
                block,
                self.grid,
                None,
            )
        else:
            for task in range(
                block, self.proj.m_tiles * self.proj.n2_blocks, self.grid
            ):
                self.proj.k2._compute_output_tile(
                    w["qfull"],
                    w["qn8"],
                    wqb,
                    w["sqn"],
                    sqb,
                    task // self.proj.n2_blocks,
                    task % self.proj.n2_blocks,
                    None,
                )
        global_sync_all(flag_ids=fid)
        if const_expr(not self.resident_projection):
            self._prepare_query(w["qfull"], cos, sin, w["qb"], block, self.grid)
            global_sync_all(flag_ids=fid)
        cube_sync_all()
        vec_sync_all()
        onchip_rewind(reset_sync_id=True)
        attention = ContinuousMlaAttention(
            self.win_len,
            self.cmp_len,
            self.heads,
            self.sequence_filter,
            has_cmp=self.has_compressed,
            dynamic_shapes=self.dynamic_tokens,
            separate_pv_waits=(
                self.normalization_tokens == 96
                and self.heads == 64
                and self.grid == 28
                and not self.sequence_filter.config.paged
            ),
        )
        attention.run(
            w["qb"],
            win,
            cmp,
            window_ranges,
            cmp_lengths,
            window_table,
            cu_q,
            used_q,
            used_win,
            query_meta,
            sink,
            cos,
            sin,
            w["aq"],
            w["asc"],
            self.tokens,
            self.grid,
            self.epilogue.m_pad,
        )
        # Local Cube completion releases MLA L1/L0 while its AIVs may still
        # normalize, rotate and quantize the final output in their owned UB.
        cube_sync_all()
        vec_sync_all()
        onchip_rewind(reset_sync_id=False)
        self.epilogue.prepare_projection(woa, soa, tiles=self.epilogue.pipeline_depth)
        # Aq/Asc must be globally visible before MM1 loads its A operand.
        global_sync_all(flag_ids=fid)
        set_mmad_direction("n")
        self.epilogue.project(
            woa,
            soa,
            wob,
            sob,
            w["aq"],
            w["asc"],
            w["yq"],
            w["ysc"],
            out,
            reserved_ub=0,
        )
        set_ctrl(saved_ctrl)


class MegaMlaContinuousProgram:
    def __init__(self, tokens, heads, win_len, cmp_len, grid, layout, **kwargs):
        self.grid = grid
        self.kernel = MegaMlaContinuousKernel(
            tokens, heads, win_len, cmp_len, grid, layout, **kwargs
        )

    @host
    def run(
        self,
        x,
        sx,
        gamma,
        wqa,
        sqa,
        wqb,
        sqb,
        win,
        cmp,
        sink,
        cos,
        sin,
        woa,
        soa,
        wob,
        sob,
        kv_gamma,
        wkv,
        skv,
        window_slots,
        window_ranges,
        cmp_lengths,
        window_table,
        cu_q,
        used_q,
        used_win,
        query_meta,
        out,
        fp32,
        bf16,
        fp8,
        e8,
        int32,
        byte,
        batch_count=1,
        aic_cores=32,
    ):
        self.kernel.mega_mla_continuous[aic_cores if self.kernel.dynamic_tokens else self.grid](
            x,
            sx,
            gamma,
            wqa,
            sqa,
            wqb,
            sqb,
            win,
            cmp,
            sink,
            cos,
            sin,
            woa,
            soa,
            wob,
            sob,
            kv_gamma,
            wkv,
            skv,
            window_slots,
            window_ranges,
            cmp_lengths,
            window_table,
            cu_q,
            used_q,
            used_win,
            query_meta,
            out,
            fp32,
            bf16,
            fp8,
            e8,
            int32,
            byte,
            batch_count,
        )
