# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


# fmt: off

"""Candidate/PA preparation, fused score and stable TopK phases."""


import cannbotdsl as cbd
import cannbotdsl.reg as reg

from .reindex_runtime import (BF16_NEG_INF_BITS, CANDIDATE_BLOCK_SIZE, CANDIDATE_CAPACITY, INT32_BYTES,
                              METADATA_UB_FRACTION, PA_KEY_BLOCK_BYTES, PA_RECORD_BYTES, PA_SCALE_BLOCK_BYTES,
                              SCORE_TILE_TOKENS, SIMT_THREADS, VECTOR_SUBBLOCKS, Buffer, RingBuffer)


class CandidatePhase:
    def __init__(self, rows, batch, length, cube_cores):
        self.vector_blocks = cube_cores * VECTOR_SUBBLOCKS
        self.rows, self.batch, self.length = rows, batch, length
        self.seq = rows // batch
        self.padded = (
            (length + SCORE_TILE_TOKENS - 1) // SCORE_TILE_TOKENS * (SCORE_TILE_TOKENS // CANDIDATE_BLOCK_SIZE))
        # Keep the original fast path when all metadata fits a small UB share.
        # Larger batches use fixed-size row-local loads; no batch limit is added.
        self.bulk_metadata = (2 * (batch + 1) + 2 * batch) * INT32_BYTES <= cbd.get_mem_size("ub"
                              ) // METADATA_UB_FRACTION
        self.boundary_count = batch + 1 if self.bulk_metadata else 2
        self.length_count = batch if self.bulk_metadata else 1

    @cbd.jit
    def bind_rows(self, rows):
        """Rebind the row loop and the per-batch span from a runtime T."""
        self.rows = rows
        self.seq = rows // self.batch

    @cbd.jit
    def phase(self, candidates: cbd.Tensor, counts: cbd.Tensor, cuq: cbd.Tensor, cuk: cbd.Tensor, usedq: cbd.Tensor,
              usedk: cbd.Tensor, mask: cbd.Tensor, visible: cbd.Tensor):
        candidate_ch = RingBuffer(cbd.MemLoc.UB, (CANDIDATE_CAPACITY,), cbd.dtypes.int32, depth=1)
        count_ch = RingBuffer(cbd.MemLoc.UB, (1,), cbd.dtypes.int32, depth=1)
        # Padded mask storage permits aligned B8->B16 unpack loads at offset 0.
        # Register gathers only select the 32 valid expanded entries.
        mask_ch = RingBuffer(cbd.MemLoc.UB, (self.padded,), cbd.dtypes.uint8, depth=1)
        visible_ch = RingBuffer(cbd.MemLoc.UB, (1,), cbd.dtypes.int32, depth=1)
        cuq_ub = Buffer(cbd.MemLoc.UB, (self.boundary_count,), cbd.dtypes.int32)
        cuk_ub = Buffer(cbd.MemLoc.UB, (self.boundary_count,), cbd.dtypes.int32)
        usedq_ub = Buffer(cbd.MemLoc.UB, (self.length_count,), cbd.dtypes.int32)
        usedk_ub = Buffer(cbd.MemLoc.UB, (self.length_count,), cbd.dtypes.int32)
        if cbd.const_expr(self.bulk_metadata):
            cbd.mem_copy(cuq_ub, cuq)
            cbd.mem_copy(cuk_ub, cuk)
            cbd.mem_copy(usedq_ub, usedq)
            cbd.mem_copy(usedk_ub, usedk)
        for row in range(cbd.get_block_idx() * VECTOR_SUBBLOCKS + cbd.get_subblock_id(), self.rows, self.vector_blocks):
            if cbd.const_expr(not self.bulk_metadata):
                batch_index = row // self.seq
                cbd.mem_copy(cuq_ub, cuq.flatten()[batch_index:batch_index + 2,])
                cbd.mem_copy(cuk_ub, cuk.flatten()[batch_index:batch_index + 2,])
                cbd.mem_copy(usedq_ub, usedq.flatten()[batch_index:batch_index + 1,])
                cbd.mem_copy(usedk_ub, usedk.flatten()[batch_index:batch_index + 1,])
            cbd.mem_copy(candidate_ch.next_write(), cbd.tile_slice(candidates.flatten(), (CANDIDATE_CAPACITY,), (row,)))
            cbd.mem_copy(count_ch.next_write(), cbd.tile_slice(counts.flatten(), (1,), (row,)))
            row_candidates = candidate_ch.next_read()
            row_count = count_ch.next_read()
            row_mask = mask_ch.next_write()
            row_visible = visible_ch.next_write()
            with cbd.vf(mode="simt", thread=SIMT_THREADS):
                tid = cbd.dtypes.int32(cbd.simt.thread_idx()[0])
                batch = cbd.dtypes.int32(row // self.seq)
                local = cbd.dtypes.int32(row % self.seq)
                if cbd.const_expr(self.bulk_metadata):
                    metadata_batch = batch
                else:
                    metadata_batch = cbd.dtypes.int32(0)
                # tid//256 is zero for this 256-thread VF.
                for pos in range(tid, self.padded, SIMT_THREADS):
                    row_mask[pos] = cbd.dtypes.uint8(tid // SIMT_THREADS)
                if tid == 0:
                    limit = cbd.dtypes.int32(0)
                    if ((cuq_ub[metadata_batch] == batch * self.seq)
                        and (cuq_ub[metadata_batch + 1] == (batch + 1) * self.seq)
                        and (cuk_ub[metadata_batch] == batch * self.length)
                        and (cuk_ub[metadata_batch + 1] == (batch + 1) * self.length)
                        and (usedq_ub[metadata_batch] >= 0) and (usedq_ub[metadata_batch] <= self.seq)
                        and (usedk_ub[metadata_batch] >= 0) and (usedk_ub[metadata_batch] <= self.length)
                        and (local < usedq_ub[metadata_batch])):
                        limit = usedk_ub[metadata_batch] - usedq_ub[metadata_batch] + local + 1
                        if limit < 0:
                            limit = cbd.dtypes.int32(0)
                    row_visible[0] = limit
            # One byte per eight-token block. Separate VF orders clear before scatter.
            with cbd.vf(mode="simt", thread=SIMT_THREADS):
                tid = cbd.dtypes.int32(cbd.simt.thread_idx()[0])
                count = row_count[0]
                if (count >= 0) and (count <= CANDIDATE_CAPACITY):
                    for ci in range(tid, count, SIMT_THREADS):
                        block = row_candidates[ci]
                        if (block >= 0) and (block < (self.length + CANDIDATE_BLOCK_SIZE - 1) // CANDIDATE_BLOCK_SIZE):
                            row_mask[block] = cbd.dtypes.uint8(tid // SIMT_THREADS + 1)
            cbd.mem_copy(cbd.tile_slice(mask.flatten(), (self.padded,), (row,)), mask_ch.next_read())
            cbd.mem_copy(cbd.tile_slice(visible, (1,), (row,)), visible_ch.next_read())


class PaReadPhase:
    def __init__(self, batch, length, page_size, cube_cores):
        self.vector_blocks = cube_cores * VECTOR_SUBBLOCKS
        self.batch = batch
        self.page_size = page_size
        self.pages = length // page_size
        self.blocks = page_size // CANDIDATE_BLOCK_SIZE

    @cbd.jit
    def phase(self, packed: cbd.Tensor, table: cbd.Tensor, usedk: cbd.Tensor, outk: cbd.Tensor, outs: cbd.Tensor):
        page = Buffer(cbd.MemLoc.UB, (self.blocks, PA_RECORD_BYTES), cbd.dtypes.uint8)
        keys = outk.view((self.batch * self.pages, self.blocks, PA_KEY_BLOCK_BYTES))
        scales = outs.view((self.batch * self.pages, self.blocks, PA_SCALE_BLOCK_BYTES))
        for task in range(cbd.get_block_idx() * VECTOR_SUBBLOCKS + cbd.get_subblock_id(), self.batch * self.pages,
                          self.vector_blocks):
            batch = task // self.pages
            logical = task % self.pages
            if logical * self.page_size < usedk[batch]:
                physical = cbd.dtypes.int64(table[batch, logical])
                cbd.mem_copy(page, packed[physical:physical + 1, 0:self.blocks, 0:PA_RECORD_BYTES].view(
                             (self.blocks, PA_RECORD_BYTES)))
            else:
                with cbd.vf(mode="simt", thread=SIMT_THREADS):
                    tid = cbd.dtypes.int32(cbd.simt.thread_idx()[0])
                    for pos in range(tid, self.blocks * PA_RECORD_BYTES, SIMT_THREADS):
                        page[pos // PA_RECORD_BYTES, pos % PA_RECORD_BYTES] = cbd.dtypes.uint8(tid // SIMT_THREADS)
            cbd.mem_copy(keys[task:task + 1, 0:self.blocks, 0:PA_KEY_BLOCK_BYTES].view(
                         (self.blocks, PA_KEY_BLOCK_BYTES)), page[0:self.blocks, 0:PA_KEY_BLOCK_BYTES])
            cbd.mem_copy(scales[task:task + 1, 0:self.blocks, 0:PA_SCALE_BLOCK_BYTES].view(
                         (self.blocks, PA_SCALE_BLOCK_BYTES)),
                         page[0:self.blocks, PA_KEY_BLOCK_BYTES:PA_RECORD_BYTES])


class LongPaReadPhase:
    def __init__(self, rows, batch, page_size, pages, cube_cores):
        self.rows, self.seq, self.batch = rows, rows // batch, batch
        self.page_size, self.pages = page_size, pages
        self.page_blocks = page_size // CANDIDATE_BLOCK_SIZE
        self.vector_blocks = cube_cores * VECTOR_SUBBLOCKS

    @cbd.jit
    def bind_rows(self, rows):
        """Rebind the row loop and the per-batch span from a runtime T."""
        self.rows = rows
        self.seq = rows // self.batch

    @cbd.jit
    def phase(self, candidates, counts, cuq, usedq, usedk, packed, table, outk, outs, mask, visible, mapping, score):
        work = Buffer(cbd.MemLoc.UB, (CANDIDATE_CAPACITY,), cbd.dtypes.int32)
        share_flags = Buffer(cbd.MemLoc.UB, (32,), cbd.dtypes.int32)
        order_flags = Buffer(cbd.MemLoc.UB, (68,), cbd.dtypes.int32)
        clear_score = RingBuffer(
            cbd.MemLoc.UB, (CANDIDATE_CAPACITY * CANDIDATE_BLOCK_SIZE,), cbd.dtypes.bfloat16, depth=1)
        for row in range(cbd.get_block_idx() * VECTOR_SUBBLOCKS + cbd.get_subblock_id(), self.rows, self.vector_blocks):
            batch = row // self.seq
            local = row % self.seq
            with cbd.vf(mode="simt", thread=1024):
                lane = cbd.dtypes.int32(cbd.simt.thread_idx()[0])
                count = counts[row, 0]
                for i in range(lane, CANDIDATE_CAPACITY, 1024):
                    key = cbd.dtypes.int32(2147483647)
                    if count >= 0 and count <= CANDIDATE_CAPACITY and i < count:
                        block = candidates[row, 0, i]
                        if block >= 0 and block < self.pages * self.page_blocks:
                            key = block
                    work[i] = key
                cbd.simt.syncthreads()
                bad_shared = cbd.dtypes.int32(0)
                if count != counts[row ^ 1, 0]:
                    bad_shared = cbd.dtypes.int32(1)
                for idx in range(lane, CANDIDATE_CAPACITY, 1024):
                    if idx < count:
                        if work[idx] != candidates[row ^ 1, 0, idx]:
                            bad_shared = cbd.dtypes.int32(1)
                warp_shared = cbd.simt.reduce_max(bad_shared)
                if lane % 32 == 0:
                    share_flags[lane // 32] = warp_shared
                cbd.simt.syncthreads()
                if lane < 32:
                    shared = cbd.simt.reduce_max(share_flags[lane])
                    if lane == 0:
                        order_flags[66] = shared
                cbd.simt.syncthreads()
                if lane == 0:
                    mapping[row, CANDIDATE_CAPACITY] = cbd.dtypes.int32(1) - order_flags[66]
                bad_asc = cbd.dtypes.int32(0)
                bad_desc = cbd.dtypes.int32(0)
                for idx in range(lane, CANDIDATE_CAPACITY - 1, 1024):
                    if idx + 1 < count:
                        if work[idx] > work[idx + 1]:
                            bad_asc = cbd.dtypes.int32(1)
                        if work[idx] < work[idx + 1]:
                            bad_desc = cbd.dtypes.int32(1)
                warp_asc = cbd.simt.reduce_max(bad_asc)
                warp_desc = cbd.simt.reduce_max(bad_desc)
                if lane % 32 == 0:
                    order_flags[lane // 32] = warp_asc
                    order_flags[32 + lane // 32] = warp_desc
                cbd.simt.syncthreads()
                if lane < 32:
                    all_asc = cbd.simt.reduce_max(order_flags[lane])
                    all_desc = cbd.simt.reduce_max(order_flags[lane + 32])
                    if lane == 0:
                        order_flags[64] = all_asc
                        order_flags[65] = all_desc
                cbd.simt.syncthreads()
                if order_flags[64] != 0:
                    if order_flags[65] == 0:
                        for idx in range(lane, count // 2, 1024):
                            other = count - idx - 1
                            tmp = work[idx]
                            work[idx] = work[other]
                            work[other] = tmp
                        cbd.simt.syncthreads()
                    else:
                        for level in cbd.range_constexpr(1, 12):
                            if count > (1 << (level - 1)):
                                for step in cbd.range_constexpr(max(0, level - 5)):
                                    stride = 1 << (level - step - 1)
                                    lo = lane // stride * (2 * stride) + lane % stride
                                    hi = lo + stride
                                    a = work[lo]
                                    b = work[hi]
                                    if ((lo // (1 << level)) % 2 == 0 and a > b) or (
                                        (lo // (1 << level)) % 2 != 0 and a < b):
                                        work[lo] = b
                                        work[hi] = a
                                    cbd.simt.syncthreads()
                                v0 = work[lane]
                                v1 = work[lane + 1024]
                                for step in cbd.range_constexpr(min(level, 5)):
                                    stride = 1 << (min(level, 5) - step - 1)
                                    p0 = cbd.simt.shfl_xor(v0, stride)
                                    p1 = cbd.simt.shfl_xor(v1, stride)
                                    low0 = ((lane // (1 << level)) % 2 == 0) == ((lane // stride) % 2 == 0)
                                    low1 = (((lane + 1024) // (1 << level)) % 2 == 0) == (
                                            ((lane + 1024) // stride) % 2 == 0)
                                    if (low0 and p0 < v0) or ((not low0) and p0 > v0):
                                        v0 = p0
                                    if (low1 and p1 < v1) or ((not low1) and p1 > v1):
                                        v1 = p1
                                work[lane] = v0
                                work[lane + 1024] = v1
                                cbd.simt.syncthreads()
                if lane == 0:
                    visible[row] = cbd.dtypes.int32(CANDIDATE_CAPACITY * CANDIDATE_BLOCK_SIZE)
                limit = cbd.dtypes.int32(0)
                qlen = usedq[batch]
                klen = usedk[batch]
                if cuq[batch] == batch * self.seq and cuq[batch + 1] == (batch + 1) * self.seq:
                    if local < qlen and qlen <= self.seq and klen <= self.pages * self.page_size:
                        limit = klen - qlen + local + 1
                for slot in range(lane, CANDIDATE_CAPACITY, 1024):
                    logical = work[slot]
                    live = cbd.dtypes.int32(0)
                    if logical != 2147483647 and logical * CANDIDATE_BLOCK_SIZE < limit:
                        unique = True
                        if slot > 0:
                            unique = logical != work[slot - 1]
                        if unique:
                            live = limit - logical * CANDIDATE_BLOCK_SIZE
                            if live > CANDIDATE_BLOCK_SIZE:
                                live = cbd.dtypes.int32(CANDIDATE_BLOCK_SIZE)
                    mask[row, slot] = cbd.dtypes.uint8(live)
                    mapping[row, slot] = logical

            cleared = clear_score.next_write()
            with cbd.vf(mode="simd"):
                m16 = reg.full_mask(elem_bits=16)
                value = reg.vreinterpret(reg.vdups(BF16_NEG_INF_BITS, cbd.dtypes.uint16, mask=m16), cbd.dtypes.bfloat16)
                for chunk in range(CANDIDATE_CAPACITY * CANDIDATE_BLOCK_SIZE // 128):
                    reg.vstore(cleared, chunk * 128, value, m16)
            cbd.mem_copy(cbd.tile_slice(score, (1, CANDIDATE_CAPACITY * CANDIDATE_BLOCK_SIZE), (row, 0)),
                         clear_score.next_read().view((1, CANDIDATE_CAPACITY * CANDIDATE_BLOCK_SIZE)))

    @cbd.jit
    def gather(self, packed, table, outk, outs, mask, mapping, counts, first_tile, last_tile):
        keys = outk.view(dtype=cbd.dtypes.uint64).view((self.rows, CANDIDATE_CAPACITY, PA_KEY_BLOCK_BYTES // 8))
        scales = outs.view((self.rows, CANDIDATE_CAPACITY, PA_SCALE_BLOCK_BYTES)).view(dtype=cbd.dtypes.uint64)
        source = packed.view(dtype=cbd.dtypes.uint64)
        for task in range(cbd.get_block_idx() * VECTOR_SUBBLOCKS + cbd.get_subblock_id(),
                          self.rows * (last_tile - first_tile), self.vector_blocks):
            task_row = task // (last_tile - first_tile)
            row = (task_row % (self.rows // 2)) * 2 + task_row // (self.rows // 2)
            tile = first_tile + task % (last_tile - first_tile)
            batch = row // self.seq
            if (tile * 32 < counts[row, 0] and counts[row, 0] <= CANDIDATE_CAPACITY
                and (row % 2 == 0 or mapping[row, CANDIDATE_CAPACITY] == 0)):
                with cbd.vf(mode="simt", thread=1024):
                    tid = cbd.dtypes.int32(cbd.simt.thread_idx()[0])
                    slot = cbd.dtypes.int32(tile * 32) + tid // 32
                    logical = mapping[row, slot]
                    live = cbd.dtypes.int32(mask[row, slot])
                    if mapping[row, CANDIDATE_CAPACITY] != 0:
                        other_live = cbd.dtypes.int32(mask[row ^ 1, slot])
                        if other_live > live:
                            live = other_live
                    physical = cbd.dtypes.int64(0)
                    within = cbd.dtypes.int32(0)
                    if live > 0:
                        physical = cbd.dtypes.int64(table[batch, logical // self.page_blocks])
                        within = logical % self.page_blocks
                    for j in range(tid % 32, PA_KEY_BLOCK_BYTES // 8, 32):
                        val = cbd.dtypes.uint64(0)
                        if live > 0:
                            val = source[physical, within, j]
                        keys[row, slot, j] = val
                    if tid % 32 < PA_SCALE_BLOCK_BYTES // 8:
                        val = cbd.dtypes.uint64(0)
                        if live > 0:
                            val = source[physical, within, PA_KEY_BLOCK_BYTES // 8 + tid % 32]
                        scales[row, slot, tid % 32] = val


class TailScorePhase:
    """Consume repository-native packed MXFP4 Q/K and E8M0 group scales."""

    def __init__(self, rows, batch, length, cube_cores, compact=False, long_shared=False):
        self.long_shared = long_shared
        self.compact = compact
        # Long PA uses fixed compact capacity; the live-count mask already
        # includes candidate validity and causal/final-page bounds.
        # Cold-L2 profiles favor this epilogue for T=6; T=8 retains the
        # validated SIMT mask path. Other T use the conservative path.
        self.inline_mask = compact and length == CANDIDATE_CAPACITY * CANDIDATE_BLOCK_SIZE and rows == 6
        self.cube_m = 64
        self.vector_n = SCORE_TILE_TOKENS
        self.core_count = cube_cores
        self.n = SCORE_TILE_TOKENS
        self.rows = rows
        self.batch = batch
        self.seq = rows // batch
        self.length = length
        self.ntiles = (length + self.n - 1) // self.n

    @cbd.jit
    def bind_rows(self, rows):
        """Rebind the row schedule from a runtime T.

        Long PA scores one per-query candidate set, so its "batch" count is
        the token count itself. ``inline_mask`` is a compile-time choice and
        stays as constructed.
        """
        self.rows = rows
        if cbd.const_expr(self.compact):
            self.batch = rows
        self.seq = rows // self.batch

    @cbd.jit
    def phase(self, q_address, qs: cbd.Tensor, k_address, ks: cbd.Tensor, w: cbd.Tensor, mask: cbd.Tensor,
              visible: cbd.Tensor, out: cbd.Tensor, counts=None, mapping=None):
        q = cbd.make_tensor(cbd.tensor.make_pointer(cbd.dtypes.fp4x2_e2m1, cbd.dtypes.int64(q_address), cbd.MemLoc.GM),
                            cbd.make_layout((self.rows * 32, 128), stride=(128, 1)))
        k = cbd.make_tensor(
            cbd.tensor.make_pointer(cbd.dtypes.fp4x2_e2m1, cbd.dtypes.int64(k_address), cbd.MemLoc.GM),
            cbd.make_layout(((self.rows if self.long_shared else self.batch) * self.length, 128), stride=(128, 1)))
        qs = qs.view(dtype=cbd.dtypes.float8_e8m0)
        ks = ks.view(dtype=cbd.dtypes.float8_e8m0)

        q_l1 = RingBuffer(cbd.MemLoc.L1, (self.cube_m, 128), cbd.dtypes.fp4x2_e2m1, depth=1, data_format="nz")
        k_l1 = RingBuffer(cbd.MemLoc.L1, (self.n, 128), cbd.dtypes.fp4x2_e2m1, depth=2, data_format="nz")
        q_scale_l1 = Buffer(cbd.MemLoc.L1, (self.cube_m, 4), cbd.dtypes.float8_e8m0, data_format="zn")
        k_scale_l1 = RingBuffer(cbd.MemLoc.L1, (4, self.n), cbd.dtypes.float8_e8m0, depth=2, data_format="nz")
        l0a = RingBuffer(cbd.MemLoc.L0A, (self.cube_m, 128), cbd.dtypes.fp4x2_e2m1, depth=1)
        l0b = RingBuffer(cbd.MemLoc.L0B, (self.n, 128), cbd.dtypes.fp4x2_e2m1, depth=2, data_format="nz")
        l0c = RingBuffer(cbd.MemLoc.L0C, (self.cube_m, self.n), cbd.dtypes.float32, depth=2)
        qk_handoff = RingBuffer(cbd.MemLoc.UB, (32, self.vector_n), cbd.dtypes.bfloat16, depth=2)
        weights_ch = RingBuffer(cbd.MemLoc.UB, (1, 32), cbd.dtypes.bfloat16, depth=1)
        mask_ch = RingBuffer(
            cbd.MemLoc.UB, (1, 256 if self.inline_mask else self.vector_n // 8), cbd.dtypes.uint8, depth=2)
        out_ch = RingBuffer(cbd.MemLoc.UB, (1, self.vector_n), cbd.dtypes.bfloat16, depth=2)
        visible_ch = RingBuffer(cbd.MemLoc.UB, (8,), cbd.dtypes.int32, depth=1)
        neg_inf = Buffer(cbd.MemLoc.UB, (1,), cbd.dtypes.bfloat16)

        block = cbd.get_block_idx()
        sub = cbd.get_subblock_id()
        # A 64-row MX tile holds the two adjacent queries. Equal candidate
        # prefixes share K and emit both rows. Different prefixes execute a
        # separate task per query and publish only its matching Vector half.
        work_rows = self.rows if self.compact else self.rows // 2
        for task in range(block, work_rows * 8, self.core_count):
            part = task % 8
            if cbd.const_expr(self.compact):
                task_group = task // 8
                task_row = (task_group % (self.rows // 2)) * 2 + task_group // (self.rows // 2)
                shared_pair = mapping[task_row, CANDIDATE_CAPACITY] != 0
                row = task_row
                if shared_pair:
                    row = (task_row // 2) * 2 + sub
                qg = task_row // 2
            else:
                qg = task // 8
                row = qg * 2 + sub
            enabled = True
            if cbd.const_expr(self.compact):
                enabled = (not shared_pair) or task_row % 2 == 0
            if cbd.const_expr(self.long_shared):
                enabled = mapping[row, CANDIDATE_CAPACITY] != 0
            if cbd.const_expr(self.compact or self.long_shared):
                # Skip before acquiring any ring buffer when this partition has
                # no tiles; otherwise later tasks can observe an unconsumed slot.
                count = counts[row, 0]
                enabled = (enabled and count > part * (self.n // CANDIDATE_BLOCK_SIZE) and count <= CANDIDATE_CAPACITY)
            if enabled:
                cbd.mem_copy(q_l1.next_write(), cbd.tile_slice(q, (self.cube_m, 128), (qg, 0)))
                cbd.mem_copy(q_scale_l1, cbd.tile_slice(qs, (self.cube_m, 2, 2), (qg, 0, 0)).flatten(-2, -1))
                cbd.mem_copy(l0a.next_write(), q_l1.next_read(), options=cbd.copy_options(mx_scale=q_scale_l1))
                a = l0a.next_read()
                cbd.mem_copy(weights_ch.next_write(), cbd.tile_slice(w, (1, 32), (row, 0)))
                weights = weights_ch.next_read()
                cbd.mem_copy(visible_ch.next_write(), visible[row:row + 1,])
                limit = visible_ch.next_read()
                batch = row // self.seq
                if cbd.const_expr(self.compact):
                    batch = task_row
                if cbd.const_expr(self.long_shared):
                    batch = batch * 2
                active_tiles = self.ntiles
                if cbd.const_expr(self.compact or self.long_shared):
                    active_tiles = (counts[row, 0] + self.n // CANDIDATE_BLOCK_SIZE - 1) // (
                                    self.n // CANDIDATE_BLOCK_SIZE)
                for nt in range(part, active_tiles, 8):
                    begin = batch * self.length + nt * self.n
                    end = batch * self.length + min((nt + 1) * self.n, self.length)
                    cbd.mem_copy(k_l1.next_write(), k[begin:end, 0:128])
                    cbd.mem_copy(k_scale_l1.next_write(), ks[begin:end, 0:2, 0:2].flatten(-2, -1).permute(1, 0))
                    cbd.mem_copy(l0b.next_write(), k_l1.next_read(),
                                 options=cbd.copy_options(mx_scale=k_scale_l1.next_read()))
                    c = l0c.next_write()
                    cbd.matmul(c, a, l0b.next_read(), init=True, mx_mode=True)
                    cv_write = qk_handoff.next_write()
                    cbd.mem_copy(
                        cv_write, cbd.tile_slice(c, (32, self.n), (0, 0)), options=cbd.copy_options(dst_subblock=0))
                    cbd.mem_copy(
                        cv_write, cbd.tile_slice(c, (32, self.n), (1, 0)), options=cbd.copy_options(dst_subblock=1))
                    scores = qk_handoff.next_read()
                    mask_write = mask_ch.next_write()
                    cbd.mem_copy(
                        mask_write[0:1, 0 : self.vector_n // 8],
                        cbd.tile_slice(mask, (1, self.vector_n // 8), (row, nt * (self.n // self.vector_n) + 0)))
                    validmask = mask_ch.next_read()
                    dest = out_ch.next_write()
                    with cbd.vf(mode="simd"):
                        m16 = reg.update_mask(128, elem_bits=16)[0]
                        zero = reg.vdups(0.0, cbd.dtypes.bfloat16, mask=m16)
                        reg.vstore(neg_inf, 0, reg.vreinterpret(
                                   reg.vdups(BF16_NEG_INF_BITS, cbd.dtypes.uint16, mask=m16), cbd.dtypes.bfloat16),
                                   reg.update_mask(1, elem_bits=16)[0])
                        for vecpart in range(self.vector_n // 128):
                            acc = zero
                            for h in range(32):
                                z = reg.vload(scores, h * self.vector_n + vecpart * 128)
                                wt = reg.vload_broadcast(weights, h)
                                z = reg.vmax(z, zero, mask=m16)
                                acc = reg.vmadd(z, wt, acc, mask=m16)
                            if cbd.const_expr(self.inline_mask):
                                packed_live = reg.vload_unpack(validmask, 0, unpack_mode=reg.UnpackMode.B8_TO_B16)
                                positions = reg.varange(0, cbd.dtypes.uint16)
                                block_index = reg.vadd(reg.vshr(positions, 3, mask=m16),
                                                       reg.vdups(vecpart * 16, cbd.dtypes.uint16, mask=m16), mask=m16)
                                live = reg.vgather_reg(packed_live, block_index)
                                within = reg.vbitwise_and(
                                    positions, reg.vdups(7, cbd.dtypes.uint16, mask=m16), mask=m16)
                                negative_inf = reg.vreinterpret(
                                    reg.vdups(BF16_NEG_INF_BITS, cbd.dtypes.uint16, mask=m16), cbd.dtypes.bfloat16)
                                acc = reg.vselect(acc, negative_inf, cond_mask=reg.vlt(within, live, mask=m16))
                            reg.vstore(dest, vecpart * 128, acc, m16)
                        reg.vmem_bar("vst_vld")
                    if cbd.const_expr(not self.inline_mask):
                        with cbd.vf(mode="simt", thread=self.vector_n):
                            tid = cbd.dtypes.int32(cbd.simt.thread_idx()[0])
                            pos = cbd.dtypes.int32(nt * self.n) + tid
                            if tid < self.vector_n:
                                if pos >= limit[0]:
                                    dest[0, tid] = neg_inf[0]
                                if pos >= self.length:
                                    dest[0, tid] = neg_inf[0]
                                if cbd.const_expr(self.compact or self.long_shared):
                                    if tid % CANDIDATE_BLOCK_SIZE >= cbd.dtypes.int32(
                                        validmask[0, tid // CANDIDATE_BLOCK_SIZE]):
                                        dest[0, tid] = neg_inf[0]
                                else:
                                    if cbd.dtypes.int32(validmask[0, tid // 8]) == 0:
                                        dest[0, tid] = neg_inf[0]
                    computed = out_ch.next_read()
                    if cbd.const_expr(self.compact):
                        if shared_pair or sub == row % 2:
                            cbd.mem_copy(cbd.tile_slice(out, (1, self.n), (row, nt)), computed)
                    else:
                        cbd.mem_copy(cbd.tile_slice(out, (1, self.n), (row, nt)), computed)


BF16_SIGN_BIT = 1 << 15
UINT16_MAX = (1 << 16) - 1
BF16_MAGNITUDE_MASK = BF16_SIGN_BIT - 1


class TailTopkPhase:
    def __init__(self, rows, length, topk, cube_cores, remap=False):
        self.remap = remap
        self.vector_blocks = cube_cores * VECTOR_SUBBLOCKS
        self.rows = rows
        self.length = length
        self.topk = topk

    @cbd.jit
    def bind_rows(self, rows):
        """Rebind the row loop bound from a runtime token count."""
        self.rows = rows

    @cbd.jit
    def phase(self, x: cbd.Tensor, out: cbd.Tensor, mapping=None, counts=None):
        ch_x = RingBuffer(cbd.MemLoc.UB, (self.length,), cbd.dtypes.bfloat16, depth=1)
        ties = Buffer(cbd.MemLoc.UB, (self.length,), cbd.dtypes.uint16)
        countbuf = Buffer(cbd.MemLoc.UB, (64,), cbd.dtypes.uint32)
        meta = Buffer(cbd.MemLoc.UB, (128,), cbd.dtypes.uint16)
        ch_keys = Buffer(cbd.MemLoc.UB, (self.length,), cbd.dtypes.uint16)
        ch_indices = Buffer(cbd.MemLoc.UB, (self.topk,), cbd.dtypes.uint16)
        ch_output = RingBuffer(cbd.MemLoc.UB, (self.topk,), cbd.dtypes.int32, depth=1)
        for row in range(cbd.get_block_idx() * VECTOR_SUBBLOCKS + cbd.get_subblock_id(), self.rows, self.vector_blocks):
            live_length = self.length
            if cbd.const_expr(self.remap):
                active_count = counts[row, 0]
                if active_count < 0 or active_count > CANDIDATE_CAPACITY:
                    active_count = cbd.dtypes.int32(0)
                live_length = ((active_count * CANDIDATE_BLOCK_SIZE + 255) // 256) * 256
                live_length = min(self.length, max(live_length, ((self.topk + 255) // 256) * 256))
            cbd.mem_copy(ch_x.next_write(), cbd.tile_slice(x, (self.length,), (row,)))
            xx = ch_x.next_read()
            keys = ch_keys
            indices = ch_indices
            outub = ch_output.next_write()
            with cbd.vf(mode="simd"):
                m16 = reg.full_mask(elem_bits=16)
                m8 = reg.full_mask(elem_bits=8)
                zero = reg.vdups(0, cbd.dtypes.uint16, mask=m16)
                sign = reg.vdups(BF16_SIGN_BIT, cbd.dtypes.uint16, mask=m16)
                full = reg.vdups(UINT16_MAX, cbd.dtypes.uint16, mask=m16)
                mag = reg.vdups(BF16_MAGNITUDE_MASK, cbd.dtypes.uint16, mask=m16)
                high = zero
                threshold = zero
                for digit in cbd.range_constexpr(2):
                    c0 = zero
                    c1 = zero
                    for part in range(live_length // 256):
                        if cbd.const_expr(digit == 0):
                            ra = reg.vreinterpret_lanes(reg.vload(xx, part * 256), cbd.dtypes.uint16)
                            rb = reg.vreinterpret_lanes(reg.vload(xx, part * 256 + 128), cbd.dtypes.uint16)
                            a = reg.vselect(reg.vbitwise_xor(ra, sign, mask=m16), reg.vsub(full, ra, mask=m16),
                                            cond_mask=reg.vlt(ra, sign, mask=m16))
                            b = reg.vselect(reg.vbitwise_xor(rb, sign, mask=m16), reg.vsub(full, rb, mask=m16),
                                            cond_mask=reg.vlt(rb, sign, mask=m16))
                            a = reg.vselect(
                                sign, a, cond_mask=reg.veqs(reg.vbitwise_and(ra, mag, mask=m16), 0, mask=m16))
                            b = reg.vselect(
                                sign, b, cond_mask=reg.veqs(reg.vbitwise_and(rb, mag, mask=m16), 0, mask=m16))
                            reg.vstore(keys, part * 256, a, m16)
                            reg.vstore(keys, part * 256 + 128, b, m16)
                            lo, hi = reg.vdeinterleave(reg.vreinterpret_lanes(a, cbd.dtypes.uint8),
                                                       reg.vreinterpret_lanes(b, cbd.dtypes.uint8))
                            vals = hi
                        else:
                            a = reg.vload(keys, part * 256)
                            b = reg.vload(keys, part * 256 + 128)
                            ah = reg.vshr(a, 8, mask=m16)
                            bh = reg.vshr(b, 8, mask=m16)
                            a = reg.vselect(zero, a, cond_mask=reg.vlt(ah, high, mask=m16))
                            b = reg.vselect(zero, b, cond_mask=reg.vlt(bh, high, mask=m16))
                            a = reg.vselect(full, a, cond_mask=reg.vgt(ah, high, mask=m16))
                            b = reg.vselect(full, b, cond_mask=reg.vgt(bh, high, mask=m16))
                            lo, hi = reg.vdeinterleave(reg.vreinterpret_lanes(a, cbd.dtypes.uint8),
                                                       reg.vreinterpret_lanes(b, cbd.dtypes.uint8))
                            vals = lo
                        c0 = reg.vhistogram_accumulate(c0, vals, mask=m8, bin=0)
                        c1 = reg.vhistogram_accumulate(c1, vals, mask=m8, bin=1)
                    bins0 = reg.varange(0, cbd.dtypes.uint16)
                    bins1 = reg.varange(128, cbd.dtypes.uint16)
                    wanted = reg.vdups(live_length - self.topk + 1, cbd.dtypes.uint16, mask=m16)
                    i0 = reg.vselect(bins0, full, cond_mask=reg.vge(c0, wanted, mask=m16))
                    i1 = reg.vselect(bins1, full, cond_mask=reg.vge(c1, wanted, mask=m16))
                    selected = reg.vdup(reg.vreduce_min(reg.vmin(i0, i1, mask=m16), mask=m16), mask=m16)
                    if cbd.const_expr(digit == 0):
                        high = selected
                        reg.vmem_bar("vst_vld")
                    else:
                        threshold = reg.vadd(reg.vshl(high, 8, mask=m16), selected, mask=m16)

                strict_count = zero
                ones = reg.vdups(1, cbd.dtypes.uint16, mask=m16)
                tie_ureg = reg.vsqueeze_and_storeunalign_init(ties)
                for part in range(live_length // 128):
                    k = reg.vload(keys, part * 128)
                    strict_count = reg.vadd(
                        strict_count, reg.vselect(ones, zero, cond_mask=reg.vgt(k, threshold, mask=m16)), mask=m16)
                    pos = reg.varange(part * 128, cbd.dtypes.uint16)
                    reg.vsqueeze_and_storeunalign(ties, 0, pos, tie_ureg, mask=reg.veq(k, threshold, mask=m16))
                reg.vsqueeze_and_storeunalign_finalize(ties, 0, tie_ureg)
                m32 = reg.full_mask()
                packed = reg.vreinterpret_lanes(strict_count, cbd.dtypes.uint32)
                paired = reg.vadd(
                    reg.vbitwise_and(packed, reg.vdups(UINT16_MAX, cbd.dtypes.uint32, mask=m32), mask=m32),
                    reg.vshr(packed, 16, mask=m32), mask=m32)
                reg.vstore(countbuf, 0, reg.vreduce_sum(paired, mask=m32), reg.update_mask(1)[0])
                reg.vstore(meta, 16, threshold, reg.update_mask(1, elem_bits=16)[0])
                reg.vmem_bar("vst_vld")
            with cbd.vf(mode="simt", thread=32):
                if cbd.simt.thread_idx()[0] == 0:
                    count = cbd.dtypes.int32(countbuf[0])
                    meta[32] = cbd.dtypes.uint16(self.length - 1) - ties[self.topk - count - 1]
            with cbd.vf(mode="simd"):
                m16 = reg.full_mask(elem_bits=16)
                full = reg.vdups(UINT16_MAX, cbd.dtypes.uint16, mask=m16)
                threshold = reg.vload_broadcast(meta, 16)
                revthreshold = reg.vload_broadcast(meta, 32)
                for part in range(self.topk // 128):
                    reg.vstore(indices, part * 128, full, m16)
                if cbd.const_expr(self.topk % 128 != 0):
                    reg.vstore(
                        indices, (self.topk // 128) * 128, full, reg.update_mask(self.topk % 128, elem_bits=16)[0])
                reg.vmem_bar("vst_vld")
                ureg = reg.vsqueeze_and_storeunalign_init(indices)
                for part in range(live_length // 128):
                    k = reg.vload(keys, part * 128)
                    pos = reg.varange(part * 128, cbd.dtypes.uint16)
                    rev = reg.vsub(reg.vdups(self.length - 1, cbd.dtypes.uint16, mask=m16), pos, mask=m16)
                    strict = reg.vgt(k, threshold, mask=m16)
                    eq = reg.veq(k, threshold, mask=m16)
                    tie = reg.mask_and(eq, reg.vge(rev, revthreshold, mask=m16), exec_mask=m16)
                    take = reg.mask_or(strict, tie, exec_mask=m16)
                    take = reg.mask_and(
                        take, reg.vgt(k, reg.vdups(127, cbd.dtypes.uint16, mask=m16), mask=m16), exec_mask=m16)
                    reg.vsqueeze_and_storeunalign(indices, 0, pos, ureg, mask=take)
                reg.vsqueeze_and_storeunalign_finalize(indices, 0, ureg)
                reg.vmem_bar("vst_vld")
                m32 = reg.full_mask()
                for part in range(self.topk // 64):
                    v = reg.vload_unpack(indices, part * 64, unpack_mode=reg.UnpackMode.B16_TO_B32)
                    z = reg.vreinterpret_lanes(v, cbd.dtypes.int32)
                    z = reg.vselect(
                        reg.vdups(-1, cbd.dtypes.int32, mask=m32), z, cond_mask=reg.veqs(z, 65535, mask=m32))
                    reg.vstore(outub, part * 64, z, m32)
            if cbd.const_expr(self.remap):
                with cbd.vf(mode="simt", thread=256):
                    for idx in range(cbd.simt.thread_idx()[0], self.topk, 256):
                        token = outub[idx]
                        if token >= 0:
                            outub[idx] = (mapping[row, token // CANDIDATE_BLOCK_SIZE] * CANDIDATE_BLOCK_SIZE
                                  + token % CANDIDATE_BLOCK_SIZE)
            cbd.mem_copy(cbd.tile_slice(out, (self.topk,), (row,)), ch_output.next_read())
