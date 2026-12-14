# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


# fmt: off

"""Publish safe physical indices and write slots before attention consumers.

Physical indices and slots are private cross-core metadata. Optional common
Query metadata is a separate public snapshot. Each AIV owns disjoint elements;
the caller's barrier publishes writes before downstream consumers use them.
"""

import cannbotdsl as cbd
import cannbotdsl.reg as reg


# A resource budget, not a limit on accepted page-table columns.
PAGE_TABLE_UB_COLUMNS = (32 * 1024) // 4


class AttentionSequenceFilter:
    def __init__(self, config, page_size, win_len, cmp_len, compressed_page_size=None):
        self.config = config
        self.page_size = page_size
        self.compressed_page_size = page_size if compressed_page_size is None else compressed_page_size
        self.win_len, self.cmp_len = win_len, cmp_len

    @cbd.jit
    def _query_details(self, tok, cu_q, used_q):
        cfg = self.config
        batch = cbd.dtypes.int64(0)
        start = cbd.dtypes.int64(0)
        end = cbd.dtypes.int64(0)
        if cbd.const_expr(cfg.has_cu_q):
            lo, hi = cbd.dtypes.int64(0), cbd.dtypes.int64(cfg.batches)
            while lo < hi:
                mid = (lo + hi) // 2
                if cbd.dtypes.int64(cu_q[mid + 1]) <= tok:
                    lo = mid + 1
                else:
                    hi = mid
            batch = min(lo, cfg.batches - 1)
            start = max(cbd.dtypes.int64(0), min(cbd.dtypes.int64(cu_q[batch]), cfg.tokens))
            end = max(start, min(cbd.dtypes.int64(cu_q[batch + 1]), cfg.tokens))
        else:
            batch = cbd.dtypes.int64(tok // (cfg.tokens // cfg.batches))
            start = batch * (cfg.tokens // cfg.batches)
            end = start + cfg.tokens // cfg.batches
        used = end - start
        if cbd.const_expr(cfg.has_used_q):
            used = max(cbd.dtypes.int64(0), min(cbd.dtypes.int64(used_q[batch]), used))
        active = cbd.dtypes.int32(0)
        if tok >= start and tok < start + used:
            active = cbd.dtypes.int32(1)
        return batch, start, end, used, active

    @cbd.jit
    def _query(self, tok, cu_q, used_q, query_meta=None):
        if cbd.const_expr(self.config.query_metadata_mode == "reuse"):
            original = cbd.dtypes.int64(query_meta[tok, 0])
            batch = max(cbd.dtypes.int64(0), min(original, self.config.batches - 1))
            active = cbd.dtypes.int32(query_meta[tok, 5])
            if original != batch:
                active = cbd.dtypes.int32(0)
        else:
            batch, start, end, used, active = self._query_details(tok, cu_q, used_q)
        return batch, active

    @cbd.jit
    def _mark_table_span(self, inputs, outputs, control, col_start, topk, last_index, page_shift):
        with cbd.vf(mode="simd"):
            mask = reg.full_mask(elem_bits=32)
            index = reg.vload(inputs, 0)
            cols = reg.vadds(reg.varange(0, cbd.dtypes.int32), cbd.dtypes.int32(col_start), mask=mask)
            valid = reg.mask_and(reg.vges(index, 0, mask=mask),
                                 reg.vles(index, cbd.dtypes.int32(last_index), mask=mask), exec_mask=mask)
            valid = reg.mask_and(valid, reg.vlts(cols, cbd.dtypes.int32(topk), mask=mask), exec_mask=mask)
            page_index = reg.vshr(index, page_shift, mask=mask)
            low = reg.vselect(page_index, reg.vdups(2147483647, cbd.dtypes.int32, mask=mask), cond_mask=valid)
            high = reg.vselect(page_index, reg.vdups(-1, cbd.dtypes.int32, mask=mask), cond_mask=valid)
            reg.vstore(control, 0, reg.vreduce_min(low, mask=mask), mask)
            reg.vstore(control, 64, reg.vreduce_max(high, mask=mask), mask)
            reg.vstore(outputs, 0, reg.vdups(-1, cbd.dtypes.int32, mask=mask), mask)
            reg.vmem_bar("vst_vld")

    @cbd.jit
    def _mark_segment_presence(self, inputs, control, col_start, topk, last_index, begin, end, page_shift):
        with cbd.vf(mode="simd"):
            mask = reg.full_mask(elem_bits=32)
            index = reg.vload(inputs, 0)
            cols = reg.vadds(reg.varange(0, cbd.dtypes.int32), cbd.dtypes.int32(col_start), mask=mask)
            valid = reg.mask_and(reg.vges(index, 0, mask=mask),
                                 reg.vles(index, cbd.dtypes.int32(last_index), mask=mask), exec_mask=mask)
            valid = reg.mask_and(valid, reg.vlts(cols, cbd.dtypes.int32(topk), mask=mask), exec_mask=mask)
            page_index = reg.vshr(index, page_shift, mask=mask)
            selected = reg.mask_and(valid, reg.vges(page_index, cbd.dtypes.int32(begin), mask=mask), exec_mask=mask)
            selected = reg.mask_and(selected, reg.vlts(page_index, cbd.dtypes.int32(end), mask=mask), exec_mask=mask)
            present = reg.vselect(reg.vdups(1, cbd.dtypes.int32, mask=mask), reg.vdups(0, cbd.dtypes.int32, mask=mask),
                                  cond_mask=selected)
            reg.vstore(control, 0, reg.vreduce_max(present, mask=mask), mask)
            reg.vmem_bar("vst_vld")

    @cbd.jit
    def _gather_table_segment(
        self, inputs, outputs, pages, col_start, topk, last_index, begin, end, cache_pages, page_shift):
        with cbd.vf(mode="simd"):
            mask = reg.full_mask(elem_bits=32)
            index = reg.vload(inputs, 0)
            cols = reg.vadds(reg.varange(0, cbd.dtypes.int32), cbd.dtypes.int32(col_start), mask=mask)
            valid = reg.mask_and(reg.vges(index, 0, mask=mask),
                                 reg.vles(index, cbd.dtypes.int32(last_index), mask=mask), exec_mask=mask)
            valid = reg.mask_and(valid, reg.vlts(cols, cbd.dtypes.int32(topk), mask=mask), exec_mask=mask)
            page_index = reg.vshr(index, page_shift, mask=mask)
            selected = reg.mask_and(valid, reg.vges(page_index, cbd.dtypes.int32(begin), mask=mask), exec_mask=mask)
            selected = reg.mask_and(selected, reg.vlts(page_index, cbd.dtypes.int32(end), mask=mask), exec_mask=mask)
            offset = reg.vselect(reg.vadds(page_index, -cbd.dtypes.int32(begin), mask=mask),
                                 reg.vdups(0, cbd.dtypes.int32, mask=mask), cond_mask=selected)
            page = reg.vgather(pages, reg.vreinterpret(offset, cbd.dtypes.uint32), mask=mask)
            valid = reg.mask_and(selected, reg.vges(page, 0, mask=mask), exec_mask=mask)
            valid = reg.mask_and(valid, reg.vlts(page, cbd.dtypes.int32(cache_pages), mask=mask), exec_mask=mask)
            physical = reg.vadd(
                reg.vshl(page, page_shift, mask=mask),
                reg.vbitwise_and(index, reg.vdups((1 << page_shift) - 1, cbd.dtypes.int32, mask=mask), mask=mask),
                mask=mask)
            result = reg.vselect(physical, reg.vdups(-1, cbd.dtypes.int32, mask=mask), cond_mask=valid)
            reg.vstore(outputs, 0, result, selected)
            reg.vmem_bar("vst_vld")

    @cbd.jit
    def _route_chunked_tile(
        self, inputs, outputs, pages, table, batch, col_start, topk, last_index, cache_pages, page_shift):
        control = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.int32, cbd.make_layout((2, 64)))
        # VF register/mask values stay within the corresponding jit step; only
        # Buffer contents and scalar segment bounds cross control-flow regions.
        self._mark_table_span(inputs, outputs, control, col_start, topk, last_index, page_shift)
        cbd.vec_sync_all()
        first = cbd.dtypes.int64(control[0, 0]) // pages.shape[1]
        stop = cbd.dtypes.int64(control[1, 0]) // pages.shape[1] + 1
        for segment in range(first, stop):
            begin = segment * pages.shape[1]
            end = begin + pages.shape[1]
            self._mark_segment_presence(inputs, control, col_start, topk, last_index, begin, end, page_shift)
            cbd.vec_sync_all()
            if cbd.dtypes.int32(control[0, 0]) != 0:
                cbd.mem_copy(pages, cbd.tile_slice(table, (1, pages.shape[1]), (batch, segment)))
                cbd.vec_sync_all()
                self._gather_table_segment(
                    inputs, outputs, pages, col_start, topk, last_index, begin, end, cache_pages, page_shift)
        cbd.vec_sync_all()

    @cbd.jit
    def _route_vector(self, indices, dst, lengths, used_kv, table, cu_q, used_q, vec_id, vec_num, cache_pages,
                      is_window, query_meta=None, tile_offset=0):
        cfg = self.config
        width = self.win_len if is_window else self.cmp_len
        page_size = self.page_size if is_window else self.compressed_page_size
        page_shift = 6 if page_size == 64 else 7
        has_used = cfg.has_used_win if is_window else cfg.has_used_cmp
        has_topk = cfg.has_win_topk if is_window else cfg.has_cmp_topk
        per_query = cfg.win_topk_per_query if is_window else cfg.cmp_topk_per_query
        capacity = table.shape[1] * page_size
        inputs = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.int32, cbd.make_layout((1, 64)))
        outputs = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.int32, cbd.make_layout((1, 64)))
        pages = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.int32, cbd.make_layout((1, 64)))
        for tile in range((vec_id + vec_num - tile_offset) % vec_num, cfg.tokens * (width // 64), vec_num):
            tok, col_tile = tile // (width // 64), tile % (width // 64)
            col_start = col_tile * 64
            batch, active = self._query(tok, cu_q, used_q, query_meta)
            topk = cbd.dtypes.int64(width)
            if cbd.const_expr(has_topk):
                length_row = tok if per_query else batch
                topk = max(cbd.dtypes.int64(0), min(cbd.dtypes.int64(lengths[length_row]), width))
            limit = cbd.dtypes.int64(capacity)
            if cbd.const_expr(has_used):
                limit = max(cbd.dtypes.int64(0), min(cbd.dtypes.int64(used_kv[batch]), capacity))
            if active != 0 and col_start < topk and limit > 0:
                # The original index tile is consumed once by this stage.
                cbd.mem_copy(inputs, cbd.tile_slice(indices, (1, 64), (tok, col_tile)),
                             options=cbd.copy_options(l2_cache_ctl=4))
                # mem_copy clips the padded source tile to the real table row.
                cbd.mem_copy(pages, cbd.tile_slice(table, (1, 64), (batch, 0)))
                cbd.vec_sync_all()
                with cbd.vf(mode="simd"):
                    mask = reg.full_mask(elem_bits=32)
                    index = reg.vload(inputs, 0)
                    cols = reg.vadds(reg.varange(0, cbd.dtypes.int32), cbd.dtypes.int32(col_start), mask=mask)
                    valid = reg.mask_and(reg.vges(index, 0, mask=mask),
                                         reg.vlts(index, cbd.dtypes.int32(limit), mask=mask), exec_mask=mask)
                    valid = reg.mask_and(valid, reg.vlts(cols, cbd.dtypes.int32(topk), mask=mask), exec_mask=mask)
                    zeros = reg.vdups(0, cbd.dtypes.int32, mask=mask)
                    page_index = reg.vselect(reg.vshr(index, page_shift, mask=mask), zeros, cond_mask=valid)
                    page = reg.vgather_reg(reg.vload(pages, 0), reg.vreinterpret(page_index, cbd.dtypes.uint32))
                    valid = reg.mask_and(valid, reg.vges(page, 0, mask=mask), exec_mask=mask)
                    valid = reg.mask_and(
                        valid, reg.vlts(page, cbd.dtypes.int32(cache_pages), mask=mask), exec_mask=mask)
                    physical = reg.vadd(
                        reg.vshl(page, page_shift, mask=mask), reg.vbitwise_and(
                        index, reg.vdups((1 << page_shift) - 1, cbd.dtypes.int32, mask=mask), mask=mask), mask=mask)
                    result = reg.vselect(physical, reg.vdups(-1, cbd.dtypes.int32, mask=mask), cond_mask=valid)
                    reg.vstore(outputs, 0, result, mask)
                    reg.vmem_bar("vst_vld")
            else:
                with cbd.vf(mode="simd"):
                    mask = reg.full_mask(elem_bits=32)
                    reg.vstore(outputs, 0, reg.vdups(-1, cbd.dtypes.int32, mask=mask), mask)
                    reg.vmem_bar("vst_vld")
            # Publish vector results before DMA, and drain DMA before UB reuse.
            cbd.vec_sync_all()
            cbd.mem_copy(cbd.tile_slice(dst, (1, 64), (tok, col_tile)), outputs)
            cbd.vec_sync_all()

    @cbd.jit
    def _route_ub(self, indices, dst, lengths, used_kv, table, cu_q, used_q, vec_id, vec_num, cache_pages, is_window,
                  query_meta=None):
        cfg = self.config
        width = self.win_len if is_window else self.cmp_len
        page_size = self.page_size if is_window else self.compressed_page_size
        page_shift = 6 if page_size == 64 else 7
        has_used = cfg.has_used_win if is_window else cfg.has_used_cmp
        has_topk = cfg.has_win_topk if is_window else cfg.has_cmp_topk
        per_query = cfg.win_topk_per_query if is_window else cfg.cmp_topk_per_query
        capacity = table.shape[1] * page_size
        cache_columns = min(((table.shape[1] + 63) // 64) * 64, PAGE_TABLE_UB_COLUMNS)
        use_register = cbd.const_expr(table.shape[1] <= 64)
        use_chunks = cbd.const_expr(table.shape[1] > PAGE_TABLE_UB_COLUMNS)
        inputs = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.int32, cbd.make_layout((1, 64)))
        outputs = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.int32, cbd.make_layout((1, 64)))
        pages = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.int32, cbd.make_layout((1, cache_columns)))
        cached_batch = cbd.dtypes.int64(-1)
        for tile in range(vec_id, cfg.tokens * (width // 64), vec_num):
            tok, col_tile = tile // (width // 64), tile % (width // 64)
            col_start = col_tile * 64
            batch, active = self._query(tok, cu_q, used_q, query_meta)
            topk = cbd.dtypes.int64(width)
            if cbd.const_expr(has_topk):
                length_row = tok if per_query else batch
                topk = max(cbd.dtypes.int64(0), min(cbd.dtypes.int64(lengths[length_row]), width))
            limit = cbd.dtypes.int64(capacity)
            if cbd.const_expr(has_used):
                limit = max(cbd.dtypes.int64(0), min(cbd.dtypes.int64(used_kv[batch]), capacity))
            # The table capacity may exceed the largest int32 index. Avoid
            # narrowing an exclusive 2**31 bound into a negative int32 value.
            last_index = cbd.dtypes.int32(min(limit - 1, 2147483647))
            if active != 0 and col_start < topk and limit > 0:
                cbd.mem_copy(inputs, cbd.tile_slice(indices, (1, 64), (tok, col_tile)),
                             options=cbd.copy_options(l2_cache_ctl=4))
                if cbd.const_expr(use_chunks):
                    cbd.vec_sync_all()
                    self._route_chunked_tile(
                        inputs, outputs, pages, table, batch, col_start, topk, last_index, cache_pages, page_shift)
                else:
                    if cbd.const_expr(use_register):
                        cbd.mem_copy(pages, cbd.tile_slice(table, (1, cache_columns), (batch, 0)))
                    else:
                        if batch != cached_batch:
                            cbd.mem_copy(pages, cbd.tile_slice(table, (1, cache_columns), (batch, 0)))
                            cached_batch = batch
                    cbd.vec_sync_all()
                    with cbd.vf(mode="simd"):
                        mask = reg.full_mask(elem_bits=32)
                        index = reg.vload(inputs, 0)
                        cols = reg.vadds(reg.varange(0, cbd.dtypes.int32), cbd.dtypes.int32(col_start), mask=mask)
                        valid = reg.mask_and(
                            reg.vges(index, 0, mask=mask), reg.vles(index, last_index, mask=mask), exec_mask=mask)
                        valid = reg.mask_and(valid, reg.vlts(cols, cbd.dtypes.int32(topk), mask=mask), exec_mask=mask)
                        zeros = reg.vdups(0, cbd.dtypes.int32, mask=mask)
                        page_index = reg.vselect(reg.vshr(index, page_shift, mask=mask), zeros, cond_mask=valid)
                        if cbd.const_expr(use_register):
                            page = reg.vgather_reg(reg.vload(pages, 0), reg.vreinterpret(page_index, cbd.dtypes.uint32))
                        else:
                            page = reg.vgather(pages, reg.vreinterpret(page_index, cbd.dtypes.uint32), mask=mask)
                        valid = reg.mask_and(valid, reg.vges(page, 0, mask=mask), exec_mask=mask)
                        valid = reg.mask_and(
                            valid, reg.vlts(page, cbd.dtypes.int32(cache_pages), mask=mask), exec_mask=mask)
                        physical = reg.vadd(
                            reg.vshl(page, page_shift, mask=mask), reg.vbitwise_and(
                            index, reg.vdups((1 << page_shift) - 1, cbd.dtypes.int32, mask=mask), mask=mask),
                            mask=mask)
                        result = reg.vselect(physical, reg.vdups(-1, cbd.dtypes.int32, mask=mask), cond_mask=valid)
                        reg.vstore(outputs, 0, result, mask)
                        reg.vmem_bar("vst_vld")
            else:
                with cbd.vf(mode="simd"):
                    mask = reg.full_mask(elem_bits=32)
                    reg.vstore(outputs, 0, reg.vdups(-1, cbd.dtypes.int32, mask=mask), mask)
                    reg.vmem_bar("vst_vld")
            cbd.vec_sync_all()
            cbd.mem_copy(cbd.tile_slice(dst, (1, 64), (tok, col_tile)), outputs)
            cbd.vec_sync_all()

    @cbd.jit
    def _route(self, indices, dst, lengths, used_kv, table, cu_q, used_q, vec_id, vec_num, cache_pages, is_window,
               query_meta=None, tile_offset=0):
        cfg = self.config
        width = self.win_len if is_window else self.cmp_len
        page_size = self.page_size if is_window else self.compressed_page_size
        # Register, full-UB or occupied-segment lookup according to table size.
        if cbd.const_expr(cfg.paged and page_size in (64, 128) and width % 64 == 0 and table.shape[1] > 0):
            if cbd.const_expr(table.shape[1] <= 64):
                self._route_vector(indices, dst, lengths, used_kv, table, cu_q, used_q, vec_id, vec_num, cache_pages,
                                   is_window, query_meta, tile_offset)
            else:
                self._route_ub(indices, dst, lengths, used_kv, table, cu_q, used_q, vec_id, vec_num, cache_pages,
                               is_window, query_meta)
        else:
            self._route_scalar(indices, dst, lengths, used_kv, table, cu_q, used_q, vec_id, vec_num, cache_pages,
                               is_window, query_meta)

    @cbd.jit
    def _route_scalar(self, indices, dst, lengths, used_kv, table, cu_q, used_q, vec_id, vec_num, cache_pages,
                      is_window, query_meta=None):
        cfg = self.config
        width = self.win_len if is_window else self.cmp_len
        page_size = self.page_size if is_window else self.compressed_page_size
        has_used = cfg.has_used_win if is_window else cfg.has_used_cmp
        has_topk = cfg.has_win_topk if is_window else cfg.has_cmp_topk
        per_query = cfg.win_topk_per_query if is_window else cfg.cmp_topk_per_query
        capacity = table.shape[1] * page_size if cfg.paged else cache_pages * page_size
        for item in range(vec_id, cfg.tokens * width, vec_num):
            tok, col = item // width, item % width
            batch, active = self._query(tok, cu_q, used_q, query_meta)
            topk = cbd.dtypes.int64(width)
            if cbd.const_expr(has_topk):
                length_row = tok if per_query else batch
                topk = max(cbd.dtypes.int64(0), min(cbd.dtypes.int64(lengths[length_row]), width))
            limit = cbd.dtypes.int64(capacity)
            if cbd.const_expr(has_used):
                limit = max(cbd.dtypes.int64(0), min(cbd.dtypes.int64(used_kv[batch]), capacity))
            physical = cbd.dtypes.int32(-1)
            # Never dereference a page table for padding, inactive Q or bad index.
            if active != 0 and col < topk:
                index = cbd.dtypes.int64(indices[tok, col])
                if index >= 0 and index < limit:
                    if cbd.const_expr(cfg.paged):
                        page = cbd.dtypes.int64(table[batch, index // page_size])
                        if page >= 0 and page < cache_pages:
                            physical = cbd.dtypes.int32(page * page_size + index % page_size)
                    else:
                        physical = cbd.dtypes.int32(index)
            cbd.ops.scalar.vec_store_bypass(dst.ptr((tok, col)), physical)

    @cbd.jit
    def _filter_sequences(self, win_idx, cmp_idx, win_lengths, cmp_lengths, win_table, cmp_table, cu_q, used_q,
                          used_win, used_cmp, slot, win_out, cmp_out, slot_out, vec_id, vec_num, win_pages, cmp_pages,
                          query_meta=None):
        if cbd.const_expr(self.config.query_metadata_mode == "export"):
            metadata_words = query_meta.view(cbd.dtypes.uint64)
        self._route(win_idx, win_out, win_lengths, used_win, win_table, cu_q, used_q, vec_id, vec_num, win_pages, True,
                    query_meta)
        cmp_tile_offset = 0
        if cbd.const_expr(self.config.paged and self.page_size in (64, 128) and self.compressed_page_size in (64, 128)
                          and self.win_len % 64 == 0 and self.cmp_len % 64 == 0 and 0 < win_table.shape[1] <= 64
                          and 0 < cmp_table.shape[1] <= 64):
            cmp_tile_offset = self.config.tokens * (self.win_len // 64) % vec_num
        self._route(cmp_idx, cmp_out, cmp_lengths, used_cmp, cmp_table, cu_q, used_q, vec_id, vec_num, cmp_pages, False,
                    query_meta, cmp_tile_offset)
        for tok in range(vec_id, self.config.tokens, vec_num):
            if cbd.const_expr(self.config.query_metadata_mode == "export"):
                batch, start, end, used, active = self._query_details(tok, cu_q, used_q)
                # Pack pairs of nonnegative int32 fields into aligned 64-bit stores.
                cbd.ops.scalar.vec_store_bypass(
                    metadata_words.ptr((tok, 0)), cbd.dtypes.uint64(batch) + cbd.dtypes.uint64(start) * 4294967296)
                cbd.ops.scalar.vec_store_bypass(metadata_words.ptr((tok, 1)),
                                                cbd.dtypes.uint64(end - start) + cbd.dtypes.uint64(used) * 4294967296)
                cbd.ops.scalar.vec_store_bypass(
                    metadata_words.ptr((tok, 2)),
                    cbd.dtypes.uint64(tok - start) + cbd.dtypes.uint64(active) * 4294967296)
                cbd.ops.scalar.vec_store_bypass(metadata_words.ptr((tok, 3)), cbd.dtypes.uint64(0))
            else:
                batch, active = self._query(tok, cu_q, used_q, query_meta)
            write_slot = cbd.dtypes.int32(-1)
            if active != 0:
                original = cbd.dtypes.int64(slot[tok])
                if original >= self.page_size and original < win_pages * self.page_size:
                    write_slot = cbd.dtypes.int32(original)
            cbd.ops.scalar.vec_store_bypass(slot_out.ptr((tok,)), write_slot)

    @cbd.jit
    def run(self, win_idx, cmp_idx, win_lengths, cmp_lengths, win_table, cmp_table, cu_q, used_q, used_win, used_cmp,
            slot, win_out, cmp_out, slot_out, vec_id, vec_num, win_pages, cmp_pages, query_meta=None):
        cfg = self.config
        if cbd.const_expr(cfg.query_metadata_mode == "reuse" and cfg.tokens == 8 and cfg.batches <= 8):
            # Each launch refreshes this small snapshot; no pointer-based value cache.
            meta_local = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.int32, cbd.make_layout((cfg.tokens, 8)))
            cbd.mem_copy(meta_local, query_meta)
            if cbd.const_expr(cfg.has_used_win):
                win_local = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.int32, cbd.make_layout((cfg.batches,)))
                cbd.mem_copy(win_local, used_win)
            else:
                win_local = used_win
            if cbd.const_expr(cfg.has_used_cmp):
                cmp_local = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.int32, cbd.make_layout((cfg.batches,)))
                cbd.mem_copy(cmp_local, used_cmp)
            else:
                cmp_local = used_cmp
            cbd.vec_sync_all()
            self._filter_sequences(win_idx, cmp_idx, win_lengths, cmp_lengths, win_table, cmp_table, cu_q, used_q,
                                   win_local, cmp_local, slot, win_out, cmp_out, slot_out, vec_id, vec_num, win_pages,
                                   cmp_pages, meta_local)
        elif cbd.const_expr(cfg.query_metadata_mode != "reuse" and cfg.tokens <= 64 and cfg.batches <= 64):
            # Refresh small sequence vectors on every invocation. Scalar binary
            # search and per-tile length checks then read UB rather than GM.
            if cbd.const_expr(cfg.has_cu_q):
                cu_local = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.int32, cbd.make_layout(cu_q.shape))
                cbd.mem_copy(cu_local, cu_q)
            else:
                cu_local = cu_q
            if cbd.const_expr(cfg.has_used_q):
                q_local = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.int32, cbd.make_layout(used_q.shape))
                cbd.mem_copy(q_local, used_q)
            else:
                q_local = used_q
            if cbd.const_expr(cfg.has_used_win):
                win_local = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.int32, cbd.make_layout(used_win.shape))
                cbd.mem_copy(win_local, used_win)
            else:
                win_local = used_win
            if cbd.const_expr(cfg.has_used_cmp):
                cmp_local = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.int32, cbd.make_layout(used_cmp.shape))
                cbd.mem_copy(cmp_local, used_cmp)
            else:
                cmp_local = used_cmp
            if cbd.const_expr(cfg.has_win_topk):
                wl_local = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.int32, cbd.make_layout(win_lengths.shape))
                cbd.mem_copy(wl_local, win_lengths)
            else:
                wl_local = win_lengths
            if cbd.const_expr(cfg.has_cmp_topk):
                cl_local = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.int32, cbd.make_layout(cmp_lengths.shape))
                cbd.mem_copy(cl_local, cmp_lengths)
            else:
                cl_local = cmp_lengths
            slot_local = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.int32, cbd.make_layout(slot.shape))
            cbd.mem_copy(slot_local, slot)
            cbd.vec_sync_all()
            self._filter_sequences(win_idx, cmp_idx, wl_local, cl_local, win_table, cmp_table, cu_local, q_local,
                                   win_local, cmp_local, slot_local, win_out, cmp_out, slot_out, vec_id, vec_num,
                                   win_pages, cmp_pages, query_meta)
        else:
            self._filter_sequences(win_idx, cmp_idx, win_lengths, cmp_lengths, win_table, cmp_table, cu_q, used_q,
                                   used_win, used_cmp, slot, win_out, cmp_out, slot_out, vec_id, vec_num, win_pages,
                                   cmp_pages, query_meta)
