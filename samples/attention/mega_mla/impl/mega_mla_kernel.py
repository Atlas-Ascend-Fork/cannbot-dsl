# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


# fmt: off

"""Device projection/cache/gather/attention scheduling for mega_mla.

P0 initializes projection accumulators and the zero record; P1 distributes
28 logical split-K tasks per M tile over the launch grid. P2 normalizes Q/KV,
applies KV RoPE and writes the window cache; P3 produces full Q while spare
AIVs decode compressed history. Gather prepares Q/KV for attention.
Small-K attention uses the token-local online QK/Softmax/PV pipeline;
other shapes retain the flat QK, vector Softmax and PV paths.
"""

from __future__ import annotations

import cannbotdsl as cbd
import cannbotdsl.reg as reg


from .cache_decode import Fp4CacheDecoder, Fp8CacheDecoder
from .dual_cache_vector_attention import DualCacheVectorAttentionKernel, NEG_INF, VECTOR_CHUNK_ELEMENTS
from .attention_matmul import ProbabilityValueMatmulKernel, QueryKeyMatmulKernel
from .rotary_position_embedding import CompactRotaryEmbeddingKernel
from .attention_geometry import (HEAD_DIM, select_small_k_attention_head_tile, validate_attention_geometry,
                                 validate_query_heads)
from .mxfp8_matmul import _as_zn_view, L2_CACHE_DISABLE
from .compressed_cache_gather import CompressedCacheGather
from .paged_cache import PagedCacheAddressing
from .qkv_projection import (BN1, BN2, BK1, BK2, HID, KVD, KL1_1, KL1_2, QLORA, SKL1_2, QkvProjectionKernel,
                             _bind_projection_pipeline, _create_projection_pipeline)
from .attention_pipeline import _SmallKAttentionPipeline, _mask_index_prefix


D = HEAD_DIM
COMPRESSED_DECODE_UNROLL = 1
COMPRESSED_DECODE_DEPTH = 2
# Reserve alignment, synchronization scratch and compiler temporaries.
SOFTMAX_UB_RESERVE_BYTES = 16 * 1024


def _publish_qk_to_paired_aivs(flag_ids):
    """All QK AIC complete, then each AIC releases its paired 1:2 AIV."""
    cbd.cube_sync_all()
    cbd.vec_sync_all()
    cbd.cube_sync_block_arrive(cbd.PIPE.FIXPIPE, flag_ids[1], mode=0)
    cbd.cube_sync_block_wait(cbd.PIPE.S, flag_ids[1], mode=0)
    cbd.cube_sync_block_arrive(cbd.PIPE.MTE3, flag_ids[2], mode=2)
    cbd.vec_sync_block_wait(cbd.PIPE.S, flag_ids[2], mode=2)


class MegaMlaKernel:
    def __init__(self, k_attn: int, page_size: int, win_len: int, bn: int = 64, mode: str = "attn", rope_dim: int = 64,
                 tokens: int = 1, gather_batch: int = 16, grid: int = 32, win_length_stride: int = 0,
                 cmp_length_stride: int = 0, heads: int = 16, cmp_decode_strategy: str = "predecode",
                 cache_batch_stride: int = 0, workspace_layout=None, compressed_page_size=None):
        validate_attention_geometry(k=k_attn, page_size=page_size, win_len=win_len, grid=grid, tokens=tokens)
        self.heads = validate_query_heads(heads)
        self.cv_tile_m = select_small_k_attention_head_tile(self.heads, tokens, grid, k_attn, win_len=win_len)
        self.small_token_vector_schedule = self.heads in (8, 16) or (
            self.heads == 64 and tokens < 16 and not self.cv_tile_m)
        self.tokens = tokens
        self.grid = grid
        self.win_len = win_len
        self.win_length_stride = win_length_stride
        self.cmp_length_stride = cmp_length_stride
        self.cache_batch_stride = cache_batch_stride
        self.workspace_layout = workspace_layout
        self.cache_addressing = PagedCacheAddressing(page_size, cache_batch_stride)
        self.compressed_page_size = page_size if compressed_page_size is None else compressed_page_size
        self.compressed_cache_addressing = PagedCacheAddressing(self.compressed_page_size, cache_batch_stride)
        if cmp_decode_strategy not in ("predecode", "indexed"):
            raise ValueError("kernel cmp_decode_strategy must be predecode or indexed")
        self.cmp_decode_indexed = cmp_decode_strategy == "indexed"
        # Partial-M16 GM attention uses both AIVs; T is the flattened B*S,
        # independent of how the caller partitions requests. H64 keeps its
        # existing CV schedule and the previously supported T8 vector path.
        self.dual_aiv = (self.small_token_vector_schedule and tokens < 16) or tokens == 8
        softmax_workers = max(1, 2 * grid // tokens)
        softmax_row_tile = (self.heads + softmax_workers - 1) // softmax_workers
        self.softmax_batch_rows = (softmax_row_tile if tokens <= 2 * grid and (2 * grid) % tokens == 0
                                   and self.heads >= 4 * softmax_workers
                                   and k_attn * (6 * softmax_row_tile + 12) + self.heads * 4
                                   <= max(0, cbd.get_mem_size("ub") - SOFTMAX_UB_RESERVE_BYTES) else 0)
        overlap_cmp = (self.cmp_decode_indexed and mode == "attn" and tokens < 16 and self.small_token_vector_schedule
                       and k_attn == 640 and grid in (28, 32) and page_size == 128 and win_len == 128
                       and cache_batch_stride == 0 and win_length_stride == 0 and cmp_length_stride == 0)
        cmp_p1_steps = 24 if overlap_cmp else 0
        cmp_p3_steps = 50 if overlap_cmp else 0
        cmp_index_cache = overlap_cmp
        # 按每个AIV的循环轮次划分任务，三个区间互斥且覆盖全部索引槽位。
        total_cmp_items = tokens * (k_attn - win_len)
        self.cmp_p1_items = min(cmp_p1_steps * grid * 2, total_cmp_items)
        self.cmp_p3_items = min(self.cmp_p1_items + cmp_p3_steps * grid * 2, total_cmp_items)
        self.compressed_cache_p1 = CompressedCacheGather(tokens, k_attn - win_len, self.compressed_page_size, win_len,
            cmp_length_stride, cache_batch_stride, end_item=self.cmp_p1_items, physical_index_cache=cmp_index_cache,
            index_vec_num=grid * 2)
        self.compressed_cache_early = CompressedCacheGather(tokens, k_attn - win_len, self.compressed_page_size,
            win_len, cmp_length_stride, cache_batch_stride, begin_item=self.cmp_p1_items, end_item=self.cmp_p3_items,
            physical_index_cache=cmp_index_cache, index_vec_num=grid * 2)
        self.compressed_cache_gather = CompressedCacheGather(tokens, k_attn - win_len, self.compressed_page_size,
            win_len, cmp_length_stride, cache_batch_stride, begin_item=self.cmp_p3_items,
            physical_index_cache=cmp_index_cache, index_vec_num=grid * 2)
        # The predecode ping-pong preloads one batch per owner. Every owner
        # must have a compressed batch, including at very small T.
        max_owners = (2 * grid + tokens - 1) // tokens
        self.qkv_packed = (self.dual_aiv and k_attn % 128 == 0 and win_len == 128 and rope_dim == 64
                           and (self.cmp_decode_indexed or max_owners <= (k_attn - win_len) // 16))
        self.qkv_qpipe = self.qkv_packed
        self.win_decoder = Fp8CacheDecoder()
        self.cmp_decoder = Fp4CacheDecoder(COMPRESSED_DECODE_UNROLL, native_bf16_scales=True)
        self.cmp_decode_depth = COMPRESSED_DECODE_DEPTH
        self.proj = QkvProjectionKernel(tokens, self.heads)
        # With one M tile, each projection-weight element is read once.
        # SIMD copy controls use 4 for DISABLE (0 is NORMAL on dav-3510).
        if tokens <= self.proj.k2.base_m:
            self.proj.k2.l2_cache_ctl_b = L2_CACHE_DISABLE
            self.proj.k2.l2_cache_ctl_scale_b = L2_CACHE_DISABLE
        self.attn = DualCacheVectorAttentionKernel(
            self.heads, D, k_attn, page_size, win_len // page_size, (k_attn - win_len) // page_size, bn)
        self.k = k_attn
        self.mode = mode
        self.rope = CompactRotaryEmbeddingKernel(1, D, rope_dim, forward=True)
        self.rope_chunk = CompactRotaryEmbeddingKernel(1, rope_dim, rope_dim, forward=True)
        self.gather_batch = gather_batch
        # QK partitions key rows and PV partitions output features in N64
        # tiles. PV's independent reduction tile requires K128 alignment.
        qk_bn = 64
        pv_bn = 64
        self.qk = QueryKeyMatmulKernel(self.heads, k_attn, D, base_n=qk_bn, base_k=128)
        self.pv = ProbabilityValueMatmulKernel(self.heads, D, k_attn, base_n=pv_bn, base_k=min(128, k_attn))
        self.pv_tiles = self.pv.n // self.pv.base_n
        # Keep token-local Q/P reuse unless flattening reduces the longest
        # tile run in both matmuls. This avoids marginal QK-only switches.
        owners_per_token = max(1, grid // tokens)
        qk_tiles = self.qk.n // self.qk.base_n
        qk_owner_tiles = (qk_tiles + owners_per_token - 1) // owners_per_token
        pv_owner_tiles = (self.pv_tiles + owners_per_token - 1) // owners_per_token
        self.flat_attention_tiles = (self.heads in (8, 16) and tokens < 16
                                     and (tokens * qk_tiles + grid - 1) // grid < qk_owner_tiles
                                     and (tokens * self.pv_tiles + grid - 1) // grid < pv_owner_tiles)

    @cbd.jit
    def _clear_projection_buffers(self, qr_gm, kv_gm, zero_gm, block, nblk):
        """Share immutable zeros and one drain across independent P0 outputs."""
        z = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.float32, cbd.make_layout((1, 128)))
        with cbd.vf(mode="simd"):
            mask = reg.full_mask()
            zero = reg.vdups(0.0, cbd.dtypes.float32, mask=mask)
            reg.vstore(z, 0, zero, mask)
            reg.vstore(z, 64, zero, mask)
            reg.vmem_bar("vst_vld")
        for it in range(block, self.proj.m * (QLORA // 128), nblk):
            cbd.mem_copy(cbd.tile_slice(qr_gm, (1, 128), (it // (QLORA // 128), it % (QLORA // 128))), z)
        for it in range(block, self.proj.m * (KVD // 128), nblk):
            cbd.mem_copy(cbd.tile_slice(kv_gm, (1, 128), (it // (KVD // 128), it % (KVD // 128))), z)
        # The BF16 invalid record has the same 1024 bytes as this FP32 view.
        # The zero buffer is immutable until every MTE3 consumer has finished.
        for it in range(block, (D // 2) // 128, nblk):
            cbd.mem_copy(cbd.tile_slice(zero_gm.view(cbd.dtypes.float32), (1, 128), (0, it)), z)
        cbd.vec_sync_all()

    @cbd.jit
    def _compute_split_k_projection_tile(self, k, out_gm, a_gm, b_gm, sa_gm, sb_gm, mi, ni, split):
        """Two owners accumulate separate K2560 halves into one FP32 tile."""
        pm = self.proj.p1_m
        valid_m = pm
        if cbd.const_expr(self.proj.m % pm):
            valid_m = min(pm, self.proj.m - mi * pm)
        cbd.mem_copy(_as_zn_view(k.l1_scale_a.next_write())[:valid_m, : HID // 64],
                     (cbd.tile_slice(sa_gm, (pm, 40, 2), (mi, split, 0))).flatten(-2, -1),
                     options=cbd.copy_options(l2_cache_ctl=1))
        cbd.mem_copy(k.l1_scale_b.next_write(),
                     (cbd.tile_slice(sb_gm, (BN1, 40, 2), (ni, split, 0))).flatten(-2, -1).permute((1, 0)),
                     options=cbd.copy_options(l2_cache_ctl=L2_CACHE_DISABLE if self.proj.p1_m_tiles == 1 else 1))
        scale_a_slot = _as_zn_view(k.l1_scale_a.next_read())
        scale_b_slot = k.l1_scale_b.next_read()
        l0c_slot = k.l0c.next_write()
        for ki in cbd.range_constexpr(5):
            gki = split * 5 + ki
            cbd.mem_copy(k.l1_a.next_write()[:valid_m, :KL1_1], cbd.tile_slice(a_gm, (pm, KL1_1), (mi, gki)),
                         options=cbd.copy_options(l2_cache_ctl=1))
            cbd.mem_copy(k.l1_b.next_write(), cbd.tile_slice(b_gm, (BN1, KL1_1), (ni, gki)),
                         options=cbd.copy_options(l2_cache_ctl=L2_CACHE_DISABLE if self.proj.p1_m_tiles == 1 else 1))
            a_slot = k.l1_a.next_read()
            b_slot = k.l1_b.next_read()
            for kk in cbd.range_constexpr(KL1_1 // BK1):
                si = ki * (KL1_1 // BK1) + kk
                cbd.mem_copy(k.l0a.next_write(), cbd.tile_slice(a_slot, (pm, BK1), (0, kk)),
                             options=cbd.copy_options(mx_scale=cbd.tile_slice(scale_a_slot, (pm, BK1 // 32), (0, si))))
                cbd.mem_copy(
                    k.l0b.next_write(), cbd.tile_slice(b_slot, (BN1, BK1), (0, kk)),
                    options=cbd.copy_options(mx_scale=cbd.tile_slice(scale_b_slot, (BK1 // 32, BN1), (si, 0))))
                cbd.matmul(l0c_slot, k.l0a.next_read(), k.l0b.next_read(), init=(si == 0),
                           unit_flag=3 if si == 9 else 2, mx_mode=True)
        cbd.mem_copy(cbd.tile_slice(out_gm, (pm, BN1), (mi, ni)), k.l0c.next_read()[:valid_m, :BN1],
                     options=cbd.copy_options(l2_cache_ctl=1, atomic_add=True, unit_flag=3))

    @cbd.jit
    def _run_qa_kv_projection(
        self, qr, kv, x8, query_down_proj_weight, kv_proj_weight, sx, query_down_proj_scale, kv_proj_scale, block):
        proj = self.proj
        # P1 FP8 L0B：2 × N128 × K256 × 1 B = 64 KiB，WqA/WKV 共用。
        # 双 buffer 由 RingBuffer 轮转，允许下一 K 块搬运与当前 MMAD 重叠。
        c1 = _create_projection_pipeline(proj.p1_m, BN1, BK1, KL1_1, HID // 2, l0b_depth=2)
        _bind_projection_pipeline(proj.k1, c1)
        _bind_projection_pipeline(proj.k3, c1)
        # Keep full-grid ownership unchanged. Smaller grids cycle over all
        # 28 logical split-K tasks before joining the common phase barrier.
        for mi in range(proj.p1_m_tiles):
            if cbd.const_expr(self.grid >= 2 * (proj.n1_blocks + proj.n3_blocks)):
                self._compute_qa_kv_projection_task(qr, kv, x8, query_down_proj_weight, kv_proj_weight, sx,
                                                    query_down_proj_scale, kv_proj_scale, mi, block)
            else:
                for task in range(block, 2 * (proj.n1_blocks + proj.n3_blocks), self.grid):
                    self._compute_qa_kv_projection_task(qr, kv, x8, query_down_proj_weight, kv_proj_weight, sx,
                                                        query_down_proj_scale, kv_proj_scale, mi, task)

    @cbd.jit
    def _compute_qa_kv_projection_task(
        self, qr, kv, x8, query_down_proj_weight, kv_proj_weight, sx, query_down_proj_scale, kv_proj_scale, mi, task):
        """Map one of the 20 QA / 8 KV split-K tasks to its output tile."""
        proj = self.proj
        if task < 2 * proj.n1_blocks:
            self._compute_split_k_projection_tile(
                proj.k1, qr, x8, query_down_proj_weight, sx, query_down_proj_scale, mi, task // 2, task % 2)
        elif task < 2 * (proj.n1_blocks + proj.n3_blocks):
            p = task - 2 * proj.n1_blocks
            self._compute_split_k_projection_tile(proj.k3, kv, x8, kv_proj_weight, sx, kv_proj_scale, mi, p // 2, p % 2)

    @cbd.jit
    def _run_projection_stages(self, qr_gm, kv_gm, qfull_gm, hidden_states_gm, query_norm_weight_gm, kv_norm_weight_gm,
                               query_down_proj_weight_gm, kv_proj_weight_gm, query_up_proj_weight_gm, x8_gm, sx_gm,
                               qn8_gm, sqn_gm, query_down_proj_scale_gm, kv_proj_scale_gm, query_up_proj_scale_gm,
                               kvn_gm, ckc_gm, cmp_dec_gm, extra_indices_in_kvcache_gm, cmp_lengths_gm, zero_gm, kg_gm,
                               extra_block_table_gm, rope_cos_gm, rope_sin_gm, window_cache_slots_gm, wkc_gm, wvc_gm,
                               wsc_gm, block, nblk, fid):
        proj = self.proj
        # P0 task split: AIV0 quantizes x; AIV1 clears atomic destinations.
        # These buffers are independent; the common B0 barrier publishes both.
        if cbd.get_subblock_id() == 0:
            proj._quantize_mxfp8_rows(hidden_states_gm, x8_gm, sx_gm, block, nblk, proj.m, HID)
        else:
            self._clear_projection_buffers(qr_gm, kv_gm, zero_gm, block, nblk)
        # Publish quantization and clear completion before P1 atomic stores.
        cbd.global_sync_all(flag_ids=fid)
        self._run_qa_kv_projection(qr_gm, kv_gm, x8_gm, query_down_proj_weight_gm, kv_proj_weight_gm, sx_gm,
                                   query_down_proj_scale_gm, kv_proj_scale_gm, block)
        if self.mode != "proj":
            # All 2*nblk AIVs decode physical compressed rows while the
            # P1 AIC owners compute. This existing barrier also publishes
            # the decoded BF16 workspace before the later indexed gather.
            if cbd.const_expr(not self.cmp_decode_indexed):
                self._decode_full_compressed_cache(ckc_gm, cmp_dec_gm, block, nblk)
        if cbd.const_expr(self.mode != "proj" and self.cmp_decode_indexed and self.cmp_p1_items > 0):
            self.compressed_cache_p1.run(ckc_gm, extra_indices_in_kvcache_gm, cmp_lengths_gm, zero_gm, kg_gm,
                                         block * 2 + cbd.get_subblock_id(), nblk * 2, extra_block_table_gm)
        # All P1 atomic FIXPIPE stores complete before any norm load.
        cbd.global_sync_all(flag_ids=fid)
        # B2: each token's two AIV partners work independently after B1.
        # AIV0 prepares Q for WqB; AIV1 keeps KV norm/RoPE/quantization in UB
        # and writes the finished window record. B2 publishes both branches.
        if cbd.get_subblock_id() == 0:
            proj._rms_norm_quantize_query(qr_gm, query_norm_weight_gm, qn8_gm, sqn_gm, block, nblk, proj.m, QLORA)
        else:
            if cbd.const_expr(self.mode == "proj"):
                proj._rms_norm_key_value(kv_gm, kv_norm_weight_gm, kvn_gm, block, nblk, proj.m, KVD)
            else:
                self._rms_norm_rope_quantize_window_cache(
                    kv_gm, kv_norm_weight_gm, rope_cos_gm, rope_sin_gm, window_cache_slots_gm, wkc_gm, block, nblk)
        cbd.vec_sync_all()
        cbd.global_sync_all(flag_ids=fid)
        cbd.onchip_rewind(reset_sync_id=True)
        c2 = _create_projection_pipeline(proj.k2.base_m, BN2, BK2, KL1_2, SKL1_2, l0b_depth=2)
        _bind_projection_pipeline(proj.k2, c2)
        for it in range(block, proj.m_tiles * proj.n2_blocks, nblk):
            proj.k2._compute_output_tile(qfull_gm, qn8_gm, query_up_proj_weight_gm, sqn_gm, query_up_proj_scale_gm,
                                         it // proj.n2_blocks, it % proj.n2_blocks, None)
        if cbd.const_expr(self.mode != "proj" and self.cmp_decode_indexed and self.cmp_p3_items > self.cmp_p1_items):
            # AIC执行WqB期间，AIV从独立的压缩cache读取并写最终kg压缩区。
            # helper排空MTE3后进入已有B3，QK仍在B4之后读取kg。
            self.compressed_cache_early.run(ckc_gm, extra_indices_in_kvcache_gm, cmp_lengths_gm, zero_gm, kg_gm,
                                            block * 2 + cbd.get_subblock_id(), nblk * 2, extra_block_table_gm)

    @cbd.jit
    def _rms_norm_rope_quantize_window_cache(
        self, kv_gm, gamma_gm, rope_cos_gm, rope_sin_gm, window_cache_slots_gm, cache_gm, block, nblk):
        """AIV1 owns a token's KV norm -> RoPE -> 544-byte cache record in UB."""
        input_ub = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.float32, cbd.make_layout((1, D)))
        gamma_ub = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.float32, cbd.make_layout((1, D)))
        norm_ub = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.bfloat16, cbd.make_layout((1, D)))
        norm_bf16_round_ub = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.bfloat16, cbd.make_layout((1, D)))
        norm_fp32_ub = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.float32, cbd.make_layout((1, D)))
        rope_input_ub = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.float32, cbd.make_layout((1, 64)))
        cos_ub = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.float32, cbd.make_layout((1, 64)))
        sin_ub = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.float32, cbd.make_layout((1, 64)))
        record_ub = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.uint8, cbd.make_layout((1, 544)))
        scale_ub = cbd.from_tensor(record_ub, cbd.dtypes.int16, cbd.make_layout((1, 272)))
        ps = self.attn.page_size
        cbd.mem_copy(gamma_ub, cbd.tile_slice(gamma_gm, (1, D), (0, 0)))
        for tok in range(block, self.tokens, nblk):
            cbd.mem_copy(input_ub, cbd.tile_slice(kv_gm, (1, D), (tok, 0)),
                         options=cbd.copy_options(l2_cache_ctl=L2_CACHE_DISABLE))
            cbd.mem_copy(cbd.tile_slice(cos_ub, (1, 32), (0, 0)), cbd.tile_slice(rope_cos_gm, (1, 32), (tok, 0)))
            cbd.mem_copy(cbd.tile_slice(sin_ub, (1, 32), (0, 0)), cbd.tile_slice(rope_sin_gm, (1, 32), (tok, 0)))
            cbd.vec_sync_all()
            # One VF owns the complete UB chain. Each arithmetic fragment
            # keeps its VST->VLD barrier, including the explicit BF16 stages.
            with cbd.vf(mode="simd"):
                self.proj._rms_norm_key_value_row_vf(input_ub, gamma_ub, norm_ub, norm_bf16_round_ub, norm_fp32_ub, D)
                full = reg.full_mask()
                tail = reg.vcast(reg.vload_unpack(norm_ub, D - 64, unpack_mode=reg.UnpackMode.B16_TO_B32),
                                 cbd.dtypes.float32, mask=full)
                reg.vstore(rope_input_ub, 0, tail, full)
                reg.vmem_bar("vst_vld")
                self.rope_chunk._apply_rotary_embedding_vf(rope_input_ub, cos_ub, sin_ub, norm_ub, D - 64)
                # Offsets are elements of the owning BF16/int16 allocation.
                # The record remains one contiguous 512 B + 32 B UB buffer.
                self._quantize_window_cache_row_vf(norm_ub, record_ub, scale_ub, D // 2)
            cbd.vec_sync_all()
            slot = cbd.dtypes.int64(window_cache_slots_gm[tok])
            if slot >= ps:
                page = cbd.dtypes.int64(slot // ps)
                offset = cbd.dtypes.int64(slot % ps)
                cbd.mem_copy(
                    cbd.tile_slice(cache_gm, (1, 544), (page, offset)), cbd.from_tensor(record_ub, cbd.dtypes.int8))
            # Drain the record write before its UB is reused for another token.
            cbd.vec_sync_all()

    @cbd.jit
    def _decode_full_compressed_cache(self, data_gm, dst_gm, block, nblk):
        # Native FP4 conversion with stored BF16 scales, 2*nblk AIV owners. RingBuffer edges
        # replace per-row sync_all; the existing B1 barrier drains the ring.
        ps = self.compressed_page_size
        if cbd.const_expr(self.cmp_decode_depth > 0):
            fp4_ub = cbd.RingBuffer(
                cbd.MemLoc.UB, cbd.dtypes.uint8, cbd.make_layout((1, 384)), depth=self.cmp_decode_depth)
            dst_ub = cbd.RingBuffer(
                cbd.MemLoc.UB, cbd.dtypes.bfloat16, cbd.make_layout((1, D)), depth=self.cmp_decode_depth)
        else:
            fp4_ub = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.uint8, cbd.make_layout((1, 384)))
            dst_ub = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.bfloat16, cbd.make_layout((1, D)))
        vec_id = block * 2 + cbd.get_subblock_id()
        vec_num = nblk * 2
        for flat in range(vec_id, data_gm.shape[0] * ps, vec_num):
            page = cbd.dtypes.int64(flat // ps)
            off = cbd.dtypes.int64(flat % ps)
            if cbd.const_expr(self.cmp_decode_depth > 0):
                fp4_write = fp4_ub.next_write()
            else:
                fp4_write = fp4_ub
            cbd.mem_copy(cbd.tile_slice(fp4_write, (1, 320), (0, 0)),
                         cbd.tile_slice(data_gm[page, None, None], (1, 320), (off, 0)))
            if self.cmp_decode_depth == 0:
                cbd.vec_sync_all()
            if cbd.const_expr(self.cmp_decode_depth > 0):
                fp4_read = fp4_ub.next_read()
                dst_write = dst_ub.next_write()
            else:
                fp4_read = fp4_ub
                dst_write = dst_ub
            self.cmp_decoder.decode(fp4_read, dst_write, 0)
            if self.cmp_decode_depth == 0:
                cbd.vec_sync_all()
            if cbd.const_expr(self.cmp_decode_depth > 0):
                dst_read = dst_ub.next_read()
            else:
                dst_read = dst_ub
            cbd.mem_copy(cbd.tile_slice(dst_gm[page, None, None], (1, D), (off, 0)), dst_read)
            if self.cmp_decode_depth == 0:
                cbd.vec_sync_all()
        # The caller's existing global barrier drains the channel pipelines.

    @cbd.jit
    def _scale_bf16_query_row(self, x_ub, y_gm, r, n, mul_const):
        nc = n // VECTOR_CHUNK_ELEMENTS
        y_ub = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.bfloat16, cbd.make_layout((1, n)))
        with cbd.vf(mode="simd"):
            full = reg.full_mask()
            cmul = reg.vdups(mul_const, cbd.dtypes.float32, mask=full)
            for c in range(nc):
                off = c * VECTOR_CHUNK_ELEMENTS
                x = reg.vcast(reg.vload_unpack(x_ub, off, unpack_mode=reg.UnpackMode.B16_TO_B32), cbd.dtypes.float32,
                              mask=full)
                x = reg.vmul(x, cmul, mask=full)
                reg.vstore_pack(y_ub, off, reg.vcast(x, cbd.dtypes.bfloat16, mask=full, reg_layout=cbd.RegLayout.ZERO),
                                full, pack_mode=reg.PackMode.B32_TO_B16)
            reg.vmem_bar("vst_vld")
        cbd.mem_copy(cbd.tile_slice(y_gm, (1, n), (r, 0)), y_ub)

    @cbd.jit
    def _quantize_window_cache_row_vf(self, x_ub, data_ub, scale_ub, scale_offset=0):
        """Full-row E4M3/BF16-scale arithmetic inside an active VF region."""
        full = reg.full_mask()
        low = reg.create_mask("vl32", elem_bits=32)
        high = reg.mask_not(low, exec_mask=full)
        zero = reg.vdups(0.0, cbd.dtypes.float32, mask=full)
        one = reg.vdups(1, cbd.dtypes.int32, mask=full)
        no = reg.vdups(0, cbd.dtypes.int32, mask=full)
        bias_twice = reg.vdups(254, cbd.dtypes.int32, mask=full)
        for c in range(8):
            x = reg.vcast(
                reg.vload_unpack(x_ub, c * 64, unpack_mode=reg.UnpackMode.B16_TO_B32), cbd.dtypes.float32, mask=full)
            x0 = reg.vselect(zero, x, cond_mask=high)
            x1 = reg.vselect(zero, x, cond_mask=low)
            a0 = reg.vreduce_max(reg.vabs(x0, mask=full), mask=full)
            a1 = reg.vreduce_max(reg.vabs(x1, mask=full), mask=full)
            e0 = reg.vreinterpret(reg.vshr(reg.vreinterpret(a0, cbd.dtypes.uint32), 23, mask=full), cbd.dtypes.int32)
            e1 = reg.vreinterpret(reg.vshr(reg.vreinterpret(a1, cbd.dtypes.uint32), 23, mask=full), cbd.dtypes.int32)
            b0 = reg.vmaxs(reg.vadds(e0, -8, mask=full), 114, mask=full)
            b1 = reg.vmaxs(reg.vadds(e1, -8, mask=full), 114, mask=full)
            t0 = reg.vmuls(reg.vreinterpret(reg.vshl(b0, 23, mask=full), cbd.dtypes.float32), 448.0, mask=full)
            t1 = reg.vmuls(reg.vreinterpret(reg.vshl(b1, 23, mask=full), cbd.dtypes.float32), 448.0, mask=full)
            b0 = reg.vadd(b0, reg.vselect(one, no, cond_mask=reg.vgt(a0, t0, mask=full)), mask=full)
            b1 = reg.vadd(b1, reg.vselect(one, no, cond_mask=reg.vgt(a1, t1, mask=full)), mask=full)
            inv0 = reg.vdup(
                reg.vreinterpret(reg.vshl(reg.vsub(bias_twice, b0, mask=full), 23, mask=full), cbd.dtypes.float32),
                mask=full)
            inv1 = reg.vdup(
                reg.vreinterpret(reg.vshl(reg.vsub(bias_twice, b1, mask=full), 23, mask=full), cbd.dtypes.float32),
                mask=full)
            y = reg.vmul(x, reg.vselect(inv1, inv0, cond_mask=high), mask=full)
            y = reg.vmins(reg.vmaxs(y, -448.0, mask=full), 448.0, mask=full)
            reg.vstore_pack(data_ub, c * 64,
                            reg.vcast(y, cbd.dtypes.float8_e4m3fn, mask=full, reg_layout=cbd.RegLayout.ZERO), full,
                            pack_mode=reg.PackMode.B32_TO_B8)
            reg.vstore_first(
                scale_ub, scale_offset + c * 2, reg.vreinterpret_lanes(reg.vshl(b0, 7, mask=full), cbd.dtypes.int16))
            reg.vstore_first(scale_ub, scale_offset + c * 2 + 1,
                             reg.vreinterpret_lanes(reg.vshl(b1, 7, mask=full), cbd.dtypes.int16))
        reg.vmem_bar("vst_vld")

    @cbd.jit
    def _quantize_window_cache_row(self, x_ub, data_ub, scale_ub):
        """512 BF16 -> E4M3 plus 16 numeric BF16 power-of-two scales."""
        with cbd.vf(mode="simd"):
            self._quantize_window_cache_row_vf(x_ub, data_ub, scale_ub)

    @cbd.jit
    def _quantize_window_cache_chunk(self, x_ub, data_ub, scale_ub):
        """One 64-value cache chunk: 64 E4M3 bytes and two BF16 scales."""
        with cbd.vf(mode="simd"):
            full = reg.full_mask()
            low = reg.create_mask("vl32", elem_bits=32)
            high = reg.mask_not(low, exec_mask=full)
            zero = reg.vdups(0.0, cbd.dtypes.float32, mask=full)
            one = reg.vdups(1, cbd.dtypes.int32, mask=full)
            no = reg.vdups(0, cbd.dtypes.int32, mask=full)
            bias_twice = reg.vdups(254, cbd.dtypes.int32, mask=full)
            x = reg.vcast(
                reg.vload_unpack(x_ub, 0, unpack_mode=reg.UnpackMode.B16_TO_B32), cbd.dtypes.float32, mask=full)
            x0 = reg.vselect(zero, x, cond_mask=high)
            x1 = reg.vselect(zero, x, cond_mask=low)
            a0 = reg.vreduce_max(reg.vabs(x0, mask=full), mask=full)
            a1 = reg.vreduce_max(reg.vabs(x1, mask=full), mask=full)
            e0 = reg.vreinterpret(reg.vshr(reg.vreinterpret(a0, cbd.dtypes.uint32), 23, mask=full), cbd.dtypes.int32)
            e1 = reg.vreinterpret(reg.vshr(reg.vreinterpret(a1, cbd.dtypes.uint32), 23, mask=full), cbd.dtypes.int32)
            b0 = reg.vmaxs(reg.vadds(e0, -8, mask=full), 114, mask=full)
            b1 = reg.vmaxs(reg.vadds(e1, -8, mask=full), 114, mask=full)
            t0 = reg.vmuls(reg.vreinterpret(reg.vshl(b0, 23, mask=full), cbd.dtypes.float32), 448.0, mask=full)
            t1 = reg.vmuls(reg.vreinterpret(reg.vshl(b1, 23, mask=full), cbd.dtypes.float32), 448.0, mask=full)
            b0 = reg.vadd(b0, reg.vselect(one, no, cond_mask=reg.vgt(a0, t0, mask=full)), mask=full)
            b1 = reg.vadd(b1, reg.vselect(one, no, cond_mask=reg.vgt(a1, t1, mask=full)), mask=full)
            inv0 = reg.vdup(
                reg.vreinterpret(reg.vshl(reg.vsub(bias_twice, b0, mask=full), 23, mask=full), cbd.dtypes.float32),
                mask=full)
            inv1 = reg.vdup(
                reg.vreinterpret(reg.vshl(reg.vsub(bias_twice, b1, mask=full), 23, mask=full), cbd.dtypes.float32),
                mask=full)
            y = reg.vmul(x, reg.vselect(inv1, inv0, cond_mask=high), mask=full)
            y = reg.vmins(reg.vmaxs(y, -448.0, mask=full), 448.0, mask=full)
            reg.vstore_pack(data_ub, 0,
                            reg.vcast(y, cbd.dtypes.float8_e4m3fn, mask=full, reg_layout=cbd.RegLayout.ZERO), full,
                            pack_mode=reg.PackMode.B32_TO_B8)
            # E8M0 byte b encodes 2**(b-127).  Its BF16 bits are b << 7.
            reg.vstore_first(scale_ub, 0, reg.vreinterpret_lanes(reg.vshl(b0, 7, mask=full), cbd.dtypes.int16))
            reg.vstore_first(scale_ub, 1, reg.vreinterpret_lanes(reg.vshl(b1, 7, mask=full), cbd.dtypes.int16))
            reg.vmem_bar("vst_vld")

    @cbd.jit
    def _dequantize_window_cache_row(self, data_ub, dst_ub, row, base):
        """E4M3 times stored BF16 scale -> BF16, one selected cache row."""
        scale_data = cbd.from_tensor(
            data_ub, cbd.dtypes.bfloat16, cbd.make_layout((data_ub.shape[0], data_ub.shape[1] // 2)))
        with cbd.vf(mode="simd"):
            full = reg.full_mask()
            zero_u = reg.vdups(0, cbd.dtypes.uint32, mask=full)
            one_u = reg.vdups(1, cbd.dtypes.uint32, mask=full)
            scale_values = reg.vcast(reg.vload_unpack(scale_data, row * (data_ub.shape[1] // 2) + (base + 512) // 2,
                                     unpack_mode=reg.UnpackMode.B16_TO_B32), cbd.dtypes.float32, mask=full)
            for c in range(8):
                bits = reg.vload_unpack(
                    data_ub, row * data_ub.shape[1] + base + c * 64, unpack_mode=reg.UnpackMode.B8_TO_B32)
                sign = reg.vbitwise_and(reg.vshr(bits, 7, mask=full), one_u, mask=full)
                exponent = reg.vbitwise_and(
                    reg.vshr(bits, 3, mask=full), reg.vdups(15, cbd.dtypes.uint32, mask=full), mask=full)
                mantissa = reg.vbitwise_and(bits, reg.vdups(7, cbd.dtypes.uint32, mask=full), mask=full)
                normal = reg.vmul(
                    reg.vreinterpret(reg.vshl(
                    reg.vadd(exponent, reg.vdups(120, cbd.dtypes.uint32, mask=full), mask=full), 23, mask=full),
                    cbd.dtypes.float32), reg.vadd(reg.vdups(1.0, cbd.dtypes.float32, mask=full), reg.vmuls(
                    reg.vcast(reg.vreinterpret(mantissa, cbd.dtypes.int32), cbd.dtypes.float32, mask=full), 0.125,
                    mask=full), mask=full), mask=full)
                sub = reg.vmuls(reg.vcast(reg.vreinterpret(mantissa, cbd.dtypes.int32), cbd.dtypes.float32, mask=full),
                                1.0 / 512.0, mask=full)
                val = reg.vselect(sub, normal, cond_mask=reg.veq(exponent, zero_u, mask=full))
                val = reg.vselect(reg.vmuls(val, -1.0, mask=full), val, cond_mask=reg.veq(sign, one_u, mask=full))
                s0 = reg.vreinterpret(reg.vgather_reg(reg.vreinterpret(scale_values, cbd.dtypes.uint32),
                                      reg.vdups(c * 2, cbd.dtypes.uint32, mask=full)), cbd.dtypes.float32)
                s1 = reg.vreinterpret(reg.vgather_reg(reg.vreinterpret(scale_values, cbd.dtypes.uint32),
                                      reg.vdups(c * 2 + 1, cbd.dtypes.uint32, mask=full)), cbd.dtypes.float32)
                half = reg.create_mask("vl32", elem_bits=32)
                high = reg.mask_not(half, exec_mask=full)
                value = reg.vmul(val, reg.vselect(s1, s0, cond_mask=high), mask=full)
                reg.vstore_pack(dst_ub, row * D + c * 64,
                                reg.vcast(value, cbd.dtypes.bfloat16, mask=full, reg_layout=cbd.RegLayout.ZERO), full,
                                pack_mode=reg.PackMode.B32_TO_B16)
            reg.vmem_bar("vst_vld")

    @cbd.jit
    def _align_window_cache_record(self, raw_ub, aligned_ub, row, base):
        # A 544-byte record is 32-byte aligned: copy 512 data bytes and
        # 32 BF16-scale bytes into the padded UB row.
        with cbd.vf(mode="simd"):
            mask_all = reg.full_mask(elem_bits=8)
            mask_scale = reg.create_mask("vl32", elem_bits=8)
            src = row * raw_ub.shape[1] + base
            dst = row * aligned_ub.shape[1]
            reg.vload_unalign_init(raw_ub, src)
            r0 = reg.vload_unalign(raw_ub, src)
            reg.vstore(aligned_ub, dst, r0, mask_all)
            reg.vload_unalign_init(raw_ub, src + 256)
            r1 = reg.vload_unalign(raw_ub, src + 256)
            reg.vstore(aligned_ub, dst + 256, r1, mask_all)
            reg.vload_unalign_init(raw_ub, src + 512)
            rs = reg.vload_unalign(raw_ub, src + 512)
            reg.vstore(aligned_ub, dst + 512, rs, mask_scale)
            reg.vmem_bar("vst_vld")

    @cbd.jit
    def _update_window_cache(
        self, kvn_gm, rope_cos_gm, rope_sin_gm, window_cache_slots_gm, wkc_gm, wvc_gm, wsc_gm, block, nblk):
        """Distribute (token, 64-feature chunk) tasks across the actual AIV count."""
        d = self.attn.d
        rdim = self.rope.rope_dim
        ps = self.attn.page_size
        # Full-register UB allocation; only 32 coefficients cross GM -> UB.
        cos_ub = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.float32, cbd.make_layout((1, rdim)))
        sin_ub = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.float32, cbd.make_layout((1, rdim)))
        kvb_ub = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.bfloat16, cbd.make_layout((1, 64)))
        kv_f_ub = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.float32, cbd.make_layout((1, 64)))
        kv_rot_ub = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.bfloat16, cbd.make_layout((1, 64)))
        data_ub = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.int8, cbd.make_layout((1, 64)))
        scale_ub = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.int16, cbd.make_layout((1, 16)))
        scale_words = cbd.from_tensor(scale_ub, cbd.dtypes.uint32, cbd.make_layout((1, 8)))
        data_words = cbd.from_tensor(data_ub, cbd.dtypes.uint64, cbd.make_layout((1, 8)))
        vec_id = block * 2 + cbd.get_subblock_id()
        vec_num = nblk * 2
        for item in range(vec_id, self.tokens * (d // 64), vec_num):
            tok = item // (d // 64)
            chunk = item % (d // 64)
            cbd.mem_copy(kvb_ub, cbd.tile_slice(kvn_gm, (1, 64), (tok, chunk)),
                         options=cbd.copy_options(l2_cache_ctl=L2_CACHE_DISABLE))
            if chunk == (d // 64) - 1:
                cbd.mem_copy(cbd.tile_slice(cos_ub, (1, 32), (0, 0)), cbd.tile_slice(rope_cos_gm, (1, 32), (tok, 0)))
                cbd.mem_copy(cbd.tile_slice(sin_ub, (1, 32), (0, 0)), cbd.tile_slice(rope_sin_gm, (1, 32), (tok, 0)))
            cbd.vec_sync_all()
            if chunk == (d // 64) - 1:
                self.rope_chunk._upcast_bf16_input(kvb_ub, kv_f_ub)
                self.rope_chunk._apply_rotary_embedding(kv_f_ub, cos_ub, sin_ub, kv_rot_ub)
                cbd.vec_sync_all()
                self._quantize_window_cache_chunk(kv_rot_ub, data_ub, scale_ub)
            else:
                self._quantize_window_cache_chunk(kvb_ub, data_ub, scale_ub)
            cbd.vec_sync_all()
            slot = cbd.dtypes.int64(window_cache_slots_gm[tok])
            if slot >= ps:
                blk = cbd.dtypes.int64(slot // ps)
                off = cbd.dtypes.int64(slot % ps)
                if cbd.const_expr(wkc_gm.stride[0] % 8 == 0):
                    for word_id in range(8):
                        cbd.ops.scalar.vec_store_bypass(
                            wvc_gm.ptr((blk, off * 68 + chunk * 8 + word_id)), data_words[0, word_id])
                    # One aligned store writes the two numeric BF16 scales.
                    scale_off = off * ((d + 32) // 4) + d // 4 + chunk
                    cbd.ops.scalar.vec_store_bypass(wsc_gm.ptr((blk, scale_off)), scale_words[0, 0])
                else:
                    # Byte DMA also supports a page pitch not divisible by 8;
                    # do not form an invalid uint64/uint32 GM dtype view.
                    payload = off * 544 + chunk * 64
                    scale_offset = off * 544 + 512 + chunk * 4
                    cbd.mem_copy(wkc_gm[blk:blk + 1, payload:payload + 64], data_ub)
                    cbd.mem_copy(wkc_gm[blk:blk + 1, scale_offset:scale_offset + 4],
                                 cbd.from_tensor(scale_ub, cbd.dtypes.int8, cbd.make_layout((1, 32)))[0:1, 0:4])
            cbd.vec_sync_all()

    @cbd.jit
    def _apply_query_rope_scale_paired(self, src, scratch, cos_ub, sin_ub, dst, d, scale):
        # D=512, RoPE=64 specialization. Preserve BF16 rounding after RoPE
        # and again after scaling, matching the baseline exactly.
        prefix = d - self.rope.rope_dim
        with cbd.vf(mode="simd"):
            full = reg.full_mask()
            for c in range(prefix // (2 * VECTOR_CHUNK_ELEMENTS)):
                x0 = reg.vload_unpack(src, 2 * c * VECTOR_CHUNK_ELEMENTS, unpack_mode=reg.UnpackMode.B16_TO_B32)
                x1 = reg.vload_unpack(src, (2 * c + 1) * VECTOR_CHUNK_ELEMENTS, unpack_mode=reg.UnpackMode.B16_TO_B32)
                f0 = reg.vcast(x0, cbd.dtypes.float32, mask=full)
                f1 = reg.vcast(x1, cbd.dtypes.float32, mask=full)
                f0 = reg.vmuls(f0, scale, mask=full)
                f1 = reg.vmuls(f1, scale, mask=full)
                b0 = reg.vcast(f0, cbd.dtypes.bfloat16, mask=full, reg_layout=cbd.RegLayout.ZERO)
                b1 = reg.vcast(f1, cbd.dtypes.bfloat16, mask=full, reg_layout=cbd.RegLayout.ZERO)
                reg.vstore_pack(dst, 2 * c * VECTOR_CHUNK_ELEMENTS, b0, full, pack_mode=reg.PackMode.B32_TO_B16)
                reg.vstore_pack(dst, (2 * c + 1) * VECTOR_CHUNK_ELEMENTS, b1, full, pack_mode=reg.PackMode.B32_TO_B16)
            if (prefix // VECTOR_CHUNK_ELEMENTS) % 2:
                offset = prefix - VECTOR_CHUNK_ELEMENTS
                x = reg.vcast(reg.vload_unpack(src, offset, unpack_mode=reg.UnpackMode.B16_TO_B32), cbd.dtypes.float32,
                              mask=full)
                b = reg.vcast(
                    reg.vmuls(x, scale, mask=full), cbd.dtypes.bfloat16, mask=full, reg_layout=cbd.RegLayout.ZERO)
                reg.vstore_pack(dst, offset, b, full, pack_mode=reg.PackMode.B32_TO_B16)
            for c in range(self.rope.rope_dim // VECTOR_CHUNK_ELEMENTS):
                x = reg.vcast(reg.vload_unpack(
                              src, prefix + c * VECTOR_CHUNK_ELEMENTS, unpack_mode=reg.UnpackMode.B16_TO_B32),
                              cbd.dtypes.float32, mask=full)
                reg.vstore(scratch, c * VECTOR_CHUNK_ELEMENTS, x, full)
            reg.vmem_bar("vst_vld")
        with cbd.vf(mode="simd"):
            full = reg.full_mask()
            mask64 = reg.create_mask("vl64", elem_bits=16)
            one = reg.vdups(1, cbd.dtypes.uint32, mask=full)
            rnd = reg.vdups(0x7FFF, cbd.dtypes.uint32, mask=full)
            hi = reg.vdups(0xFFFF0000, cbd.dtypes.uint32, mask=full)

            def round_to_bf16_bits(v):
                b = reg.vreinterpret(v, cbd.dtypes.uint32)
                t = reg.vadd(reg.vadd(b, rnd, mask=full), reg.vbitwise_and(reg.vshr(b, 16, mask=full), one, mask=full),
                             mask=full)
                return reg.vbitwise_and(t, hi, mask=full)

            for c in range(self.rope.rope_dim // VECTOR_CHUNK_ELEMENTS):
                even, odd = reg.vload_deinterleave(scratch, c * VECTOR_CHUNK_ELEMENTS, width="b32")
                co = reg.vload(cos_ub, c * (VECTOR_CHUNK_ELEMENTS // 2))
                si = reg.vload(sin_ub, c * (VECTOR_CHUNK_ELEMENTS // 2))
                ec = reg.vmul(even, co, mask=full)
                oc = reg.vmul(odd, co, mask=full)
                es = reg.vmul(even, si, mask=full)
                os = reg.vmul(odd, si, mask=full)
                oe = reg.vadd(ec, reg.vmuls(os, -1.0, mask=full), mask=full)
                oo = reg.vsub(oc, reg.vmuls(es, -1.0, mask=full), mask=full)
                # Preserve the intermediate BF16 quantization before scale.
                oe = reg.vmuls(reg.vreinterpret(round_to_bf16_bits(oe), cbd.dtypes.float32), scale, mask=full)
                oo = reg.vmuls(reg.vreinterpret(round_to_bf16_bits(oo), cbd.dtypes.float32), scale, mask=full)
                packed = reg.vbitwise_or(
                    reg.vshr(round_to_bf16_bits(oe), 16, mask=full), round_to_bf16_bits(oo), mask=full)
                reg.vstore(dst, prefix + c * VECTOR_CHUNK_ELEMENTS, reg.vreinterpret_lanes(packed, cbd.dtypes.bfloat16),
                           mask64)
            reg.vmem_bar("vst_vld")

    @cbd.jit
    def _prepare_query_and_gather_kv(self, qfull_gm, rope_cos_gm, rope_sin_gm, wkc_gm, wvc_gm, block_table_gm, ckc_gm,
                                     wsc_gm, extra_block_table_gm, cmp_dec_gm, indices_in_kvcache_gm,
                                     extra_indices_in_kvcache_gm, topk_length_gm, extra_topk_length_gm, zero_gm, qb_gm,
                                     kg_gm, block, nblk):
        attn, rope = self.attn, self.rope
        d, k, ps, _bn = attn.d, attn.k, attn.page_size, attn.bn
        gather_k = attn.win_len if self.cmp_decode_indexed else k
        rdim = self.rope.rope_dim
        batch = 16 if self.qkv_packed else self.gather_batch
        cos_ub = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.float32, cbd.make_layout((1, rdim)))
        sin_ub = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.float32, cbd.make_layout((1, rdim)))
        if cbd.const_expr(self.qkv_qpipe):
            qb_ub = cbd.RingBuffer(cbd.MemLoc.UB, cbd.dtypes.bfloat16, cbd.make_layout((1, d)), depth=2)
        else:
            qb_ub = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.bfloat16, cbd.make_layout((1, d)))
        q_f_ub = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.float32, cbd.make_layout((1, d)))
        if cbd.const_expr(self.qkv_qpipe):
            qb_rot_ub = cbd.RingBuffer(cbd.MemLoc.UB, cbd.dtypes.bfloat16, cbd.make_layout((1, d)), depth=2)
        else:
            qb_rot_ub = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.bfloat16, cbd.make_layout((1, d)))
        kb_ub = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.bfloat16, cbd.make_layout((batch, d)))
        if cbd.const_expr(self.qkv_packed):
            # GM records are 544 bytes; pad UB for the full BF16 unpack load.
            fp8_raw_ub = cbd.RingBuffer(cbd.MemLoc.UB, cbd.dtypes.int8, cbd.make_layout((1, 640)), depth=2)
            fp8_ub = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.int8, cbd.make_layout((1, 640)))
            if cbd.const_expr(not self.cmp_decode_indexed):
                cmp_rows_ub = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.bfloat16, cbd.make_layout((batch, d)))
                cmp_rows_ub_1 = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.bfloat16, cbd.make_layout((batch, d)))
        else:
            fp8_raw_ub = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.int8, cbd.make_layout((batch, 800)))
            fp8_ub = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.int8, cbd.make_layout((batch, 640)))
            cmp_rows_ub = kb_ub  # Unused fallback alias; no additional UB allocation.
            cmp_rows_ub_1 = kb_ub
        win_idx_ub = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.int32, cbd.make_layout((1, attn.win_len)))
        if cbd.const_expr(not self.cmp_decode_indexed):
            cmp_idx_ub = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.int32, cbd.make_layout((1, k - attn.win_len)))
        else:
            cmp_idx_ub = win_idx_ub  # Indexed helper owns compressed-index reads.
        inv_sqrt_d = 1.0 / (d**0.5)
        # Small T uses both physical AIVs with unique row ownership. Larger
        # T retains the existing token-local schedule and phase barrier.
        vec_id = block
        vec_num = nblk
        if self.dual_aiv:
            vec_id = block * 2 + cbd.get_subblock_id()
            vec_num = nblk * 2
        tok_begin = 0
        tok_end = self.tokens
        tok_stride = 1
        part = vec_id
        parts = vec_num
        if self.dual_aiv and (2 * self.grid) % self.tokens != 0 and self.tokens < vec_num:
            # Balanced contiguous owner groups also cover T that does not
            # divide the AIV count. Boundaries are ceil(token*V/T): each AIV
            # visits one token, with no duplicated or missing Q/KV row.
            tok_begin = vec_id * self.tokens // vec_num
            tok_end = tok_begin + 1
            owner_begin = (tok_begin * vec_num + self.tokens - 1) // self.tokens
            owner_end = (tok_end * vec_num + self.tokens - 1) // self.tokens
            part = vec_id - owner_begin
            parts = owner_end - owner_begin
        elif self.tokens < vec_num and vec_num % self.tokens == 0:
            blocks_per_token = vec_num // self.tokens
            tok_begin = vec_id // blocks_per_token
            tok_end = tok_begin + 1
            part = vec_id % blocks_per_token
            parts = blocks_per_token
        elif self.tokens >= vec_num:
            tok_begin = vec_id
            tok_stride = vec_num
            part = 0
            parts = 1
        for tok in range(tok_begin, tok_end, tok_stride):
            cbd.mem_copy(cbd.tile_slice(cos_ub, (1, 32), (0, 0)), cbd.tile_slice(rope_cos_gm, (1, 32), (tok, 0)))
            cbd.mem_copy(cbd.tile_slice(sin_ub, (1, 32), (0, 0)), cbd.tile_slice(rope_sin_gm, (1, 32), (tok, 0)))
            qb_t = cbd.tile_slice(qb_gm.view(self.tokens * self.heads, d), (self.heads, d), (tok, 0))
            kg_t = cbd.tile_slice(kg_gm.view(self.tokens * k, d), (k, d), (tok, 0))
            cbd.mem_copy(win_idx_ub, cbd.tile_slice(indices_in_kvcache_gm, (1, attn.win_len), (tok, 0)))
            if cbd.const_expr(not self.cmp_decode_indexed):
                cbd.mem_copy(cmp_idx_ub, cbd.tile_slice(extra_indices_in_kvcache_gm, (1, k - attn.win_len), (tok, 0)))
            cbd.vec_sync_all()
            if self.win_length_stride:
                win_valid = cbd.dtypes.int32(topk_length_gm[tok // self.win_length_stride])
                _mask_index_prefix(win_idx_ub, attn.win_len, win_valid)
            if self.cmp_length_stride and not self.cmp_decode_indexed:
                cmp_valid = cbd.dtypes.int32(extra_topk_length_gm[tok // self.cmp_length_stride])
                _mask_index_prefix(cmp_idx_ub, k - attn.win_len, cmp_valid)
            if self.win_length_stride or self.cmp_length_stride:
                cbd.vec_sync_all()
            # (6) Q partial RoPE + 1/sqrt(d) -> bf16 q (no activation quant)
            for row in range(part, self.heads, parts):
                if cbd.const_expr(self.qkv_qpipe):
                    qb_write = qb_ub.next_write()
                else:
                    qb_write = qb_ub
                cbd.mem_copy(qb_write, cbd.tile_slice(qfull_gm, (1, d), (tok, cbd.dtypes.int64(row))),
                             options=cbd.copy_options(l2_cache_ctl=L2_CACHE_DISABLE))
                if not self.qkv_qpipe:
                    cbd.vec_sync_all()
                if cbd.const_expr(self.qkv_qpipe):
                    qb_read = qb_ub.next_read()
                    qb_rot_write = qb_rot_ub.next_write()
                else:
                    qb_read = qb_ub
                    qb_rot_write = qb_rot_ub
                if self.dual_aiv and d == 512 and rdim == 64:
                    self._apply_query_rope_scale_paired(qb_read, q_f_ub, cos_ub, sin_ub, qb_rot_write, d, inv_sqrt_d)
                    if not self.qkv_qpipe:
                        cbd.vec_sync_all()
                    if cbd.const_expr(self.qkv_qpipe):
                        qb_rot_read = qb_rot_ub.next_read()
                    else:
                        qb_rot_read = qb_rot_ub
                    cbd.mem_copy(cbd.tile_slice(qb_t, (1, d), (row, 0)), qb_rot_read)
                else:
                    rope._upcast_bf16_input(qb_read, q_f_ub)
                    rope._apply_rotary_embedding(q_f_ub, cos_ub, sin_ub, qb_rot_write)
                    if cbd.const_expr(self.qkv_qpipe):
                        qb_rot_read = qb_rot_ub.next_read()
                    else:
                        qb_rot_read = qb_rot_ub
                    self._scale_bf16_query_row(qb_rot_read, qb_t, row, d, inv_sqrt_d)
                if not self.qkv_qpipe:
                    cbd.vec_sync_all()
            if self.qkv_qpipe:
                cbd.vec_sync_all()
            # 两路索引分别定位各自cache。提供页表时，按token所属batch
            # 将逻辑页映射到物理页；不提供时直接解释为物理行号。
            # Indexed strategy fills only window rows here; its compressed
            # rows are loaded and decoded by the separate AIV gather helper.
            if self.qkv_packed:
                # Window: MTE2 depth2 aligned record ring -> native decode.
                # One contiguous output batch per AIV at Kw=128.
                for j0 in range(part * batch, attn.win_len, parts * batch):
                    for b in range(batch):
                        index = cbd.dtypes.int32(win_idx_ub[0, j0 + b])
                        if index >= 0:
                            page = self.cache_addressing.page(index, block_table_gm, tok)
                            off = cbd.dtypes.int64(index % ps)
                            byte_off = off * 544
                            fp8_write = fp8_raw_ub.next_write()
                            cbd.mem_copy(cbd.tile_slice(fp8_write, (1, 544), (0, 0)),
                                         wkc_gm[page:page + 1, byte_off:byte_off + 544])
                            fp8_read = fp8_raw_ub.next_read()
                            self.win_decoder.decode(fp8_read, cbd.tile_slice(kb_ub, (1, d), (b, 0)), 0, 0)
                        else:
                            cbd.mem_copy(cbd.tile_slice(kb_ub, (1, d), (b, 0)), zero_gm)
                    cbd.vec_sync_all()
                    cbd.mem_copy(cbd.tile_slice(kg_t, (batch, d), (j0 // batch, 0)), kb_ub)
                    cbd.vec_sync_all()
                if cbd.const_expr(not self.cmp_decode_indexed):
                    # Events 6/7 protect each UB batch until MTE3 drains its store, including an odd last batch.
                    nbatches = (k - attn.win_len - part * batch + parts * batch - 1) // (parts * batch)
                    for b in range(batch):
                        index = cbd.dtypes.int32(cmp_idx_ub[0, part * batch + b])
                        if index >= 0:
                            page = self.compressed_cache_addressing.page(index, extra_block_table_gm, tok)
                            off = cbd.dtypes.int64(index % self.compressed_page_size)
                            cbd.mem_copy(cbd.tile_slice(cmp_rows_ub, (1, d), (b, 0)),
                                         cbd.tile_slice(cmp_dec_gm[page, None, None], (1, d), (off, 0)))
                        else:
                            cbd.mem_copy(cbd.tile_slice(cmp_rows_ub, (1, d), (b, 0)), zero_gm)
                    cbd.ops.sync.vec_sync_notify(cbd.PIPE.MTE2, cbd.PIPE.MTE3, 6)
                    for step in range(nbatches):
                        if step + 1 < nbatches:
                            jnext = part * batch + (step + 1) * parts * batch
                            if step % 2 == 0:
                                if step > 0:
                                    cbd.ops.sync.vec_sync_wait(cbd.PIPE.MTE3, cbd.PIPE.MTE2, 7)
                                for b in range(batch):
                                    index = cbd.dtypes.int32(cmp_idx_ub[0, jnext + b])
                                    if index >= 0:
                                        page = self.compressed_cache_addressing.page(index, extra_block_table_gm, tok)
                                        off = cbd.dtypes.int64(index % self.compressed_page_size)
                                        cbd.mem_copy(cbd.tile_slice(cmp_rows_ub_1, (1, d), (b, 0)),
                                                     cbd.tile_slice(cmp_dec_gm[page, None, None], (1, d), (off, 0)))
                                    else:
                                        cbd.mem_copy(cbd.tile_slice(cmp_rows_ub_1, (1, d), (b, 0)), zero_gm)
                                cbd.ops.sync.vec_sync_notify(cbd.PIPE.MTE2, cbd.PIPE.MTE3, 7)
                            else:
                                cbd.ops.sync.vec_sync_wait(cbd.PIPE.MTE3, cbd.PIPE.MTE2, 6)
                                for b in range(batch):
                                    index = cbd.dtypes.int32(cmp_idx_ub[0, jnext + b])
                                    if index >= 0:
                                        page = self.compressed_cache_addressing.page(index, extra_block_table_gm, tok)
                                        off = cbd.dtypes.int64(index % self.compressed_page_size)
                                        cbd.mem_copy(cbd.tile_slice(cmp_rows_ub, (1, d), (b, 0)),
                                                     cbd.tile_slice(cmp_dec_gm[page, None, None], (1, d), (off, 0)))
                                    else:
                                        cbd.mem_copy(cbd.tile_slice(cmp_rows_ub, (1, d), (b, 0)), zero_gm)
                                cbd.ops.sync.vec_sync_notify(cbd.PIPE.MTE2, cbd.PIPE.MTE3, 6)
                        j0 = part * batch + step * parts * batch
                        if step % 2 == 0:
                            cbd.ops.sync.vec_sync_wait(cbd.PIPE.MTE2, cbd.PIPE.MTE3, 6)
                            cbd.mem_copy(
                                cbd.tile_slice(kg_t, (batch, d), ((j0 + attn.win_len) // batch, 0)), cmp_rows_ub)
                            cbd.ops.sync.vec_sync_notify(cbd.PIPE.MTE3, cbd.PIPE.MTE2, 6)
                        else:
                            cbd.ops.sync.vec_sync_wait(cbd.PIPE.MTE2, cbd.PIPE.MTE3, 7)
                            cbd.mem_copy(
                                cbd.tile_slice(kg_t, (batch, d), ((j0 + attn.win_len) // batch, 0)), cmp_rows_ub_1)
                            cbd.ops.sync.vec_sync_notify(cbd.PIPE.MTE3, cbd.PIPE.MTE2, 7)
                    cbd.ops.sync.vec_sync_wait(cbd.PIPE.MTE3, cbd.PIPE.MTE2, 6)
                    if nbatches > 1:
                        cbd.ops.sync.vec_sync_wait(cbd.PIPE.MTE3, cbd.PIPE.MTE2, 7)
                    cbd.vec_sync_all()
            else:
                j_begin = part * batch if self.qkv_packed else part
                for j0 in range(j_begin, gather_k, parts * batch):
                    for b in range(batch):
                        j = j0 + b if self.qkv_packed else j0 + b * parts
                        if j < gather_k:
                            index = cbd.dtypes.int32(0)
                            if j < attn.win_len:
                                index = cbd.dtypes.int32(win_idx_ub[0, j])
                            else:
                                index = cbd.dtypes.int32(cmp_idx_ub[0, j - attn.win_len])
                            if index >= 0:
                                off = cbd.dtypes.int64(index % ps)
                                if j < attn.win_len:
                                    page = self.cache_addressing.page(index, block_table_gm, tok)
                                    byte_off = off * 544
                                    base = byte_off % 32
                                    aligned = byte_off - base
                                    cbd.mem_copy(cbd.tile_slice(fp8_raw_ub, (1, 544), (b, 0)),
                                                 wkc_gm[page:page + 1, aligned:aligned + 544])
                                else:
                                    page = self.compressed_cache_addressing.page(index, extra_block_table_gm, tok)
                                    off = cbd.dtypes.int64(index % self.compressed_page_size)
                                    cbd.mem_copy(cbd.tile_slice(kb_ub, (1, d), (b, 0)),
                                                 cbd.tile_slice(cmp_dec_gm[page, None, None], (1, d), (off, 0)))
                            else:
                                cbd.mem_copy(cbd.tile_slice(kb_ub, (1, d), (b, 0)), zero_gm)
                    cbd.vec_sync_all()
                    for b in range(batch):
                        j = j0 + b if self.qkv_packed else j0 + b * parts
                        if j < gather_k:
                            index = cbd.dtypes.int32(0)
                            if j < attn.win_len:
                                index = cbd.dtypes.int32(win_idx_ub[0, j])
                            else:
                                index = cbd.dtypes.int32(cmp_idx_ub[0, j - attn.win_len])
                            if index >= 0:
                                if j < attn.win_len:
                                    base = (cbd.dtypes.int64(index % ps) * 544) % 32
                                    self._align_window_cache_record(fp8_raw_ub, fp8_ub, b, base)
                                    if not self.qkv_packed:
                                        cbd.vec_sync_all()
                                    self._dequantize_window_cache_row(fp8_ub, kb_ub, b, 0)
                    cbd.vec_sync_all()
                    if self.qkv_packed:
                        cbd.mem_copy(cbd.tile_slice(kg_t, (batch, d), (j0 // batch, 0)), kb_ub)
                    else:
                        for b in range(batch):
                            j = j0 + b * parts
                            if j < gather_k:
                                cbd.mem_copy(
                                    cbd.tile_slice(kg_t, (1, d), (j, 0)), cbd.tile_slice(kb_ub, (1, d), (b, 0)))
                    cbd.vec_sync_all()

    @cbd.jit
    def _mask_attention_scores(self, s_ub, win_idx_ub, cmp_idx_ub, score_ub, k):
        with cbd.vf(mode="simd"):
            full = reg.full_mask()
            zero = reg.vdups(0, cbd.dtypes.int32, mask=full)
            neg = reg.vdups(NEG_INF, cbd.dtypes.float32, mask=full)
            for c in range(k // VECTOR_CHUNK_ELEMENTS):
                if c * VECTOR_CHUNK_ELEMENTS < self.attn.win_len:
                    idx = reg.vload(win_idx_ub, c * VECTOR_CHUNK_ELEMENTS)
                    invalid = reg.vlt(idx, zero, mask=full)
                    s = reg.vload(s_ub, c * VECTOR_CHUNK_ELEMENTS)
                    reg.vstore(score_ub, c * VECTOR_CHUNK_ELEMENTS, reg.vselect(neg, s, cond_mask=invalid), full)
                else:
                    idx = reg.vload(cmp_idx_ub, c * VECTOR_CHUNK_ELEMENTS - self.attn.win_len)
                    invalid = reg.vlt(idx, zero, mask=full)
                    s = reg.vload(s_ub, c * VECTOR_CHUNK_ELEMENTS)
                    reg.vstore(score_ub, c * VECTOR_CHUNK_ELEMENTS, reg.vselect(neg, s, cond_mask=invalid), full)
            reg.vmem_bar("vst_vld")

    @cbd.jit
    def _compute_sink_softmax_statistics_online(self, score_ub, sink_ub, p_ub, denom_ub):
        """Online (m,l) reduction over K chunks, including the attn_sink logit.

        This is the numerical recurrence only: QK still stages S in GM and
        PV still consumes a completed bf16 P in GM.  The later C/V pipeline
        can consume these same (m,l) states without changing the math.

        UB footprint: score/p = 2*K*4 B, attn_sink/denom = 8 B;
        at K=640 this is 5,128 B, far below the 256 KiB UB limit.
        """
        with cbd.vf(mode="simd"):
            full = reg.full_mask()
            m = reg.vload_broadcast(sink_ub, 0)
            sum_exp = reg.vdups(1.0, cbd.dtypes.float32, mask=full)
            for c in range(self.attn.k // VECTOR_CHUNK_ELEMENTS):
                s = reg.vload(score_ub, c * VECTOR_CHUNK_ELEMENTS)
                tile_max = reg.vreduce_max(s, mask=full)
                new_m = reg.vdup(reg.vmax(m, tile_max, mask=full), mask=full)
                alpha = reg.vexp_sub(m, new_m, mask=full)
                tile_sum = reg.vreduce_sum(reg.vexp_sub(s, new_m, mask=full), mask=full)
                sum_exp = reg.vadd(reg.vmul(sum_exp, alpha, mask=full), tile_sum, mask=full)
                m = new_m
            for c in range(self.attn.k // VECTOR_CHUNK_ELEMENTS):
                p = reg.vexp_sub(reg.vload(score_ub, c * VECTOR_CHUNK_ELEMENTS), m, mask=full)
                reg.vstore(p_ub, c * VECTOR_CHUNK_ELEMENTS, p, full)
            reg.vstore_first(denom_ub, 0, sum_exp)
            reg.vmem_bar("vst_vld")

    @cbd.jit
    def _run_attention_softmax(self, s_gm, indices_in_kvcache_gm, extra_indices_in_kvcache_gm, attn_sink_gm, p_gm,
                               topk_length_gm, extra_topk_length_gm, block, nblk):
        if self.dual_aiv and self.softmax_batch_rows:
            self._run_softmax_batched_heads(s_gm, indices_in_kvcache_gm, extra_indices_in_kvcache_gm, attn_sink_gm,
                                            p_gm, topk_length_gm, extra_topk_length_gm, block, nblk)
        elif self.dual_aiv:
            self._run_softmax_all_aivs(s_gm, indices_in_kvcache_gm, extra_indices_in_kvcache_gm, attn_sink_gm, p_gm,
                                       topk_length_gm, extra_topk_length_gm, block, nblk)
        else:
            self._run_softmax_by_token(s_gm, indices_in_kvcache_gm, extra_indices_in_kvcache_gm, attn_sink_gm, p_gm,
                                       topk_length_gm, extra_topk_length_gm, block, nblk)

    @cbd.jit
    def _compute_masked_sink_softmax_rows(self, scores_ub, window_indices_ub, compressed_indices_ub, attention_sink_ub,
                                          masked_scores_ub, exponentials_ub, probabilities_ub, key_count, head_start,
                                          row_count):
        """Keep mask, FP32 statistics and BF16 normalization in one VF."""
        with cbd.vf(mode="simd"):
            for row in range(row_count):
                lane_mask = reg.full_mask()
                zero_index = reg.vdups(0, cbd.dtypes.int32, mask=lane_mask)
                negative_logit = reg.vdups(NEG_INF, cbd.dtypes.float32, mask=lane_mask)
                row_max = reg.vdups(NEG_INF, cbd.dtypes.float32, mask=lane_mask)
                for chunk in range(key_count // VECTOR_CHUNK_ELEMENTS):
                    cache_index = reg.vdups(0, cbd.dtypes.int32, mask=lane_mask)
                    if chunk * VECTOR_CHUNK_ELEMENTS < self.attn.win_len:
                        cache_index = reg.vload(window_indices_ub, chunk * VECTOR_CHUNK_ELEMENTS)
                    else:
                        cache_index = reg.vload(
                            compressed_indices_ub, chunk * VECTOR_CHUNK_ELEMENTS - self.attn.win_len)
                    masked_score = reg.vselect(negative_logit,
                                               reg.vload(scores_ub, row * key_count + chunk * VECTOR_CHUNK_ELEMENTS),
                                               cond_mask=reg.vlt(cache_index, zero_index, mask=lane_mask))
                    reg.vstore(masked_scores_ub, chunk * VECTOR_CHUNK_ELEMENTS, masked_score, lane_mask)
                    row_max = reg.vmax(row_max, reg.vreduce_max(masked_score, mask=lane_mask), mask=lane_mask)
                reg.vmem_bar("vst_vld")
                sink = reg.vload_broadcast(attention_sink_ub, head_start + row)
                row_max = reg.vdup(reg.vmax(row_max, sink, mask=lane_mask), mask=lane_mask)
                row_sum = reg.vdups(0.0, cbd.dtypes.float32, mask=lane_mask)
                for chunk in range(key_count // VECTOR_CHUNK_ELEMENTS):
                    value = reg.vexp_sub(
                        reg.vload(masked_scores_ub, chunk * VECTOR_CHUNK_ELEMENTS), row_max, mask=lane_mask)
                    reg.vstore(exponentials_ub, chunk * VECTOR_CHUNK_ELEMENTS, value, lane_mask)
                    row_sum = reg.vadd(row_sum, reg.vreduce_sum(value, mask=lane_mask), mask=lane_mask)
                denominator = reg.vdup(
                    reg.vadd(row_sum, reg.vexp_sub(sink, row_max, mask=lane_mask), mask=lane_mask), mask=lane_mask)
                reg.vmem_bar("vst_vld")
                for chunk in range(key_count // VECTOR_CHUNK_ELEMENTS):
                    probability = reg.vdiv(
                        reg.vload(exponentials_ub, chunk * VECTOR_CHUNK_ELEMENTS), denominator, mask=lane_mask)
                    reg.vstore_pack(
                        probabilities_ub, row * key_count + chunk * VECTOR_CHUNK_ELEMENTS,
                        reg.vcast(probability, cbd.dtypes.bfloat16, mask=lane_mask, reg_layout=cbd.RegLayout.ZERO),
                        lane_mask, pack_mode=reg.PackMode.B32_TO_B16)
                reg.vmem_bar("vst_vld")

    @cbd.jit
    def _run_softmax_batched_heads(self, scores_gm, window_indices_gm, compressed_indices_gm, attention_sink_gm,
                                   probabilities_gm, window_topk_length_gm, compressed_topk_length_gm, block, nblk):
        """One contiguous Score/P transaction per token/head owner."""
        key_count = self.attn.k
        rows_per_owner = self.softmax_batch_rows
        owners_per_token = 2 * self.grid // self.tokens
        vec_id = block * 2 + cbd.get_subblock_id()
        token = vec_id // owners_per_token
        owner_index = vec_id % owners_per_token
        head_start = owner_index * rows_per_owner
        row_count = min(rows_per_owner, self.heads - head_start)
        scores_ub = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.float32, cbd.make_layout((rows_per_owner, key_count)))
        probabilities_ub = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.bfloat16, cbd.make_layout((rows_per_owner, key_count)))
        window_indices_ub = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.int32, cbd.make_layout((1, self.attn.win_len)))
        compressed_indices_ub = cbd.Buffer(
            cbd.MemLoc.UB, cbd.dtypes.int32, cbd.make_layout((1, key_count - self.attn.win_len)))
        attention_sink_ub = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.float32, cbd.make_layout((1, self.heads)))
        masked_scores_ub = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.float32, cbd.make_layout((key_count,)))
        exponentials_ub = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.float32, cbd.make_layout((key_count,)))
        if head_start < self.heads:
            token_scores = cbd.tile_slice(
                scores_gm.view(self.tokens * self.heads, key_count), (self.heads, key_count), (token, 0))
            token_probabilities = cbd.tile_slice(
                probabilities_gm.view(self.tokens * self.heads, key_count), (self.heads, key_count), (token, 0))
            cbd.mem_copy(scores_ub, cbd.tile_slice(token_scores, (rows_per_owner, key_count), (owner_index, 0)),
                         options=cbd.copy_options(l2_cache_ctl=L2_CACHE_DISABLE))
            cbd.mem_copy(window_indices_ub, cbd.tile_slice(window_indices_gm, (1, self.attn.win_len), (token, 0)))
            cbd.mem_copy(compressed_indices_ub,
                         cbd.tile_slice(compressed_indices_gm, (1, key_count - self.attn.win_len), (token, 0)))
            cbd.mem_copy(attention_sink_ub, attention_sink_gm)
            cbd.vec_sync_all()
            if self.win_length_stride:
                _mask_index_prefix(window_indices_ub, self.attn.win_len,
                                   cbd.dtypes.int32(window_topk_length_gm[token // self.win_length_stride]))
            if self.cmp_length_stride:
                _mask_index_prefix(compressed_indices_ub, key_count - self.attn.win_len,
                                   cbd.dtypes.int32(compressed_topk_length_gm[token // self.cmp_length_stride]))
            self._compute_masked_sink_softmax_rows(scores_ub, window_indices_ub, compressed_indices_ub,
                                                   attention_sink_ub, masked_scores_ub, exponentials_ub,
                                                   probabilities_ub, key_count, head_start, row_count)
            cbd.vec_sync_all()
            # DMA bounds follow the UB source; clip the partial head batch explicitly.
            cbd.mem_copy(cbd.tile_slice(token_probabilities, (rows_per_owner, key_count), (owner_index, 0)),
                         probabilities_ub[:row_count, :key_count])
            cbd.vec_sync_all()

    @cbd.jit
    def _run_softmax_all_aivs(self, s_gm, indices_in_kvcache_gm, extra_indices_in_kvcache_gm, attn_sink_gm, p_gm,
                              topk_length_gm, extra_topk_length_gm, block, nblk):
        """Distribute T*heads softmax rows over both AIVs of every block."""
        attn = self.attn
        k = attn.k
        s_ub = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.float32, cbd.make_layout((1, k)))
        win_idx_ub = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.int32, cbd.make_layout((1, attn.win_len)))
        cmp_idx_ub = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.int32, cbd.make_layout((1, k - attn.win_len)))
        sink_ub = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.float32, cbd.make_layout((1, 1)))
        score_ub = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.float32, cbd.make_layout((k,)))
        p_ub = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.float32, cbd.make_layout((k,)))
        pb_ub = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.bfloat16, cbd.make_layout((1, k)))
        vec_id = block * 2 + cbd.get_subblock_id()
        vec_num = nblk * 2
        score_rows = s_gm.view(self.tokens * self.heads, k)
        probability_rows = p_gm.view(self.tokens * self.heads, k)
        for item in range(vec_id, self.tokens * self.heads, vec_num):
            tok = item // self.heads
            row = item % self.heads
            s_tok = cbd.tile_slice(score_rows, (self.heads, k), (tok, 0))
            p_tok = cbd.tile_slice(probability_rows, (self.heads, k), (tok, 0))
            cbd.mem_copy(win_idx_ub, cbd.tile_slice(indices_in_kvcache_gm, (1, attn.win_len), (tok, 0)))
            cbd.mem_copy(cmp_idx_ub, cbd.tile_slice(extra_indices_in_kvcache_gm, (1, k - attn.win_len), (tok, 0)))
            cbd.mem_copy(s_ub, cbd.tile_slice(s_tok, (1, k), (row, 0)),
                         options=cbd.copy_options(l2_cache_ctl=L2_CACHE_DISABLE))
            cbd.mem_copy(sink_ub, cbd.tile_slice(attn_sink_gm, (1, 1), (0, row)))
            cbd.vec_sync_all()
            if self.win_length_stride:
                win_valid = cbd.dtypes.int32(topk_length_gm[tok // self.win_length_stride])
                _mask_index_prefix(win_idx_ub, attn.win_len, win_valid)
            if self.cmp_length_stride:
                cmp_valid = cbd.dtypes.int32(extra_topk_length_gm[tok // self.cmp_length_stride])
                _mask_index_prefix(cmp_idx_ub, k - attn.win_len, cmp_valid)
            self._compute_masked_sink_softmax_rows(
                s_ub, win_idx_ub, cmp_idx_ub, sink_ub, score_ub, p_ub, pb_ub, k, 0, 1)
            cbd.vec_sync_all()
            cbd.mem_copy(cbd.tile_slice(p_tok, (1, k), (row, 0)), pb_ub)
            cbd.vec_sync_all()

    @cbd.jit
    def _run_softmax_by_token(self, s_gm, indices_in_kvcache_gm, extra_indices_in_kvcache_gm, attn_sink_gm, p_gm,
                              topk_length_gm, extra_topk_length_gm, block, nblk):
        """Token-wise masked attn_sink softmax from Cube scores to BF16 P[H,K]."""
        attn = self.attn
        k = attn.k
        s_ub = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.float32, cbd.make_layout((1, k)))
        # One token's indices are reused by several head rows. They have a
        # single UB lifetime, not a FIFO transaction per head consumption.
        win_idx_ub = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.int32, cbd.make_layout((1, attn.win_len)))
        cmp_idx_ub = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.int32, cbd.make_layout((1, k - attn.win_len)))
        sink_ub = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.float32, cbd.make_layout((1, 1)))
        score_ub = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.float32, cbd.make_layout((k,)))
        p_ub = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.float32, cbd.make_layout((k,)))
        denom_ub = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.float32, cbd.make_layout((1, 1)))
        pb_ub = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.bfloat16, cbd.make_layout((1, k)))
        score_rows = s_gm.view(self.tokens * self.heads, k)
        probability_rows = p_gm.view(self.tokens * self.heads, k)
        for tok in range(self.tokens):
            s_tok = cbd.tile_slice(score_rows, (self.heads, k), (tok, 0))
            p_tok = cbd.tile_slice(probability_rows, (self.heads, k), (tok, 0))
            # idx is shared by every head row of a token: load it once.
            cbd.mem_copy(win_idx_ub, cbd.tile_slice(indices_in_kvcache_gm, (1, attn.win_len), (tok, 0)))
            cbd.mem_copy(cmp_idx_ub, cbd.tile_slice(extra_indices_in_kvcache_gm, (1, k - attn.win_len), (tok, 0)))
            if self.win_length_stride or self.cmp_length_stride:
                cbd.vec_sync_all()
            if self.win_length_stride:
                win_valid = cbd.dtypes.int32(topk_length_gm[tok // self.win_length_stride])
                _mask_index_prefix(win_idx_ub, attn.win_len, win_valid)
            if self.cmp_length_stride:
                cmp_valid = cbd.dtypes.int32(extra_topk_length_gm[tok // self.cmp_length_stride])
                _mask_index_prefix(cmp_idx_ub, k - attn.win_len, cmp_valid)
            for row in range(block, self.heads, nblk):
                cbd.mem_copy(s_ub, cbd.tile_slice(s_tok, (1, k), (row, 0)),
                             options=cbd.copy_options(l2_cache_ctl=L2_CACHE_DISABLE))
                cbd.mem_copy(sink_ub, cbd.tile_slice(attn_sink_gm, (1, 1), (0, row)))
                cbd.vec_sync_all()
                self._mask_attention_scores(s_ub, win_idx_ub, cmp_idx_ub, score_ub, k)
                # The recurrence is neutral at the target T=16 shape but
                # regresses T=8 by 3-5%; keep the old two-pass path elsewhere
                # until QK/softmax/PV are converted to a real C/V pipeline.
                if self.tokens == 16:
                    self._compute_sink_softmax_statistics_online(score_ub, sink_ub, p_ub, denom_ub)
                else:
                    attn._compute_sink_softmax_statistics(score_ub, sink_ub, p_ub, denom_ub)
                with cbd.vf(mode="simd"):
                    full = reg.full_mask()
                    denom_b = reg.vload_broadcast(denom_ub, 0)
                    for c in range(k // VECTOR_CHUNK_ELEMENTS):
                        p = reg.vdiv(reg.vload(p_ub, c * VECTOR_CHUNK_ELEMENTS), denom_b, mask=full)
                        reg.vstore_pack(pb_ub, c * VECTOR_CHUNK_ELEMENTS,
                                        reg.vcast(p, cbd.dtypes.bfloat16, mask=full, reg_layout=cbd.RegLayout.ZERO),
                                        full, pack_mode=reg.PackMode.B32_TO_B16)
                    reg.vmem_bar("vst_vld")
                cbd.vec_sync_all()
                cbd.mem_copy(cbd.tile_slice(p_tok, (1, k), (row, 0)), pb_ub)
                cbd.vec_sync_all()

    @cbd.jit
    def _run_probability_value_matmul(self, out_gm, p_gm, v_gm, block, nblk):
        """BF16 Cube PV O[T,H,D] = P[T,H,K] @ V[T,K,D], all tokens.

        The ``(token, N-tile)`` work is flattened over the whole launch grid
        (``nblk``) instead of the ``n/base_n`` Cube blocks, so every block
        shares the PV work (probe ``probe_pv_owner.py``: nblk=8 -> 95us,
        nblk=32 -> 39us).
        """
        cbd.vec_sync_all()
        cbd.onchip_rewind(reset_sync_id=True)
        n_tiles_pv = self.pv.n // self.pv.base_n
        if self.tokens <= self.grid and not self.flat_attention_tiles:
            bpt_pv = max(1, self.grid // self.tokens)
            nt_per_pv = (n_tiles_pv + bpt_pv - 1) // bpt_pv
            self.pv.compute_owned_tiles(out_gm, p_gm, v_gm, block, self.tokens, bpt_pv, nt_per_pv)
        else:
            self.pv.compute_flat_tiles(out_gm, p_gm, v_gm, block, nblk, self.tokens)

    @cbd.jit
    def _run_small_k_attention_pipeline(self, qb_gm, kg_gm, indices_in_kvcache_gm, extra_indices_in_kvcache_gm,
                                        attn_sink_gm, out_gm, topk_length_gm, extra_topk_length_gm, block, nblk):
        """H64 aligned CV template; H8/H16 never enter this branch."""
        if self.tokens == 16 and self.grid == 32:
            pipe = _SmallKAttentionPipeline(self.k, tile_m=self.cv_tile_m)
            tok = block // 2
            hm = block % 2
            q_tok = cbd.tile_slice(qb_gm.view(self.tokens * self.heads, D), (self.heads, D), (tok, 0))
            kv_tok = cbd.tile_slice(kg_gm.view(self.tokens * self.k, D), (self.k, D), (tok, 0))
            win_idx_tok = cbd.tile_slice(indices_in_kvcache_gm, (1, self.win_len), (tok, 0))
            cmp_idx_tok = cbd.tile_slice(extra_indices_in_kvcache_gm, (1, self.k - self.win_len), (tok, 0))
            out_tok = cbd.tile_slice(out_gm.view(self.tokens * self.heads, D), (self.heads, D), (tok, 0))
            h0 = hm * pipe.tile_m
            win_valid = cbd.dtypes.int32(self.win_len)
            cmp_valid = cbd.dtypes.int32(self.k - self.win_len)
            if self.win_length_stride:
                win_valid = cbd.dtypes.int32(topk_length_gm[tok // self.win_length_stride])
            if self.cmp_length_stride:
                cmp_valid = cbd.dtypes.int32(extra_topk_length_gm[tok // self.cmp_length_stride])
            pipe.run_attention_head_tile(q_tok[h0:h0 + pipe.tile_m, 0:D], kv_tok, win_idx_tok, cmp_idx_tok,
                                         self.win_len, win_valid, cmp_valid,
                                         bool(self.win_length_stride or self.cmp_length_stride), attn_sink_gm,
                                         out_tok[h0:h0 + pipe.tile_m, 0:D], h0)
        else:
            pipe = _SmallKAttentionPipeline(self.k, tile_m=self.cv_tile_m)
            for tok in range(block, self.tokens, nblk):
                q_tok = cbd.tile_slice(qb_gm.view(self.tokens * self.heads, D), (self.heads, D), (tok, 0))
                kv_tok = cbd.tile_slice(kg_gm.view(self.tokens * self.k, D), (self.k, D), (tok, 0))
                win_idx_tok = cbd.tile_slice(indices_in_kvcache_gm, (1, self.win_len), (tok, 0))
                cmp_idx_tok = cbd.tile_slice(extra_indices_in_kvcache_gm, (1, self.k - self.win_len), (tok, 0))
                out_tok = cbd.tile_slice(out_gm.view(self.tokens * self.heads, D), (self.heads, D), (tok, 0))
                win_valid = cbd.dtypes.int32(self.win_len)
                cmp_valid = cbd.dtypes.int32(self.k - self.win_len)
                if self.win_length_stride:
                    win_valid = cbd.dtypes.int32(topk_length_gm[tok // self.win_length_stride])
                if self.cmp_length_stride:
                    cmp_valid = cbd.dtypes.int32(extra_topk_length_gm[tok // self.cmp_length_stride])
                for hm in range(self.heads // pipe.tile_m):
                    h0 = hm * pipe.tile_m
                    pipe.run_attention_head_tile(q_tok[h0:h0 + pipe.tile_m, 0:D], kv_tok, win_idx_tok, cmp_idx_tok,
                                                 self.win_len, win_valid, cmp_valid,
                                                 bool(self.win_length_stride or self.cmp_length_stride), attn_sink_gm,
                                                 out_tok[h0:h0 + pipe.tile_m, 0:D], h0)

    @cbd.jit
    def _prepare_sequence_indices(self, indices_in_kvcache_gm, extra_indices_in_kvcache_gm, topk_length_gm,
                                  extra_topk_length_gm, block_table_gm, extra_block_table_gm, cu_seqlens_qo_gm,
                                  seqused_q_gm, cache_seqlens_gm, extra_cache_seqlens_gm, window_cache_slots_gm,
                                  win_out, cmp_out, slot_out, win_pages, cmp_pages, query_metadata_gm):
        """Publish filtered physical indices and write slots before any cache consumer reads them."""
        self.sequence_filter.run(indices_in_kvcache_gm, extra_indices_in_kvcache_gm, topk_length_gm,
                                 extra_topk_length_gm, block_table_gm, extra_block_table_gm, cu_seqlens_qo_gm,
                                 seqused_q_gm, cache_seqlens_gm, extra_cache_seqlens_gm, window_cache_slots_gm,
                                 win_out, cmp_out, slot_out,
                                 cbd.get_block_idx() * 2 + cbd.get_subblock_id(), cbd.get_block_num() * 2,
                                 win_pages, cmp_pages, query_metadata_gm)
        cbd.vec_sync_all()
        # P0 uses disjoint buffers; its B0 barrier publishes indices on the small-token schedule.
        # Sequence scratch is dead after the local drain; recycle its buffer IDs.
        cbd.onchip_rewind(reset_sync_id=True)
        if cbd.const_expr(not self.small_token_vector_schedule):
            cbd.global_sync_all(flag_ids=(0, 1, 2))

    @cbd.jit
    def _mega_mla_body(self, hidden_states_gm: cbd.Tensor, query_norm_weight_gm: cbd.Tensor,
                       kv_norm_weight_gm: cbd.Tensor, query_down_proj_weight_gm: cbd.Tensor,
                       kv_proj_weight_gm: cbd.Tensor, query_up_proj_weight_gm: cbd.Tensor,
                       query_down_proj_scale_gm: cbd.Tensor, kv_proj_scale_gm: cbd.Tensor,
                       query_up_proj_scale_gm: cbd.Tensor, k_cache_gm: cbd.Tensor, extra_k_cache_gm: cbd.Tensor,
                       indices_in_kvcache_gm: cbd.Tensor, extra_indices_in_kvcache_gm: cbd.Tensor,
                       attn_sink_gm: cbd.Tensor, rope_cos_gm: cbd.Tensor, rope_sin_gm: cbd.Tensor,
                       window_cache_slots_gm: cbd.Tensor, block_table_gm: cbd.Tensor, extra_block_table_gm: cbd.Tensor,
                       topk_length_gm: cbd.Tensor, extra_topk_length_gm: cbd.Tensor, out_gm: cbd.Tensor,
                       workspace_gm: cbd.Tensor, workspace_bf16_gm: cbd.Tensor, workspace_fp8_gm: cbd.Tensor,
                       workspace_e8m0_gm: cbd.Tensor, workspace_int32_gm: cbd.Tensor, cu_seqlens_qo_gm=None,
                       seqused_q_gm=None, cache_seqlens_gm=None, extra_cache_seqlens_gm=None, query_metadata_gm=None):
        """Bind GM views once, resolve optional sequence routing, then run projection, cache and attention stages."""
        # All private GM intermediates are disjoint views of one allocation.
        # Existing phase barriers publish them across their producer/consumer cores.
        w = self.workspace_layout.bind(
            workspace_gm, workspace_bf16_gm, workspace_fp8_gm, workspace_e8m0_gm, workspace_int32_gm)
        if cbd.const_expr(cu_seqlens_qo_gm is not None):
            self._prepare_sequence_indices(
                indices_in_kvcache_gm, extra_indices_in_kvcache_gm, topk_length_gm, extra_topk_length_gm,
                block_table_gm, extra_block_table_gm, cu_seqlens_qo_gm, seqused_q_gm, cache_seqlens_gm,
                extra_cache_seqlens_gm,
                window_cache_slots_gm, w["seq_win_idx"], w["seq_cmp_idx"], w["seq_slot"], k_cache_gm.shape[0],
                extra_k_cache_gm.shape[0], query_metadata_gm)
            indices_in_kvcache_gm, extra_indices_in_kvcache_gm = w["seq_win_idx"], w["seq_cmp_idx"]
            window_cache_slots_gm = w["seq_slot"]
        qr_gm, kv_gm, qfull_gm = w["qr"], w["kv"], w["qfull"]
        x8_gm, sx_gm, qn8_gm, sqn_gm = w["x8"], w["sx"], w["qn8"], w["sqn"]
        kvn_gm, zero_gm = w["kvn"], w["zero"]
        qb_gm, kg_gm, s_gm, p_gm = w["qb"], w["kg"], w["s"], w["p"]
        v_gm = w["cmp_dec"]
        ps = self.attn.page_size
        if cbd.const_expr(k_cache_gm.stride[0] == ps * 544):
            win_flat = k_cache_gm.view(k_cache_gm.shape[0], ps * 544)
        else:
            # Only merge page-local contiguous axes; a packed reshape would
            # discard the caller's page pitch on the supported DSL package.
            win_flat = k_cache_gm.flatten(1, 3)
        wkc_gm = win_flat.view(cbd.dtypes.int8)
        if cbd.const_expr(win_flat.stride[0] % 8 == 0):
            wvc_gm = win_flat.view(cbd.dtypes.uint64)
            wsc_gm = win_flat.view(cbd.dtypes.uint32)
        else:
            wvc_gm, wsc_gm = wkc_gm, wkc_gm
        if cbd.const_expr(extra_k_cache_gm.stride[0] == self.compressed_page_size * 320):
            ckc_gm = extra_k_cache_gm.view(extra_k_cache_gm.shape[0], self.compressed_page_size, 320)
        else:
            ckc_gm = extra_k_cache_gm.flatten(1, 2)
        block, nblk = cbd.get_block_idx(), cbd.get_block_num()
        # One shared flag triple, reused by every barrier (manual id reuse).
        # This kernel owns one reusable global-barrier triple. Cross-core
        # attention channels are created only after the phase drain/rewind.
        fid = (0, 1, 2)
        self._run_projection_stages(qr_gm, kv_gm, qfull_gm, hidden_states_gm, query_norm_weight_gm, kv_norm_weight_gm,
                                    query_down_proj_weight_gm, kv_proj_weight_gm, query_up_proj_weight_gm, x8_gm, sx_gm,
                                    qn8_gm, sqn_gm, query_down_proj_scale_gm, kv_proj_scale_gm, query_up_proj_scale_gm,
                                    kvn_gm, ckc_gm, v_gm, extra_indices_in_kvcache_gm, extra_topk_length_gm, zero_gm,
                                    kg_gm, extra_block_table_gm, rope_cos_gm, rope_sin_gm, window_cache_slots_gm,
                                    wkc_gm, wvc_gm, wsc_gm, block, nblk, fid)
        if self.mode != "proj":
            # QK consumers see completed WqB and quantized window scatter.
            cbd.global_sync_all(flag_ids=fid)
            # (6)+(9/12) Q RoPE + single K/V gather for all tokens
            self._prepare_query_and_gather_kv(qfull_gm, rope_cos_gm, rope_sin_gm, wkc_gm, wvc_gm, block_table_gm,
                                              ckc_gm, wsc_gm, extra_block_table_gm, v_gm, indices_in_kvcache_gm,
                                              extra_indices_in_kvcache_gm, topk_length_gm, extra_topk_length_gm,
                                              zero_gm, qb_gm, kg_gm, block, nblk)
            if cbd.const_expr(self.cmp_decode_indexed and self.cmp_p3_items < self.tokens * (self.k - self.win_len)):
                self.compressed_cache_gather.run(ckc_gm, extra_indices_in_kvcache_gm, extra_topk_length_gm, zero_gm,
                                                 kg_gm, block * 2 + cbd.get_subblock_id(), nblk * 2,
                                                 extra_block_table_gm)
            cbd.global_sync_all(flag_ids=fid)
            if self.mode != "cache":
                # CV split-M is valid only for H64. H8/H16 keep logical M
                # and the existing GM bridge, with no padded head computation.
                if self.cv_tile_m:
                    cbd.vec_sync_all()
                    cbd.onchip_rewind(reset_sync_id=True)
                    self._run_small_k_attention_pipeline(qb_gm, kg_gm, indices_in_kvcache_gm,
                        extra_indices_in_kvcache_gm, attn_sink_gm, out_gm, topk_length_gm, extra_topk_length_gm, block,
                        nblk)
                else:
                    # QK Cube, then mask/sink softmax AIV, then PV Cube.
                    cbd.vec_sync_all()
                    cbd.onchip_rewind(reset_sync_id=True)
                    n_tiles_qk = self.qk.n // self.qk.base_n
                    if self.tokens <= self.grid and not self.flat_attention_tiles:
                        bpt_qk = max(1, self.grid // self.tokens)
                        nt_per_qk = (n_tiles_qk + bpt_qk - 1) // bpt_qk
                        self.qk.compute_owned_tiles(s_gm, qb_gm, kg_gm, block, self.tokens, bpt_qk, nt_per_qk)
                    else:
                        self.qk.compute_flat_tiles(s_gm, qb_gm, kg_gm, block, nblk, self.tokens)
                    if self.grid < self.tokens <= 2 * self.grid:
                        _publish_qk_to_paired_aivs(fid)
                    else:
                        cbd.global_sync_all(flag_ids=fid)
                    self._run_attention_softmax(s_gm, indices_in_kvcache_gm, extra_indices_in_kvcache_gm, attn_sink_gm,
                                                p_gm, topk_length_gm, extra_topk_length_gm, block, nblk)
                    cbd.global_sync_all(flag_ids=fid)
                    self._run_probability_value_matmul(out_gm, p_gm, kg_gm, block, nblk)

    @cbd.kernel
    def mega_mla(self, hidden_states_gm: cbd.Tensor, query_norm_weight_gm: cbd.Tensor, kv_norm_weight_gm: cbd.Tensor,
                 query_down_proj_weight_gm: cbd.Tensor, kv_proj_weight_gm: cbd.Tensor,
                 query_up_proj_weight_gm: cbd.Tensor, query_down_proj_scale_gm: cbd.Tensor,
                 kv_proj_scale_gm: cbd.Tensor, query_up_proj_scale_gm: cbd.Tensor, k_cache_gm: cbd.Tensor,
                 extra_k_cache_gm: cbd.Tensor, indices_in_kvcache_gm: cbd.Tensor,
                 extra_indices_in_kvcache_gm: cbd.Tensor, attn_sink_gm: cbd.Tensor, rope_cos_gm: cbd.Tensor,
                 rope_sin_gm: cbd.Tensor, window_cache_slots_gm: cbd.Tensor, block_table_gm: cbd.Tensor,
                 extra_block_table_gm: cbd.Tensor, topk_length_gm: cbd.Tensor, extra_topk_length_gm: cbd.Tensor,
                 out_gm: cbd.Tensor, workspace_gm: cbd.Tensor, workspace_bf16_gm: cbd.Tensor,
                 workspace_fp8_gm: cbd.Tensor, workspace_e8m0_gm: cbd.Tensor, workspace_int32_gm: cbd.Tensor):
        """Use caller indices and physical write slots directly."""
        self._mega_mla_body(hidden_states_gm, query_norm_weight_gm, kv_norm_weight_gm, query_down_proj_weight_gm,
                            kv_proj_weight_gm, query_up_proj_weight_gm, query_down_proj_scale_gm, kv_proj_scale_gm,
                            query_up_proj_scale_gm, k_cache_gm, extra_k_cache_gm, indices_in_kvcache_gm,
                            extra_indices_in_kvcache_gm, attn_sink_gm, rope_cos_gm, rope_sin_gm, window_cache_slots_gm,
                            block_table_gm, extra_block_table_gm, topk_length_gm, extra_topk_length_gm, out_gm,
                            workspace_gm, workspace_bf16_gm, workspace_fp8_gm, workspace_e8m0_gm, workspace_int32_gm)

    @cbd.kernel
    def mega_mla_with_seqlens(self, hidden_states_gm: cbd.Tensor, query_norm_weight_gm: cbd.Tensor,
                              kv_norm_weight_gm: cbd.Tensor, query_down_proj_weight_gm: cbd.Tensor,
                              kv_proj_weight_gm: cbd.Tensor, query_up_proj_weight_gm: cbd.Tensor,
                              query_down_proj_scale_gm: cbd.Tensor, kv_proj_scale_gm: cbd.Tensor,
                              query_up_proj_scale_gm: cbd.Tensor, k_cache_gm: cbd.Tensor, extra_k_cache_gm: cbd.Tensor,
                              indices_in_kvcache_gm: cbd.Tensor, extra_indices_in_kvcache_gm: cbd.Tensor,
                              attn_sink_gm: cbd.Tensor, rope_cos_gm: cbd.Tensor, rope_sin_gm: cbd.Tensor,
                              window_cache_slots_gm: cbd.Tensor, block_table_gm: cbd.Tensor,
                              extra_block_table_gm: cbd.Tensor, topk_length_gm: cbd.Tensor,
                              extra_topk_length_gm: cbd.Tensor, out_gm: cbd.Tensor, workspace_gm: cbd.Tensor,
                              workspace_bf16_gm: cbd.Tensor, workspace_fp8_gm: cbd.Tensor,
                              workspace_e8m0_gm: cbd.Tensor, workspace_int32_gm: cbd.Tensor,
                              cu_seqlens_qo_gm: cbd.Tensor, seqused_q_gm: cbd.Tensor, cache_seqlens_gm: cbd.Tensor,
                              extra_cache_seqlens_gm: cbd.Tensor):
        """Route indices and cache writes by the per-request Query and KV lengths."""
        self._mega_mla_body(hidden_states_gm, query_norm_weight_gm, kv_norm_weight_gm, query_down_proj_weight_gm,
                            kv_proj_weight_gm, query_up_proj_weight_gm, query_down_proj_scale_gm, kv_proj_scale_gm,
                            query_up_proj_scale_gm, k_cache_gm, extra_k_cache_gm, indices_in_kvcache_gm,
                            extra_indices_in_kvcache_gm, attn_sink_gm, rope_cos_gm, rope_sin_gm, window_cache_slots_gm,
                            block_table_gm, extra_block_table_gm, topk_length_gm, extra_topk_length_gm, out_gm,
                            workspace_gm, workspace_bf16_gm, workspace_fp8_gm, workspace_e8m0_gm, workspace_int32_gm,
                            cu_seqlens_qo_gm, seqused_q_gm, cache_seqlens_gm, extra_cache_seqlens_gm)

    @cbd.kernel
    def mega_mla_with_metadata(self, hidden_states_gm: cbd.Tensor, query_norm_weight_gm: cbd.Tensor,
                               kv_norm_weight_gm: cbd.Tensor, query_down_proj_weight_gm: cbd.Tensor,
                               kv_proj_weight_gm: cbd.Tensor, query_up_proj_weight_gm: cbd.Tensor,
                               query_down_proj_scale_gm: cbd.Tensor, kv_proj_scale_gm: cbd.Tensor,
                               query_up_proj_scale_gm: cbd.Tensor, k_cache_gm: cbd.Tensor, extra_k_cache_gm: cbd.Tensor,
                               indices_in_kvcache_gm: cbd.Tensor, extra_indices_in_kvcache_gm: cbd.Tensor,
                               attn_sink_gm: cbd.Tensor, rope_cos_gm: cbd.Tensor, rope_sin_gm: cbd.Tensor,
                               window_cache_slots_gm: cbd.Tensor, block_table_gm: cbd.Tensor,
                               extra_block_table_gm: cbd.Tensor, topk_length_gm: cbd.Tensor,
                               extra_topk_length_gm: cbd.Tensor, out_gm: cbd.Tensor, workspace_gm: cbd.Tensor,
                               workspace_bf16_gm: cbd.Tensor, workspace_fp8_gm: cbd.Tensor,
                               workspace_e8m0_gm: cbd.Tensor, workspace_int32_gm: cbd.Tensor,
                               cu_seqlens_qo_gm: cbd.Tensor, seqused_q_gm: cbd.Tensor, cache_seqlens_gm: cbd.Tensor,
                               extra_cache_seqlens_gm: cbd.Tensor, query_metadata_gm: cbd.Tensor):
        """Route per-layer indices while exporting or reusing the per-token Query metadata."""
        self._mega_mla_body(hidden_states_gm, query_norm_weight_gm, kv_norm_weight_gm, query_down_proj_weight_gm,
                            kv_proj_weight_gm, query_up_proj_weight_gm, query_down_proj_scale_gm, kv_proj_scale_gm,
                            query_up_proj_scale_gm, k_cache_gm, extra_k_cache_gm, indices_in_kvcache_gm,
                            extra_indices_in_kvcache_gm, attn_sink_gm, rope_cos_gm, rope_sin_gm, window_cache_slots_gm,
                            block_table_gm, extra_block_table_gm, topk_length_gm, extra_topk_length_gm, out_gm,
                            workspace_gm, workspace_bf16_gm, workspace_fp8_gm, workspace_e8m0_gm, workspace_int32_gm,
                            cu_seqlens_qo_gm, seqused_q_gm, cache_seqlens_gm, extra_cache_seqlens_gm,
                            query_metadata_gm)


class MegaMlaLaunch:
    """Bind the grid and a fresh kernel receiver to one compiled launch."""

    def __init__(self, kernel, grid):
        self.kernel = kernel
        self.grid = grid

    @cbd.host
    def _launch_mega_mla(self, hidden_states, query_norm_weight, kv_norm_weight, query_down_proj_weight, kv_proj_weight,
                         query_up_proj_weight, query_down_proj_scale, kv_proj_scale, query_up_proj_scale, k_cache,
                         extra_k_cache, indices_in_kvcache, extra_indices_in_kvcache, attn_sink, rope_cos, rope_sin,
                         window_cache_slots, block_table, extra_block_table, topk_length, extra_topk_length, out,
                         workspace, workspace_bf16, workspace_fp8, workspace_e8m0, workspace_int32):
        self.kernel.mega_mla[self.grid](hidden_states, query_norm_weight, kv_norm_weight, query_down_proj_weight,
                             kv_proj_weight, query_up_proj_weight, query_down_proj_scale, kv_proj_scale,
                             query_up_proj_scale, k_cache, extra_k_cache, indices_in_kvcache, extra_indices_in_kvcache,
                             attn_sink, rope_cos, rope_sin, window_cache_slots, block_table, extra_block_table,
                             topk_length, extra_topk_length, out, workspace, workspace_bf16, workspace_fp8,
                             workspace_e8m0, workspace_int32)

    @cbd.host
    def _launch_mega_mla_with_seqlens(self, hidden_states, query_norm_weight, kv_norm_weight, query_down_proj_weight,
                                      kv_proj_weight, query_up_proj_weight, query_down_proj_scale, kv_proj_scale,
                                      query_up_proj_scale, k_cache, extra_k_cache, indices_in_kvcache,
                                      extra_indices_in_kvcache, attn_sink, rope_cos, rope_sin, window_cache_slots,
                                      block_table, extra_block_table, topk_length, extra_topk_length, out, workspace,
                                      workspace_bf16, workspace_fp8, workspace_e8m0, workspace_int32, cu_seqlens_qo,
                                      seqused_q, cache_seqlens, extra_cache_seqlens):
        self.kernel.mega_mla_with_seqlens[self.grid](hidden_states, query_norm_weight, kv_norm_weight,
                                          query_down_proj_weight, kv_proj_weight, query_up_proj_weight,
                                          query_down_proj_scale, kv_proj_scale, query_up_proj_scale, k_cache,
                                          extra_k_cache, indices_in_kvcache, extra_indices_in_kvcache, attn_sink,
                                          rope_cos, rope_sin, window_cache_slots, block_table, extra_block_table,
                                          topk_length, extra_topk_length, out, workspace, workspace_bf16, workspace_fp8,
                                          workspace_e8m0, workspace_int32, cu_seqlens_qo, seqused_q, cache_seqlens,
                                          extra_cache_seqlens)

    @cbd.host
    def _launch_mega_mla_with_metadata(self, hidden_states, query_norm_weight, kv_norm_weight, query_down_proj_weight,
                                       kv_proj_weight, query_up_proj_weight, query_down_proj_scale, kv_proj_scale,
                                       query_up_proj_scale, k_cache, extra_k_cache, indices_in_kvcache,
                                       extra_indices_in_kvcache, attn_sink, rope_cos, rope_sin, window_cache_slots,
                                       block_table, extra_block_table, topk_length, extra_topk_length, out, workspace,
                                       workspace_bf16, workspace_fp8, workspace_e8m0, workspace_int32, cu_seqlens_qo,
                                       seqused_q, cache_seqlens, extra_cache_seqlens, query_metadata):
        self.kernel.mega_mla_with_metadata[self.grid](hidden_states, query_norm_weight, kv_norm_weight,
                                           query_down_proj_weight, kv_proj_weight, query_up_proj_weight,
                                           query_down_proj_scale, kv_proj_scale, query_up_proj_scale, k_cache,
                                           extra_k_cache, indices_in_kvcache, extra_indices_in_kvcache, attn_sink,
                                           rope_cos, rope_sin, window_cache_slots, block_table, extra_block_table,
                                           topk_length, extra_topk_length, out, workspace, workspace_bf16,
                                           workspace_fp8, workspace_e8m0, workspace_int32, cu_seqlens_qo, seqused_q,
                                           cache_seqlens, extra_cache_seqlens, query_metadata)
