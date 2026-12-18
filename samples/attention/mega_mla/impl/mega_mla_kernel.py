# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# fmt: off


"""Projection, cache publication and shared online-attention scheduling.

P0 quantizes X and initializes atomic outputs. P1 distributes Q/KV projection
work while AIVs resolve indices or predecode the compressed cache. P2 performs
RMSNorm and updates window records; P3 expands Q. Attention streams native KV
through shared L1 slots and publishes only bounded online state and partial O.
"""

from __future__ import annotations
from dataclasses import replace
from cannbotdsl import from_tensor
from cannbotdsl import (
    is_aic,
    make_layout,
    MemLoc,
    RegLayout,
    Tensor,
    dtypes,
    global_sync_all,
    tile_slice as tile_view,
    vec_sync_all,
    cube_sync_all,
    get_mem_size,
)
from cannbotdsl.ops.sync import (
    onchip_rewind,
    PIPE,
    cube_sync_block_wait,
    vec_sync_block_arrive,
    vec_sync_block_wait,
)
from cannbotdsl.buffer import Buffer
from cannbotdsl.ring_buffer import RingBuffer
from cannbotdsl.lang import const_expr, range_constexpr
from cannbotdsl.lang.jit import jit
from cannbotdsl.lang.kernel import kernel
from cannbotdsl.lang.vf import vf
from cannbotdsl.ops import reg as rr
from cannbotdsl.ops.arch import get_block_idx, get_block_num, get_subblock_id
from cannbotdsl.ops.matmul import matmul
from cannbotdsl.ops.cube import set_mmad_direction
from cannbotdsl.ops.memcpy import copy_options, mem_copy

if __package__:
    from .attention_workspace import AttentionWorkspaceLayout
    from .cache_decode import Fp4CacheDecoder
    from .rotary_position_embedding import CompactRotaryEmbeddingKernel, rotate_pair
    from .mx_quantization import store_bf16_rn
    from .attention_geometry import (
        HEAD_DIM,
        use_native_attention,
        select_resident_projection,
        select_split_kv_parts,
        validate_attention_geometry,
        validate_query_heads,
    )
    from .mxfp8_matmul import _as_zn_view, L2_CACHE_DISABLE
    from .paged_cache import PhysicalIndexNormalizer
    from .qkv_projection import (
        BN1,
        BN2,
        BK1,
        BK2,
        HID,
        KVD,
        KL1_1,
        KL1_2,
        QLORA,
        SKL1_2,
        QkvProjectionKernel,
        _bind_projection_pipeline,
        _create_projection_pipeline,
    )
    from .sparse_mla_attention import SparseMlaAttention, CacheByteOffsetPlan
    from .attention_pipeline import (
        _SplitKvAttention,
        _SplitKvAttentionMerge,
    )
else:
    from attention_workspace import AttentionWorkspaceLayout
    from cache_decode import Fp4CacheDecoder
    from rotary_position_embedding import CompactRotaryEmbeddingKernel, rotate_pair
    from mx_quantization import store_bf16_rn
    from attention_geometry import (
        HEAD_DIM,
        use_native_attention,
        select_resident_projection,
        select_split_kv_parts,
        validate_attention_geometry,
        validate_query_heads,
    )
    from mxfp8_matmul import _as_zn_view, L2_CACHE_DISABLE
    from paged_cache import PhysicalIndexNormalizer
    from qkv_projection import (
        BN1,
        BN2,
        BK1,
        BK2,
        HID,
        KVD,
        KL1_1,
        KL1_2,
        QLORA,
        SKL1_2,
        QkvProjectionKernel,
        _bind_projection_pipeline,
        _create_projection_pipeline,
    )
    from sparse_mla_attention import SparseMlaAttention, CacheByteOffsetPlan
    from attention_pipeline import (
        _SplitKvAttention,
        _SplitKvAttentionMerge,
    )


D = HEAD_DIM
VECTOR_CHUNK_ELEMENTS = 64
COMPRESSED_DECODE_UNROLL = 1
COMPRESSED_DECODE_DEPTH = 2


# Disjoint from B0/B1/B2's reserved FFTS IDs 0,1,2. Both drain before B1.
_P0_CLEAR_ALL_VEC_FLAG = 3
_P0_CLEAR_READY_FLAG = 4


class MegaMlaKernel:
    def __init__(
        self,
        k_attn: int,
        page_size: int,
        win_len: int,
        bn: int = 64,
        mode: str = "attn",
        rope_dim: int = 64,
        tokens: int = 1,
        gather_batch: int = 16,
        grid: int = 32,
        win_length_stride: int = 0,
        cmp_length_stride: int = 0,
        heads: int = 16,
        cmp_decode_strategy: str = "predecode",
        cache_batch_stride: int = 0,
        workspace_layout=None,
        compressed_page_size=None,
        mla_batch_consistency=False,
        dynamic_shapes=False,
    ):
        validate_attention_geometry(
            k=k_attn, page_size=page_size, win_len=win_len, grid=grid, tokens=tokens
        )
        self.heads = validate_query_heads(heads)
        self.mla_batch_consistency = bool(mla_batch_consistency)
        self.dynamic_shapes = dynamic_shapes
        self.sequence_in_p0 = tokens < 16 and mode == "attn"
        self.tokens = tokens
        self.grid = grid
        self.win_len = win_len
        self.page_size = page_size
        self.win_length_stride = win_length_stride
        self.cmp_length_stride = cmp_length_stride
        self.cache_batch_stride = cache_batch_stride
        self.workspace_layout = workspace_layout
        self.compressed_page_size = (
            page_size if compressed_page_size is None else compressed_page_size
        )
        if cmp_decode_strategy not in ("predecode", "indexed"):
            raise ValueError("kernel cmp_decode_strategy must be predecode or indexed")
        self.cmp_decode_indexed = cmp_decode_strategy == "indexed"
        self._initialize_query_projection(mode, rope_dim)
        self.split_kv_parts = select_split_kv_parts(
            self.heads,
            tokens,
            grid,
            k_attn,
            win_len=win_len,
            indexed=self.cmp_decode_indexed,
        )
        self.native_attention = (
            use_native_attention(
                self.heads,
                win_len,
                self.cmp_decode_indexed,
                tokens=tokens,
                grid=grid,
                k=k_attn,
            )
            and self.split_kv_parts == 1
        )
        if dynamic_shapes:
            self.native_attention = False
            self.split_kv_parts = 1
            self.sequence_in_p0 = False
        self.cmp_decoder = Fp4CacheDecoder(
            COMPRESSED_DECODE_UNROLL, native_bf16_scales=True
        )
        self.cmp_decode_depth = COMPRESSED_DECODE_DEPTH
        self.k = k_attn
        self.mode = mode

    def _initialize_query_projection(self, mode="attn", rope_dim=64):
        """Set up shared Query resources independently of either KV input ABI."""
        self.dynamic_tokens = False
        resident_m = select_resident_projection(
            self.heads,
            self.tokens,
            self.grid,
            mode=mode,
            rope_dim=rope_dim,
            ub_bytes=get_mem_size("ub"),
            l1_bytes=get_mem_size("l1"),
        )
        self.resident_projection = bool(resident_m)
        self.query_workers = 2 * self.grid
        self.qkv_qpipe = rope_dim == 64
        self.proj = QkvProjectionKernel(self.tokens, self.heads, resident_m=resident_m)
        # With one M tile, each projection-weight element is read once.
        # SIMD copy controls use 4 for DISABLE (0 is NORMAL on dav-3510).
        # Large-M C2V/RoPE fusion shares the four-slot streamed A/B pipeline.
        self.proj.k2.full_load = False
        if self.tokens <= self.proj.k2.base_m:
            self.proj.k2.l2_cache_ctl_b = L2_CACHE_DISABLE
            self.proj.k2.l2_cache_ctl_scale_b = L2_CACHE_DISABLE
        self.rope = CompactRotaryEmbeddingKernel(1, D, rope_dim, forward=True)
        self.rope_chunk = CompactRotaryEmbeddingKernel(
            1, rope_dim, rope_dim, forward=True
        )

    @jit
    def _clear_projection_buffers(self, qr_gm, kv_gm, zero_gm, block, nblk):
        """Share immutable zeros and one drain across independent P0 outputs."""
        z = Buffer(MemLoc.UB, dtypes.float32, make_layout((1, 128)))
        with vf(mode="simd"):
            mask = rr.full_mask()
            zero = rr.vdups(0.0, dtypes.float32, mask=mask)
            rr.vstore(z, 0, zero, mask)
            rr.vstore(z, 64, zero, mask)
            rr.vmem_bar("vst_vld")
        for it in range(block, self.proj.m * (QLORA // 128), nblk):
            mem_copy(
                tile_view(qr_gm, (1, 128), (it // (QLORA // 128), it % (QLORA // 128))),
                z,
            )
        for it in range(block, self.proj.m * (KVD // 128), nblk):
            mem_copy(
                tile_view(kv_gm, (1, 128), (it // (KVD // 128), it % (KVD // 128))), z
            )
        # The BF16 invalid record has the same 1024 bytes as this FP32 view.
        # The zero buffer is immutable until every MTE3 consumer has finished.
        for it in range(block, (D // 2) // 128, nblk):
            mem_copy(tile_view(zero_gm.view(dtypes.float32), (1, 128), (0, it)), z)
        vec_sync_all()

    @jit
    def _clear_projection_rows(self, qr_gm, kv_gm, zero_gm, worker, workers):
        """Clear disjoint full rows and publish the zero record with one drain."""
        z = Buffer(MemLoc.UB, dtypes.float32, make_layout((1, QLORA)))
        with vf(mode="simd"):
            mask = rr.full_mask()
            value = rr.vdups(0.0, dtypes.float32, mask=mask)
            for off in range(0, QLORA, 64):
                rr.vstore(z, off, value, mask)
            rr.vmem_bar("vst_vld")
        for row in range(worker, self.proj.m, workers):
            mem_copy(tile_view(qr_gm, (1, QLORA), (row, 0)), z)
            mem_copy(
                tile_view(kv_gm, (1, KVD), (row, 0)), tile_view(z, (1, KVD), (0, 0))
            )
        if worker == 0:
            mem_copy(
                zero_gm.view(dtypes.float32).view(1, D // 2),
                tile_view(z, (1, D // 2), (0, 0)),
            )
        vec_sync_all()

    @jit
    def _compute_split_k_projection_tile(
        self,
        k,
        out_gm,
        a_gm,
        b_gm,
        sa_gm,
        sb_gm,
        mi,
        ni,
        split,
        wait_for_clear=False,
        task=0,
    ):
        """Two owners accumulate separate K2560 halves into one FP32 tile."""
        set_mmad_direction("n")
        pm = self.proj.p1_m
        valid_m = pm
        if const_expr(self.dynamic_tokens):
            valid_m = min(pm, self.tokens - mi * pm)
        weight_cache_ctl = L2_CACHE_DISABLE if self.proj.p1_m_tiles == 1 else 1
        if const_expr(self.dynamic_tokens):
            weight_cache_ctl = dtypes.int32(weight_cache_ctl)
        mem_copy(
            _as_zn_view(k.l1_scale_a.next_write())[:valid_m, : HID // 64],
            (tile_view(sa_gm, (pm, 40, 2), (mi, split, 0))).flatten(-2, -1),
            options=copy_options(l2_cache_ctl=1),
        )
        mem_copy(
            k.l1_scale_b.next_write(),
            (tile_view(sb_gm, (BN1, 40, 2), (ni, split, 0)))
            .flatten(-2, -1)
            .permute((1, 0)),
            options=copy_options(l2_cache_ctl=weight_cache_ctl),
        )
        scale_a_slot = _as_zn_view(k.l1_scale_a.next_read())
        scale_b_slot = k.l1_scale_b.next_read()
        l0c_slot = k.l0c.next_write()
        for ki in range_constexpr(5):
            gki = split * 5 + ki
            mem_copy(
                k.l1_a.next_write()[:valid_m, :KL1_1],
                tile_view(a_gm, (pm, KL1_1), (mi, gki)),
                options=copy_options(l2_cache_ctl=1),
            )
            mem_copy(
                k.l1_b.next_write(),
                tile_view(b_gm, (BN1, KL1_1), (ni, gki)),
                options=copy_options(l2_cache_ctl=weight_cache_ctl),
            )
            a_slot = k.l1_a.next_read()
            b_slot = k.l1_b.next_read()
            for kk in range_constexpr(KL1_1 // BK1):
                si = ki * (KL1_1 // BK1) + kk
                mem_copy(
                    k.l0a.next_write(),
                    tile_view(
                        a_slot,
                        (pm, BK1),
                        (0, kk),
                    ),
                    options=copy_options(
                        mx_scale=tile_view(scale_a_slot, (pm, BK1 // 32), (0, si))
                    ),
                )
                mem_copy(
                    k.l0b.next_write(),
                    tile_view(b_slot, (BN1, BK1), (0, kk)),
                    options=copy_options(
                        mx_scale=tile_view(scale_b_slot, (BK1 // 32, BN1), (si, 0))
                    ),
                )
                matmul(
                    l0c_slot,
                    k.l0a.next_read(),
                    k.l0b.next_read(),
                    init=(si == 0),
                    unit_flag=3 if si == 9 else 2,
                    mx_mode=True,
                )
        if const_expr(wait_for_clear):
            if mi == 0 and task < self.grid:
                # First atomic write only. All input/weight loads and MMADs
                # above may progress while Vector clears the GM destinations.
                cube_sync_block_wait(PIPE.S, _P0_CLEAR_READY_FLAG, mode=2)
        mem_copy(
            tile_view(out_gm, (pm, BN1), (mi, ni)),
            k.l0c.next_read()[:valid_m, :BN1],
            options=copy_options(l2_cache_ctl=1, atomic_add=True, unit_flag=3),
        )

    @jit
    def _run_qa_kv_projection(
        self,
        qr,
        kv,
        x8,
        query_down_proj_weight,
        kv_proj_weight,
        sx,
        query_down_proj_scale,
        kv_proj_scale,
        block,
        wait_for_clear=False,
    ):
        proj = self.proj
        # P1 FP8 L0B：2 × N128 × K256 × 1 B = 64 KiB，WqA/WKV 共用。
        # L1 A/B each use four slots; L0A/B retain double buffering.
        c1 = _create_projection_pipeline(
            proj.p1_m, BN1, BK1, KL1_1, HID // 2, l0b_depth=2
        )
        _bind_projection_pipeline(proj.k1, c1)
        _bind_projection_pipeline(proj.k3, c1)
        # Keep full-grid ownership unchanged. Smaller grids cycle over all
        # 28 logical split-K tasks before joining the common phase barrier.
        for mi in range(proj.p1_m_tiles):
            if const_expr(
                not self.dynamic_tokens
                and self.grid >= 2 * (proj.n1_blocks + proj.n3_blocks)
            ):
                self._compute_qa_kv_projection_task(
                    qr,
                    kv,
                    x8,
                    query_down_proj_weight,
                    kv_proj_weight,
                    sx,
                    query_down_proj_scale,
                    kv_proj_scale,
                    mi,
                    block,
                    wait_for_clear,
                )
            else:
                for task in range(
                    block, 2 * (proj.n1_blocks + proj.n3_blocks), self.grid
                ):
                    self._compute_qa_kv_projection_task(
                        qr,
                        kv,
                        x8,
                        query_down_proj_weight,
                        kv_proj_weight,
                        sx,
                        query_down_proj_scale,
                        kv_proj_scale,
                        mi,
                        task,
                        wait_for_clear,
                    )
        if const_expr(wait_for_clear):
            if block >= 2 * (proj.n1_blocks + proj.n3_blocks):
                # Idle AICs consume their pair's signal too, once per launch.
                cube_sync_block_wait(PIPE.S, _P0_CLEAR_READY_FLAG, mode=2)

    @jit
    def _compute_qa_kv_projection_task(
        self,
        qr,
        kv,
        x8,
        query_down_proj_weight,
        kv_proj_weight,
        sx,
        query_down_proj_scale,
        kv_proj_scale,
        mi,
        task,
        wait_for_clear=False,
    ):
        """Map one of the 20 QA / 8 KV split-K tasks to its output tile."""
        proj = self.proj
        if task < 2 * proj.n1_blocks:
            self._compute_split_k_projection_tile(
                proj.k1,
                qr,
                x8,
                query_down_proj_weight,
                sx,
                query_down_proj_scale,
                mi,
                task // 2,
                task % 2,
                wait_for_clear,
                task,
            )
        elif task < 2 * (proj.n1_blocks + proj.n3_blocks):
            p = task - 2 * proj.n1_blocks
            self._compute_split_k_projection_tile(
                proj.k3,
                kv,
                x8,
                kv_proj_weight,
                sx,
                kv_proj_scale,
                mi,
                p // 2,
                p % 2,
                wait_for_clear,
                task,
            )

    @jit
    def _run_projection_stages(
        self,
        qr_gm,
        kv_gm,
        qfull_gm,
        hidden_states_gm,
        query_norm_weight_gm,
        kv_norm_weight_gm,
        query_down_proj_weight_gm,
        kv_proj_weight_gm,
        query_up_proj_weight_gm,
        x8_gm,
        sx_gm,
        qn8_gm,
        sqn_gm,
        query_down_proj_scale_gm,
        kv_proj_scale_gm,
        query_up_proj_scale_gm,
        kvn_gm,
        ckc_gm,
        cmp_dec_gm,
        extra_indices_in_kvcache_gm,
        cmp_lengths_gm,
        zero_gm,
        extra_block_table_gm,
        rope_cos_gm,
        rope_sin_gm,
        window_cache_slots_gm,
        wkc_gm,
        block,
        nblk,
        fid,
        qb_gm,
        owner_win_idx=None,
        owner_win_table=None,
        owner_win_lengths=None,
        owner_cu_q=None,
        owner_used_q=None,
        owner_used_win=None,
        owner_used_cmp=None,
        owner_slots=None,
        owner_win_out=None,
        owner_cmp_out=None,
        owner_win_pages=0,
        prepared_offsets=None,
        prequantized_input=False,
    ):
        proj = self.proj
        # BF16 quantization owners process two rows; the other AIVs clear
        # projection rows. Prequantized inputs make every AIV a clear owner.
        if const_expr(prequantized_input):
            # No input copy or quantization: all AIVs can clear atomic targets.
            self._clear_projection_rows(
                qr_gm, kv_gm, zero_gm, block * 2 + get_subblock_id(), nblk * 2
            )
        elif const_expr(self.resident_projection):
            worker = block * 2 + get_subblock_id()
            quant_workers = min((proj.m + 1) // 2, 2 * self.grid - (proj.m + 15) // 16)
            if worker < quant_workers:
                proj._quantize_mxfp8_rows(
                    hidden_states_gm,
                    x8_gm,
                    sx_gm,
                    worker,
                    quant_workers,
                    proj.m,
                    HID,
                )
            else:
                self._clear_projection_rows(
                    qr_gm,
                    kv_gm,
                    zero_gm,
                    worker - quant_workers,
                    nblk * 2 - quant_workers,
                )
        else:
            # P0 task split: AIV0 quantizes x; AIV1 clears atomic destinations.
            # These buffers are independent; the common B0 barrier publishes both.
            if get_subblock_id() == 0:
                proj._quantize_mxfp8_rows(
                    hidden_states_gm, x8_gm, sx_gm, block, nblk, proj.m, HID
                )
            else:
                self._clear_projection_buffers(qr_gm, kv_gm, zero_gm, block, nblk)
        if const_expr(owner_cu_q is not None and self.sequence_in_p0):
            if get_subblock_id() == 1:
                # Publish small-T metadata with P0 completion in either mode.
                self.sequence_filter.run_grouped(
                    owner_win_idx,
                    extra_indices_in_kvcache_gm,
                    owner_win_lengths,
                    cmp_lengths_gm,
                    owner_win_table,
                    extra_block_table_gm,
                    owner_cu_q,
                    owner_used_q,
                    owner_used_win,
                    owner_used_cmp,
                    owner_slots,
                    owner_win_out,
                    owner_cmp_out,
                    window_cache_slots_gm,
                    block,
                    self.grid,
                    owner_win_pages,
                    ckc_gm.shape[0],
                )
        if const_expr(prequantized_input):
            # All Vector writers first publish completion collectively. Each
            # pair then signals its AIC; AIC work can run before this signal.
            vec_sync_all()
            vec_sync_block_arrive(PIPE.MTE3, _P0_CLEAR_ALL_VEC_FLAG, mode=0)
            vec_sync_block_wait(PIPE.S, _P0_CLEAR_ALL_VEC_FLAG, mode=0)
            vec_sync_block_arrive(PIPE.MTE3, _P0_CLEAR_READY_FLAG, mode=2)
        else:
            # BF16 input still needs quantization published before AIC reads X.
            global_sync_all(flag_ids=fid)
        if const_expr(owner_cu_q is not None):
            # P0 completion drained scratch; preserve reusable barrier counters.
            onchip_rewind(reset_sync_id=False)
        self._run_qa_kv_projection(
            qr_gm,
            kv_gm,
            x8_gm,
            query_down_proj_weight_gm,
            kv_proj_weight_gm,
            sx_gm,
            query_down_proj_scale_gm,
            kv_proj_scale_gm,
            block,
            prequantized_input,
        )
        if self.mode != "proj":
            # All 2*nblk AIVs decode physical compressed rows while the
            # P1 AIC owners compute. This existing barrier also publishes
            # the decoded BF16 workspace before the later indexed gather.
            if const_expr(not self.cmp_decode_indexed):
                self._decode_full_compressed_cache(ckc_gm, cmp_dec_gm, block, nblk)
        if const_expr(owner_cu_q is not None and not self.sequence_in_p0):
            # P1 has no compressed predecode in the resident indexed template.
            # Its idle AIVs prepare logical-to-physical rows and safe write slots.
            self.sequence_filter.run_grouped(
                owner_win_idx,
                extra_indices_in_kvcache_gm,
                owner_win_lengths,
                cmp_lengths_gm,
                owner_win_table,
                extra_block_table_gm,
                owner_cu_q,
                owner_used_q,
                owner_used_win,
                owner_used_cmp,
                owner_slots,
                owner_win_out,
                owner_cmp_out,
                window_cache_slots_gm,
                block * 2 + get_subblock_id(),
                self.grid * 2,
                owner_win_pages,
                ckc_gm.shape[0],
            )
        if const_expr(
            owner_cu_q is None
            and (
                self.cache_batch_stride
                or self.win_length_stride
                or self.cmp_length_stride
            )
        ):
            normalizer = PhysicalIndexNormalizer()
            normalizer.run(
                owner_win_idx,
                owner_win_lengths,
                owner_win_table,
                owner_win_out,
                self.tokens,
                self.win_len,
                self.page_size,
                self.win_length_stride,
                self.cache_batch_stride,
                owner_win_pages,
                block * 2 + get_subblock_id(),
                nblk * 2,
            )
            normalizer.run(
                extra_indices_in_kvcache_gm,
                cmp_lengths_gm,
                extra_block_table_gm,
                owner_cmp_out,
                self.tokens,
                self.k - self.win_len,
                self.compressed_page_size,
                self.cmp_length_stride,
                self.cache_batch_stride,
                ckc_gm.shape[0],
                block * 2 + get_subblock_id(),
                nblk * 2,
            )
        # All P1 atomic FIXPIPE stores complete before any norm load.
        global_sync_all(flag_ids=fid)
        if const_expr(owner_cu_q is not None):
            # B1 publishes both P1 projections and metadata, then releases all
            # address scratch before the unchanged Q/KV normalization stage.
            onchip_rewind(reset_sync_id=False)
        # B2: each token's two AIV partners work independently after B1.
        # AIV0 prepares Q for WqB; AIV1 keeps KV norm/RoPE/quantization in UB
        # and writes the finished window record. B2 publishes both branches.
        if get_subblock_id() == 0:
            if const_expr(self.tokens >= 2 * self.grid):
                proj._rms_norm_quantize_query_rows2(
                    qr_gm,
                    query_norm_weight_gm,
                    qn8_gm,
                    sqn_gm,
                    block,
                    nblk,
                    proj.m,
                    QLORA,
                )
            else:
                proj._rms_norm_quantize_query(
                    qr_gm,
                    query_norm_weight_gm,
                    qn8_gm,
                    sqn_gm,
                    block,
                    nblk,
                    proj.m,
                    QLORA,
                )
        else:
            if const_expr(self.mode == "proj"):
                proj._rms_norm_key_value(
                    kv_gm, kv_norm_weight_gm, kvn_gm, block, nblk, proj.m, KVD
                )
            else:
                if const_expr(self.tokens >= 2 * self.grid):
                    self._rms_norm_rope_quantize_window_rows2(
                        kv_gm,
                        kv_norm_weight_gm,
                        rope_cos_gm,
                        rope_sin_gm,
                        window_cache_slots_gm,
                        wkc_gm,
                        block,
                        nblk,
                    )
                else:
                    self._rms_norm_rope_quantize_window_cache(
                        kv_gm,
                        kv_norm_weight_gm,
                        rope_cos_gm,
                        rope_sin_gm,
                        window_cache_slots_gm,
                        wkc_gm,
                        block,
                        nblk,
                    )
        vec_sync_all()
        global_sync_all(flag_ids=fid)
        onchip_rewind(reset_sync_id=True)
        if const_expr(prepared_offsets is not None):
            self.byte_offset_plan = CacheByteOffsetPlan()
            self.byte_offset_plan.prepare(
                owner_win_out,
                owner_cmp_out,
                prepared_offsets,
                self.tokens,
                self.grid,
            )
        c2 = _create_projection_pipeline(
            proj.k2.base_m, BN2, BK2, KL1_2, SKL1_2, l0b_depth=2
        )
        _bind_projection_pipeline(proj.k2, c2)
        if const_expr(self.resident_projection):
            self._run_query_projection_rope(
                qfull_gm,
                qn8_gm,
                query_up_proj_weight_gm,
                sqn_gm,
                query_up_proj_scale_gm,
                rope_cos_gm,
                rope_sin_gm,
                qb_gm,
                block,
                nblk,
                prepared_offsets,
            )
        else:
            for it in range(block, proj.m_tiles * proj.n2_blocks, nblk):
                proj.k2._compute_output_tile(
                    qfull_gm,
                    qn8_gm,
                    query_up_proj_weight_gm,
                    sqn_gm,
                    query_up_proj_scale_gm,
                    it // proj.n2_blocks,
                    it % proj.n2_blocks,
                    None,
                )

    @jit
    def _round_query_projection_tile(self, src, dst):
        """Retain the original FIXPIPE BF16-RN boundary before rotary math."""
        with vf(mode="simd"):
            full = rr.full_mask()
            for row in range(src.shape[0]):
                for chunk in range(4):
                    offset = row * BN2 + chunk * VECTOR_CHUNK_ELEMENTS
                    store_bf16_rn(dst, offset, rr.vload(src, offset), full)
            rr.vmem_bar("vst_vld")

    @jit
    def _scale_query_projection_tile(self, src, dst):
        with vf(mode="simd"):
            full = rr.full_mask()
            for row in range(src.shape[0]):
                for chunk in range(4):
                    offset = row * BN2 + chunk * VECTOR_CHUNK_ELEMENTS
                    value = rr.vcast(
                        rr.vload_unpack(
                            src, offset, unpack_mode=rr.UnpackMode.B16_TO_B32
                        ),
                        dtypes.float32,
                        mask=full,
                    )
                    value = rr.vcast(
                        rr.vmuls(value, 1.0 / (D**0.5), mask=full),
                        dtypes.bfloat16,
                        mask=full,
                        reg_layout=RegLayout.ZERO,
                    )
                    rr.vstore_pack(
                        dst, offset, value, full, pack_mode=rr.PackMode.B32_TO_B16
                    )
            rr.vmem_bar("vst_vld")

    @jit
    def _rope_scale_query_projection_tile(self, src, tail, cos, sin, rotary, dst):
        # Odd N256 tiles contain features256..511: scale192, rotate64.
        # The rotary and scaling roundings follow _apply_query_rope_scale_paired.
        with vf(mode="simd"):
            full = rr.full_mask()
            for row in range(src.shape[0]):
                for chunk in range(3):
                    offset = row * BN2 + chunk * VECTOR_CHUNK_ELEMENTS
                    value = rr.vcast(
                        rr.vload_unpack(
                            src, offset, unpack_mode=rr.UnpackMode.B16_TO_B32
                        ),
                        dtypes.float32,
                        mask=full,
                    )
                    value = rr.vcast(
                        rr.vmuls(value, 1.0 / (D**0.5), mask=full),
                        dtypes.bfloat16,
                        mask=full,
                        reg_layout=RegLayout.ZERO,
                    )
                    rr.vstore_pack(
                        dst, offset, value, full, pack_mode=rr.PackMode.B32_TO_B16
                    )
                value = rr.vcast(
                    rr.vload_unpack(
                        src, row * BN2 + 192, unpack_mode=rr.UnpackMode.B16_TO_B32
                    ),
                    dtypes.float32,
                    mask=full,
                )
                rr.vstore(tail, row * 64, value, full)
            rr.vmem_bar("vst_vld")
        with vf(mode="simd"):
            full = rr.full_mask()
            mask128 = rr.create_mask("vl128", elem_bits=16)
            one = rr.vdups(1, dtypes.uint32, mask=full)
            rnd = rr.vdups(0x7FFF, dtypes.uint32, mask=full)
            hi = rr.vdups(0xFFFF0000, dtypes.uint32, mask=full)

            def round_to_bf16_bits(value):
                bits = rr.vreinterpret(value, dtypes.uint32)
                rounded = rr.vadd(
                    rr.vadd(bits, rnd, mask=full),
                    rr.vbitwise_and(rr.vshr(bits, 16, mask=full), one, mask=full),
                    mask=full,
                )
                return rr.vbitwise_and(rounded, hi, mask=full)

            # One register holds the32 rotary pairs from each of two query rows.
            for pair in range(src.shape[0] // 2):
                even, odd = rr.vload_deinterleave(tail, pair * 128, width="b32")
                co, si = rr.vload(cos, pair * 64), rr.vload(sin, pair * 64)
                rotated_even, rotated_odd = rotate_pair(even, odd, co, si, full, True)
                scaled_even = rr.vmuls(
                    rr.vreinterpret(round_to_bf16_bits(rotated_even), dtypes.float32),
                    1.0 / (D**0.5),
                    mask=full,
                )
                scaled_odd = rr.vmuls(
                    rr.vreinterpret(round_to_bf16_bits(rotated_odd), dtypes.float32),
                    1.0 / (D**0.5),
                    mask=full,
                )
                packed = rr.vbitwise_or(
                    rr.vshr(round_to_bf16_bits(scaled_even), 16, mask=full),
                    round_to_bf16_bits(scaled_odd),
                    mask=full,
                )
                rr.vstore(
                    rotary,
                    pair * 128,
                    rr.vreinterpret_lanes(packed, dtypes.bfloat16),
                    mask128,
                )
            rr.vmem_bar("vst_vld")

        mem_copy(dst[0:src.shape[0], 192:BN2], rotary)

    @jit
    def _run_query_projection_rope(
        self,
        qfull_gm,
        qn8_gm,
        weight_gm,
        sqn_gm,
        scale_gm,
        cos_gm,
        sin_gm,
        qb_gm,
        block,
        nblk,
        prepared_offsets=None,
    ):
        rows = self.proj.k2.base_m // 2
        received = RingBuffer(
            MemLoc.UB, dtypes.float32, make_layout((rows, BN2)), depth=2
        )
        output = RingBuffer(
            MemLoc.UB, dtypes.bfloat16, make_layout((rows, BN2)), depth=2
        )
        rounded = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((rows, BN2)))
        tail = Buffer(MemLoc.UB, dtypes.float32, make_layout((rows, 64)))
        cos = Buffer(MemLoc.UB, dtypes.float32, make_layout((rows, 32)))
        sin = Buffer(MemLoc.UB, dtypes.float32, make_layout((rows, 32)))
        rotary = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((rows, 64)))
        for mi in range(self.proj.m_tiles):
            if is_aic():
                for column in range(block, self.proj.n2_blocks, nblk):
                    self.proj.k2._compute_output_tile(
                        qfull_gm,
                        qn8_gm,
                        weight_gm,
                        sqn_gm,
                        scale_gm,
                        mi,
                        column,
                        None,
                        received.next_write(),
                    )
            else:
                half = mi * 2 + get_subblock_id()
                mem_copy(cos, tile_view(cos_gm, (rows, 32), (half, 0)))
                mem_copy(sin, tile_view(sin_gm, (rows, 32), (half, 0)))
                for column in range(block, self.proj.n2_blocks, nblk):
                    self._round_query_projection_tile(received.next_read(), rounded)
                    target = output.next_write()
                    if column % 2 == 0:
                        self._scale_query_projection_tile(rounded, target)
                    else:
                        self._rope_scale_query_projection_tile(
                            rounded, tail, cos, sin, rotary, target
                        )
                    mem_copy(
                        tile_view(
                            qb_gm.view(self.tokens, self.heads * D),
                            (rows, BN2),
                            (half, column),
                        ),
                        output.next_read(),
                    )
                    if const_expr(prepared_offsets is not None):
                        count = (self.proj.n2_blocks + nblk - 1 - block) // nblk
                        self.byte_offset_plan.run_row(
                            mi * count + (column - block) // nblk
                        )
                vec_sync_all()

    @jit
    def _store_window_record(self, cache_gm, record_ub, slot):
        """Use the physical page pitch for either row-batched window writer."""
        page, offset = (
            dtypes.int64(slot // self.page_size),
            dtypes.int64(slot % self.page_size),
        )
        if const_expr(self.dynamic_tokens):
            if const_expr(len(cache_gm.shape) == 4):
                target = tile_view(cache_gm[page, None, 0, None], (1, 544), (offset, 0))
            else:
                target = tile_view(cache_gm[page, None, None], (1, 544), (offset, 0))
        else:
            target = tile_view(cache_gm, (1, 544), (page, offset))
        mem_copy(target, from_tensor(record_ub, cache_gm.dtype))

    @jit
    def _rms_norm_rope_quantize_window_cache(
        self,
        kv_gm,
        gamma_gm,
        rope_cos_gm,
        rope_sin_gm,
        window_cache_slots_gm,
        cache_gm,
        block,
        nblk,
    ):
        """AIV1 owns a token's KV norm -> RoPE -> 544-byte cache record in UB."""
        input_ub = Buffer(MemLoc.UB, dtypes.float32, make_layout((1, D)))
        gamma_ub = Buffer(MemLoc.UB, dtypes.float32, make_layout((1, D)))
        norm_ub = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((1, D)))
        norm_bf16_round_ub = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((1, D)))
        norm_fp32_ub = Buffer(MemLoc.UB, dtypes.float32, make_layout((1, D)))
        rope_input_ub = Buffer(MemLoc.UB, dtypes.float32, make_layout((1, 64)))
        cos_ub = Buffer(MemLoc.UB, dtypes.float32, make_layout((1, 64)))
        sin_ub = Buffer(MemLoc.UB, dtypes.float32, make_layout((1, 64)))
        record_ub = Buffer(MemLoc.UB, dtypes.uint8, make_layout((1, 544)))
        scale_ub = from_tensor(record_ub, dtypes.int16, make_layout((1, 272)))
        ps = self.page_size
        mem_copy(gamma_ub, tile_view(gamma_gm, (1, D), (0, 0)))
        for tok in range(block, self.tokens, nblk):
            mem_copy(
                input_ub,
                tile_view(kv_gm, (1, D), (tok, 0)),
                options=copy_options(l2_cache_ctl=L2_CACHE_DISABLE),
            )
            mem_copy(
                tile_view(cos_ub, (1, 32), (0, 0)),
                tile_view(rope_cos_gm, (1, 32), (tok, 0)),
            )
            mem_copy(
                tile_view(sin_ub, (1, 32), (0, 0)),
                tile_view(rope_sin_gm, (1, 32), (tok, 0)),
            )
            vec_sync_all()
            # One VF owns the complete UB chain. Each arithmetic fragment
            # keeps its VST->VLD barrier, including the explicit BF16 stages.
            with vf(mode="simd"):
                self.proj._rms_norm_key_value_row_vf(
                    input_ub, gamma_ub, norm_ub, norm_bf16_round_ub, norm_fp32_ub, D
                )
                self._rope_quantize_window_row_vf(
                    norm_ub, rope_input_ub, cos_ub, sin_ub, record_ub, scale_ub
                )
            vec_sync_all()
            slot = dtypes.int64(window_cache_slots_gm[tok])
            if slot >= ps:
                self._store_window_record(cache_gm, record_ub, slot)
            # Drain the record write before its UB is reused for another token.
            vec_sync_all()

    @jit
    def _rope_quantize_window_row_vf(
        self, norm_ub, rope_input_ub, cos_ub, sin_ub, record_ub, scale_ub
    ):
        full = rr.full_mask()
        tail = rr.vcast(
            rr.vload_unpack(norm_ub, D - 64, unpack_mode=rr.UnpackMode.B16_TO_B32),
            dtypes.float32,
            mask=full,
        )
        rr.vstore(rope_input_ub, 0, tail, full)
        rr.vmem_bar("vst_vld")
        self.rope_chunk._apply_rotary_embedding_vf(
            rope_input_ub, cos_ub, sin_ub, norm_ub, D - 64
        )
        self._quantize_window_cache_row_vf(norm_ub, record_ub, scale_ub, D // 2)

    @jit
    def _rms_norm_rope_quantize_window_rows2(
        self,
        kv_gm,
        gamma_gm,
        rope_cos_gm,
        rope_sin_gm,
        window_cache_slots_gm,
        cache_gm,
        block,
        nblk,
    ):
        """Two-row RMS VF followed by each row's unchanged RoPE/cache codec."""
        gamma_ub = Buffer(MemLoc.UB, dtypes.float32, make_layout((1, D)))
        input0_ub = Buffer(MemLoc.UB, dtypes.float32, make_layout((1, D)))
        input1_ub = Buffer(MemLoc.UB, dtypes.float32, make_layout((1, D)))
        norm0_ub = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((1, D)))
        norm1_ub = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((1, D)))
        round0_ub = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((1, D)))
        round1_ub = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((1, D)))
        xf0_ub = Buffer(MemLoc.UB, dtypes.float32, make_layout((1, D)))
        xf1_ub = Buffer(MemLoc.UB, dtypes.float32, make_layout((1, D)))
        rope0_ub = Buffer(MemLoc.UB, dtypes.float32, make_layout((1, 64)))
        rope1_ub = Buffer(MemLoc.UB, dtypes.float32, make_layout((1, 64)))
        cos0_ub = Buffer(MemLoc.UB, dtypes.float32, make_layout((1, 64)))
        cos1_ub = Buffer(MemLoc.UB, dtypes.float32, make_layout((1, 64)))
        sin0_ub = Buffer(MemLoc.UB, dtypes.float32, make_layout((1, 64)))
        sin1_ub = Buffer(MemLoc.UB, dtypes.float32, make_layout((1, 64)))
        record0_ub = Buffer(MemLoc.UB, dtypes.uint8, make_layout((1, 544)))
        record1_ub = Buffer(MemLoc.UB, dtypes.uint8, make_layout((1, 544)))
        scale0_ub = from_tensor(record0_ub, dtypes.int16, make_layout((1, 272)))
        scale1_ub = from_tensor(record1_ub, dtypes.int16, make_layout((1, 272)))
        mem_copy(gamma_ub, tile_view(gamma_gm, (1, D), (0, 0)))
        ps = self.page_size
        for row in range(block, self.tokens, 2 * nblk):
            second = row + nblk
            mem_copy(
                input0_ub,
                tile_view(kv_gm, (1, D), (row, 0)),
                options=copy_options(l2_cache_ctl=L2_CACHE_DISABLE),
            )
            mem_copy(
                tile_view(cos0_ub, (1, 32), (0, 0)),
                tile_view(rope_cos_gm, (1, 32), (row, 0)),
            )
            mem_copy(
                tile_view(sin0_ub, (1, 32), (0, 0)),
                tile_view(rope_sin_gm, (1, 32), (row, 0)),
            )
            if second < self.tokens:
                mem_copy(
                    input1_ub,
                    tile_view(kv_gm, (1, D), (second, 0)),
                    options=copy_options(l2_cache_ctl=L2_CACHE_DISABLE),
                )
                mem_copy(
                    tile_view(cos1_ub, (1, 32), (0, 0)),
                    tile_view(rope_cos_gm, (1, 32), (second, 0)),
                )
                mem_copy(
                    tile_view(sin1_ub, (1, 32), (0, 0)),
                    tile_view(rope_sin_gm, (1, 32), (second, 0)),
                )
            vec_sync_all()
            if second < self.tokens:
                with vf(mode="simd"):
                    self.proj._rms_norm_key_value_pair_vf(
                        input0_ub,
                        input1_ub,
                        gamma_ub,
                        norm0_ub,
                        norm1_ub,
                        round0_ub,
                        round1_ub,
                        xf0_ub,
                        xf1_ub,
                        D,
                    )
                    self._rope_quantize_window_row_vf(
                        norm0_ub, rope0_ub, cos0_ub, sin0_ub, record0_ub, scale0_ub
                    )
                    self._rope_quantize_window_row_vf(
                        norm1_ub, rope1_ub, cos1_ub, sin1_ub, record1_ub, scale1_ub
                    )
            else:
                with vf(mode="simd"):
                    self.proj._rms_norm_key_value_row_vf(
                        input0_ub, gamma_ub, norm0_ub, round0_ub, xf0_ub, D
                    )
                    self._rope_quantize_window_row_vf(
                        norm0_ub, rope0_ub, cos0_ub, sin0_ub, record0_ub, scale0_ub
                    )
            vec_sync_all()
            slot = dtypes.int64(window_cache_slots_gm[row])
            if slot >= ps:
                self._store_window_record(cache_gm, record0_ub, slot)
            if second < self.tokens:
                slot1 = dtypes.int64(window_cache_slots_gm[second])
                if slot1 >= ps:
                    self._store_window_record(cache_gm, record1_ub, slot1)
            vec_sync_all()

    @jit
    def _decode_full_compressed_cache(self, data_gm, dst_gm, block, nblk):
        # Native FP4 conversion with stored BF16 scales, 2*nblk AIV owners. RingBuffer edges
        # replace per-row sync_all; the existing B1 barrier drains the ring.
        ps = self.compressed_page_size
        if const_expr(self.cmp_decode_depth > 0):
            fp4_ub = RingBuffer(
                MemLoc.UB,
                dtypes.uint8,
                make_layout((1, 384)),
                depth=self.cmp_decode_depth,
            )
            dst_ub = RingBuffer(
                MemLoc.UB,
                dtypes.bfloat16,
                make_layout((1, D)),
                depth=self.cmp_decode_depth,
            )
        else:
            fp4_ub = Buffer(MemLoc.UB, dtypes.uint8, make_layout((1, 384)))
            dst_ub = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((1, D)))
        vec_id = block * 2 + get_subblock_id()
        vec_num = nblk * 2
        for flat in range(vec_id, data_gm.shape[0] * ps, vec_num):
            page = dtypes.int64(flat // ps)
            off = dtypes.int64(flat % ps)
            if const_expr(self.cmp_decode_depth > 0):
                fp4_write = fp4_ub.next_write()
            else:
                fp4_write = fp4_ub
            mem_copy(
                tile_view(fp4_write, (1, 320), (0, 0)),
                tile_view(
                    data_gm[page, None, None],
                    (1, 320),
                    (off, 0),
                ),
            )
            if self.cmp_decode_depth == 0:
                vec_sync_all()
            if const_expr(self.cmp_decode_depth > 0):
                fp4_read = fp4_ub.next_read()
                dst_write = dst_ub.next_write()
            else:
                fp4_read = fp4_ub
                dst_write = dst_ub
            self.cmp_decoder.decode(fp4_read, dst_write, 0)
            if self.cmp_decode_depth == 0:
                vec_sync_all()
            if const_expr(self.cmp_decode_depth > 0):
                dst_read = dst_ub.next_read()
            else:
                dst_read = dst_ub
            mem_copy(tile_view(dst_gm[page, None, None], (1, D), (off, 0)), dst_read)
            if self.cmp_decode_depth == 0:
                vec_sync_all()
        # The caller's existing global barrier drains the channel pipelines.

    @jit
    def _scale_bf16_query_row(self, x_ub, y_gm, r, n, mul_const):
        nc = n // VECTOR_CHUNK_ELEMENTS
        y_ub = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((1, n)))
        with vf(mode="simd"):
            full = rr.full_mask()
            cmul = rr.vdups(mul_const, dtypes.float32, mask=full)
            for c in range(nc):
                off = c * VECTOR_CHUNK_ELEMENTS
                x = rr.vcast(
                    rr.vload_unpack(x_ub, off, unpack_mode=rr.UnpackMode.B16_TO_B32),
                    dtypes.float32,
                    mask=full,
                )
                x = rr.vmul(x, cmul, mask=full)
                rr.vstore_pack(
                    y_ub,
                    off,
                    rr.vcast(x, dtypes.bfloat16, mask=full, reg_layout=RegLayout.ZERO),
                    full,
                    pack_mode=rr.PackMode.B32_TO_B16,
                )
            rr.vmem_bar("vst_vld")
        mem_copy(tile_view(y_gm, (1, n), (r, 0)), y_ub)

    @jit
    def _quantize_window_cache_row_vf(self, x_ub, data_ub, scale_ub, scale_offset=0):
        """Full-row E4M3/BF16-scale arithmetic inside an active VF region."""
        full = rr.full_mask()
        low = rr.create_mask("vl32", elem_bits=32)
        high = rr.mask_not(low, exec_mask=full)
        zero = rr.vdups(0.0, dtypes.float32, mask=full)
        one = rr.vdups(1, dtypes.int32, mask=full)
        no = rr.vdups(0, dtypes.int32, mask=full)
        bias_twice = rr.vdups(254, dtypes.int32, mask=full)
        for c in range(8):
            x = rr.vcast(
                rr.vload_unpack(x_ub, c * 64, unpack_mode=rr.UnpackMode.B16_TO_B32),
                dtypes.float32,
                mask=full,
            )
            x0 = rr.vselect(zero, x, cond_mask=high)
            x1 = rr.vselect(zero, x, cond_mask=low)
            a0 = rr.vreduce_max(rr.vabs(x0, mask=full), mask=full)
            a1 = rr.vreduce_max(rr.vabs(x1, mask=full), mask=full)
            e0 = rr.vreinterpret(
                rr.vshr(rr.vreinterpret(a0, dtypes.uint32), 23, mask=full), dtypes.int32
            )
            e1 = rr.vreinterpret(
                rr.vshr(rr.vreinterpret(a1, dtypes.uint32), 23, mask=full), dtypes.int32
            )
            b0 = rr.vmaxs(rr.vadds(e0, -8, mask=full), 114, mask=full)
            b1 = rr.vmaxs(rr.vadds(e1, -8, mask=full), 114, mask=full)
            t0 = rr.vmuls(
                rr.vreinterpret(rr.vshl(b0, 23, mask=full), dtypes.float32),
                448.0,
                mask=full,
            )
            t1 = rr.vmuls(
                rr.vreinterpret(rr.vshl(b1, 23, mask=full), dtypes.float32),
                448.0,
                mask=full,
            )
            b0 = rr.vadd(
                b0, rr.vselect(one, no, cond_mask=rr.vgt(a0, t0, mask=full)), mask=full
            )
            b1 = rr.vadd(
                b1, rr.vselect(one, no, cond_mask=rr.vgt(a1, t1, mask=full)), mask=full
            )
            inv0 = rr.vdup(
                rr.vreinterpret(
                    rr.vshl(rr.vsub(bias_twice, b0, mask=full), 23, mask=full),
                    dtypes.float32,
                ),
                mask=full,
            )
            inv1 = rr.vdup(
                rr.vreinterpret(
                    rr.vshl(rr.vsub(bias_twice, b1, mask=full), 23, mask=full),
                    dtypes.float32,
                ),
                mask=full,
            )
            y = rr.vmul(x, rr.vselect(inv1, inv0, cond_mask=high), mask=full)
            y = rr.vmins(rr.vmaxs(y, -448.0, mask=full), 448.0, mask=full)
            rr.vstore_pack(
                data_ub,
                c * 64,
                rr.vcast(y, dtypes.float8_e4m3fn, mask=full, reg_layout=RegLayout.ZERO),
                full,
                pack_mode=rr.PackMode.B32_TO_B8,
            )
            rr.vstore_first(
                scale_ub,
                scale_offset + c * 2,
                rr.vreinterpret_lanes(rr.vshl(b0, 7, mask=full), dtypes.int16),
            )
            rr.vstore_first(
                scale_ub,
                scale_offset + c * 2 + 1,
                rr.vreinterpret_lanes(rr.vshl(b1, 7, mask=full), dtypes.int16),
            )
        rr.vmem_bar("vst_vld")

    @jit
    def _apply_query_rope_scale_paired(
        self, src, scratch, cos_ub, sin_ub, dst, d, scale
    ):
        # D=512, RoPE=64 specialization. Preserve BF16 rounding after RoPE
        # and again after scaling, matching the baseline exactly.
        prefix = d - self.rope.rope_dim
        with vf(mode="simd"):
            full = rr.full_mask()
            for c in range(prefix // (2 * VECTOR_CHUNK_ELEMENTS)):
                x0 = rr.vload_unpack(
                    src,
                    2 * c * VECTOR_CHUNK_ELEMENTS,
                    unpack_mode=rr.UnpackMode.B16_TO_B32,
                )
                x1 = rr.vload_unpack(
                    src,
                    (2 * c + 1) * VECTOR_CHUNK_ELEMENTS,
                    unpack_mode=rr.UnpackMode.B16_TO_B32,
                )
                f0 = rr.vcast(x0, dtypes.float32, mask=full)
                f1 = rr.vcast(x1, dtypes.float32, mask=full)
                f0 = rr.vmuls(f0, scale, mask=full)
                f1 = rr.vmuls(f1, scale, mask=full)
                b0 = rr.vcast(f0, dtypes.bfloat16, mask=full, reg_layout=RegLayout.ZERO)
                b1 = rr.vcast(f1, dtypes.bfloat16, mask=full, reg_layout=RegLayout.ZERO)
                rr.vstore_pack(
                    dst,
                    2 * c * VECTOR_CHUNK_ELEMENTS,
                    b0,
                    full,
                    pack_mode=rr.PackMode.B32_TO_B16,
                )
                rr.vstore_pack(
                    dst,
                    (2 * c + 1) * VECTOR_CHUNK_ELEMENTS,
                    b1,
                    full,
                    pack_mode=rr.PackMode.B32_TO_B16,
                )
            if (prefix // VECTOR_CHUNK_ELEMENTS) % 2:
                offset = prefix - VECTOR_CHUNK_ELEMENTS
                x = rr.vcast(
                    rr.vload_unpack(src, offset, unpack_mode=rr.UnpackMode.B16_TO_B32),
                    dtypes.float32,
                    mask=full,
                )
                b = rr.vcast(
                    rr.vmuls(x, scale, mask=full),
                    dtypes.bfloat16,
                    mask=full,
                    reg_layout=RegLayout.ZERO,
                )
                rr.vstore_pack(dst, offset, b, full, pack_mode=rr.PackMode.B32_TO_B16)
            for c in range(self.rope.rope_dim // VECTOR_CHUNK_ELEMENTS):
                x = rr.vcast(
                    rr.vload_unpack(
                        src,
                        prefix + c * VECTOR_CHUNK_ELEMENTS,
                        unpack_mode=rr.UnpackMode.B16_TO_B32,
                    ),
                    dtypes.float32,
                    mask=full,
                )
                rr.vstore(scratch, c * VECTOR_CHUNK_ELEMENTS, x, full)
            rr.vmem_bar("vst_vld")
        with vf(mode="simd"):
            full = rr.full_mask()
            mask64 = rr.create_mask("vl64", elem_bits=16)
            one = rr.vdups(1, dtypes.uint32, mask=full)
            rnd = rr.vdups(0x7FFF, dtypes.uint32, mask=full)
            hi = rr.vdups(0xFFFF0000, dtypes.uint32, mask=full)

            def round_to_bf16_bits(v):
                b = rr.vreinterpret(v, dtypes.uint32)
                t = rr.vadd(
                    rr.vadd(b, rnd, mask=full),
                    rr.vbitwise_and(rr.vshr(b, 16, mask=full), one, mask=full),
                    mask=full,
                )
                return rr.vbitwise_and(t, hi, mask=full)

            for c in range(self.rope.rope_dim // VECTOR_CHUNK_ELEMENTS):
                even, odd = rr.vload_deinterleave(
                    scratch, c * VECTOR_CHUNK_ELEMENTS, width="b32"
                )
                co = rr.vload(cos_ub, c * (VECTOR_CHUNK_ELEMENTS // 2))
                si = rr.vload(sin_ub, c * (VECTOR_CHUNK_ELEMENTS // 2))
                oe, oo = rotate_pair(even, odd, co, si, full, True)
                # Preserve the intermediate BF16 quantization before scale.
                oe = rr.vmuls(
                    rr.vreinterpret(round_to_bf16_bits(oe), dtypes.float32),
                    scale,
                    mask=full,
                )
                oo = rr.vmuls(
                    rr.vreinterpret(round_to_bf16_bits(oo), dtypes.float32),
                    scale,
                    mask=full,
                )
                packed = rr.vbitwise_or(
                    rr.vshr(round_to_bf16_bits(oe), 16, mask=full),
                    round_to_bf16_bits(oo),
                    mask=full,
                )
                rr.vstore(
                    dst,
                    prefix + c * VECTOR_CHUNK_ELEMENTS,
                    rr.vreinterpret_lanes(packed, dtypes.bfloat16),
                    mask64,
                )
            rr.vmem_bar("vst_vld")

    @jit
    def _query_partition(self, worker):
        """Shared ownership for full and partial worker groups."""
        workers = self.query_workers
        if const_expr(self.dynamic_tokens):
            begin, end, step, part, parts = worker, self.tokens, workers, 0, 1
            if self.tokens < workers:
                begin = worker * self.tokens // workers
                first = (begin * workers + self.tokens - 1) // self.tokens
                limit = ((begin + 1) * workers + self.tokens - 1) // self.tokens
                end, step, part, parts = begin + 1, 1, worker - first, limit - first
            return begin, end, step, part, parts
        if const_expr(self.tokens < workers and workers % self.tokens == 0):
            owners = workers // self.tokens
            token = worker // owners
            return token, token + 1, 1, worker % owners, owners
        if const_expr(self.tokens < workers):
            token = worker * self.tokens // workers
            first = (token * workers + self.tokens - 1) // self.tokens
            end = ((token + 1) * workers + self.tokens - 1) // self.tokens
            return token, token + 1, 1, worker - first, end - first
        return worker, self.tokens, workers, 0, 1

    @jit
    def _prepare_query(self, qfull_gm, rope_cos_gm, rope_sin_gm, qb_gm, block, nblk):
        rope, d = self.rope, D
        rdim = self.rope.rope_dim
        cos_ub = Buffer(MemLoc.UB, dtypes.float32, make_layout((1, rdim)))
        sin_ub = Buffer(MemLoc.UB, dtypes.float32, make_layout((1, rdim)))
        if const_expr(self.qkv_qpipe):
            qb_ub = RingBuffer(MemLoc.UB, dtypes.bfloat16, make_layout((1, d)), depth=2)
        else:
            qb_ub = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((1, d)))
        q_f_ub = Buffer(MemLoc.UB, dtypes.float32, make_layout((1, d)))
        if const_expr(self.qkv_qpipe):
            qb_rot_ub = RingBuffer(
                MemLoc.UB, dtypes.bfloat16, make_layout((1, d)), depth=2
            )
        else:
            qb_rot_ub = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((1, d)))
        inv_sqrt_d = 1.0 / (d**0.5)
        # Small T uses both physical AIVs with unique row ownership. Larger
        # T retains the existing token-local schedule and phase barrier.
        vec_id = block * 2 + get_subblock_id()
        tok_begin, tok_end, tok_stride, part, parts = self._query_partition(vec_id)
        for tok in range(tok_begin, tok_end, tok_stride):
            mem_copy(
                tile_view(cos_ub, (1, 32), (0, 0)),
                tile_view(rope_cos_gm, (1, 32), (tok, 0)),
            )
            mem_copy(
                tile_view(sin_ub, (1, 32), (0, 0)),
                tile_view(rope_sin_gm, (1, 32), (tok, 0)),
            )
            qb_t = tile_view(
                qb_gm.view(self.tokens * self.heads, d), (self.heads, d), (tok, 0)
            )
            # (6) Q partial RoPE + 1/sqrt(d) -> bf16 q (no activation quant)
            for row in range(part, self.heads, parts):
                if const_expr(self.qkv_qpipe):
                    qb_write = qb_ub.next_write()
                else:
                    qb_write = qb_ub
                mem_copy(
                    qb_write,
                    tile_view(qfull_gm, (1, d), (tok, dtypes.int64(row))),
                    options=copy_options(l2_cache_ctl=L2_CACHE_DISABLE),
                )
                if not self.qkv_qpipe:
                    vec_sync_all()
                if const_expr(self.qkv_qpipe):
                    qb_read = qb_ub.next_read()
                    qb_rot_write = qb_rot_ub.next_write()
                else:
                    qb_read = qb_ub
                    qb_rot_write = qb_rot_ub
                if d == 512 and rdim == 64:
                    self._apply_query_rope_scale_paired(
                        qb_read, q_f_ub, cos_ub, sin_ub, qb_rot_write, d, inv_sqrt_d
                    )
                    if not self.qkv_qpipe:
                        vec_sync_all()
                    if const_expr(self.qkv_qpipe):
                        qb_rot_read = qb_rot_ub.next_read()
                    else:
                        qb_rot_read = qb_rot_ub
                    mem_copy(tile_view(qb_t, (1, d), (row, 0)), qb_rot_read)
                else:
                    rope._upcast_bf16_input(qb_read, q_f_ub)
                    rope._apply_rotary_embedding(q_f_ub, cos_ub, sin_ub, qb_rot_write)
                    if const_expr(self.qkv_qpipe):
                        qb_rot_read = qb_rot_ub.next_read()
                    else:
                        qb_rot_read = qb_rot_ub
                    self._scale_bf16_query_row(qb_rot_read, qb_t, row, d, inv_sqrt_d)
                if not self.qkv_qpipe:
                    vec_sync_all()
            if self.qkv_qpipe:
                vec_sync_all()

    def _run_online_attention(
        self,
        qb,
        window,
        compressed,
        win_indices,
        cmp_indices,
        sink,
        out,
        zero,
        offsets,
        partial,
        stats,
        decoded,
        block,
        zero_scratch=None,
    ):
        # Select the hardware adapter before declaring its bounded buffers.
        if self.native_attention:
            engine = SparseMlaAttention(
                64,
                32,
                128,
                True,
                self.mla_batch_consistency,
                pv_count=4 if self.resident_projection else 2,
            )
            engine.run(
                qb,
                window,
                compressed,
                win_indices,
                cmp_indices,
                sink,
                out,
                zero,
                self.tokens,
                self.grid,
                offsets,
                zero_scratch,
            )
        else:
            engine = _SplitKvAttention(
                self.tokens,
                self.heads,
                self.split_kv_parts,
                self.k,
                self.win_len,
                indexed=self.cmp_decode_indexed,
                batch_consistency=self.mla_batch_consistency,
            )
            engine.run(
                qb,
                window,
                compressed if self.cmp_decode_indexed else decoded,
                win_indices,
                cmp_indices,
                sink,
                partial,
                stats,
                block,
                zero,
            )

    @jit
    def _dynamic_mega_mla(
        self,
        x,
        gamma_q,
        gamma_kv,
        wqa,
        wkv,
        wqb,
        sqa,
        skv,
        sqb,
        win,
        cmp,
        wi,
        ci,
        sink,
        cos,
        sin,
        slots,
        wt,
        ct,
        wl,
        cl,
        out,
        fp32,
        bf16,
        fp8,
        e8,
        int32,
        cu_q=None,
        used_q=None,
        used_win=None,
        used_cmp=None,
        query_meta=None,
        sx=None,
        batch_count=1,
    ):
        """Bound on-chip tiles; all problem extents and page pitches come from the ABI."""
        # Drop the singleton KV-head axis explicitly. A rank-four page slice
        # retains that axis in its layout, so a two-dimensional tile would clip
        # nonzero rows against the singleton extent instead of the page size.
        win = from_tensor(
            win,
            layout=make_layout(
                (win.shape[0], win.shape[1], 544), stride=(win.stride[0], 544, 1)
            ),
        )
        cmp = from_tensor(
            cmp,
            layout=make_layout(
                (cmp.shape[0], cmp.shape[1], 320), stride=(cmp.stride[0], 320, 1)
            ),
        )
        self.tokens = x.shape[0]
        self.grid = get_block_num()
        self.query_workers = 2 * self.grid
        self.page_size, self.compressed_page_size = win.shape[1], cmp.shape[1]
        self.win_len, self.k = wi.shape[1], wi.shape[1] + ci.shape[1]
        self.dynamic_tokens = True
        self.proj.m = self.tokens
        self.proj.m_tiles = (self.tokens + 15) // 16
        self.proj.p1_m_tiles = (self.tokens + self.proj.p1_m - 1) // self.proj.p1_m
        self.proj.k1.m, self.proj.k2.m, self.proj.k3.m = (self.tokens,) * 3
        self.proj.k2.dynamic_m = True
        projection_cache_ctl = dtypes.int32(
            L2_CACHE_DISABLE if self.tokens <= self.proj.k2.base_m else 1
        )
        self.proj.k2.l2_cache_ctl_b = projection_cache_ctl
        self.proj.k2.l2_cache_ctl_scale_b = projection_cache_ctl
        filt = self.sequence_filter
        filt.tokens, filt.batches = self.tokens, batch_count
        filt.page_size, filt.compressed_page_size = (
            self.page_size,
            self.compressed_page_size,
        )
        filt.win_len, filt.cmp_len = self.win_len, ci.shape[1]
        filt.config = replace(filt.config, tokens=self.tokens, batches=batch_count)
        layout = AttentionWorkspaceLayout(
            self.tokens,
            self.heads,
            self.k,
            cmp.shape[0],
            self.page_size,
            "indexed" if self.cmp_decode_indexed else "predecode",
            grid=self.grid,
            win_len=self.win_len,
            compressed_page_size=self.compressed_page_size,
            dynamic_shapes=True,
        )
        w = layout.bind(fp32, bf16, fp8, e8, int32)
        block, worker, workers = (
            get_block_idx(),
            get_block_idx() * 2 + get_subblock_id(),
            self.grid * 2,
        )
        fid = (0, 1, 2)
        if not is_aic():
            filt.run(
                wi,
                ci,
                wl,
                cl,
                wt,
                ct,
                cu_q,
                used_q,
                used_win,
                used_cmp,
                slots,
                w["seq_win_idx"],
                w["seq_cmp_idx"],
                w["seq_slot"],
                worker,
                workers,
                win.shape[0],
                cmp.shape[0],
                query_meta,
            )
            self._clear_projection_rows(w["qr"], w["kv"], w["zero"], worker, workers)
            if const_expr(sx is None):
                self.proj._quantize_mxfp8_rows(
                    x, w["x8"], w["sx"], worker, workers, self.tokens, HID
                )
        global_sync_all(flag_ids=fid)
        self._run_qa_kv_projection(
            w["qr"],
            w["kv"],
            w["x8"] if sx is None else x,
            wqa,
            wkv,
            w["sx"] if sx is None else sx,
            sqa,
            skv,
            block,
        )
        global_sync_all(flag_ids=fid)
        if not is_aic():
            if get_subblock_id() == 0:
                self.proj._rms_norm_quantize_query(
                    w["qr"],
                    gamma_q,
                    w["qn8"],
                    w["sqn"],
                    block,
                    self.grid,
                    self.tokens,
                    QLORA,
                )
            else:
                self._rms_norm_rope_quantize_window_cache(
                    w["kv"],
                    gamma_kv,
                    cos,
                    sin,
                    w["seq_slot"],
                    win,
                    block,
                    self.grid,
                )
        global_sync_all(flag_ids=fid)
        cube_sync_all()
        vec_sync_all()
        onchip_rewind(reset_sync_id=True)
        pipeline = _create_projection_pipeline(16, BN2, BK2, KL1_2, SKL1_2, l0b_depth=2)
        _bind_projection_pipeline(self.proj.k2, pipeline)
        if is_aic():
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
        if not is_aic():
            self._prepare_query(w["qfull"], cos, sin, w["qb"], block, self.grid)
            if const_expr(not self.cmp_decode_indexed):
                self._decode_full_compressed_cache(cmp, w["cmp_dec"], block, self.grid)
        global_sync_all(flag_ids=fid)
        cube_sync_all()
        vec_sync_all()
        onchip_rewind(reset_sync_id=True)
        attention = _SplitKvAttention(
            self.tokens,
            self.heads,
            1,
            self.k,
            self.win_len,
            indexed=self.cmp_decode_indexed,
            batch_consistency=self.mla_batch_consistency,
            dynamic_shapes=True,
        )
        attention.run(
            w["qb"],
            win,
            cmp if self.cmp_decode_indexed else w["cmp_dec"],
            w["seq_win_idx"],
            w["seq_cmp_idx"],
            sink,
            w["partial_o"],
            w["softmax_stats"],
            block,
            w["zero"],
        )
        global_sync_all(flag_ids=fid)
        cube_sync_all()
        vec_sync_all()
        onchip_rewind(reset_sync_id=True)
        if not is_aic():
            merge = _SplitKvAttentionMerge(
                self.heads, self.tokens, 1, workers, dynamic_shapes=True
            )
            for item in range(worker, self.tokens * self.heads, workers):
                merge.run(w["partial_o"], w["softmax_stats"], out, item)

    @jit
    def _mega_mla_body(
        self,
        hidden_states_gm: Tensor,
        query_norm_weight_gm: Tensor,
        kv_norm_weight_gm: Tensor,
        query_down_proj_weight_gm: Tensor,
        kv_proj_weight_gm: Tensor,
        query_up_proj_weight_gm: Tensor,
        query_down_proj_scale_gm: Tensor,
        kv_proj_scale_gm: Tensor,
        query_up_proj_scale_gm: Tensor,
        k_cache_gm: Tensor,
        extra_k_cache_gm: Tensor,
        indices_in_kvcache_gm: Tensor,
        extra_indices_in_kvcache_gm: Tensor,
        attn_sink_gm: Tensor,
        rope_cos_gm: Tensor,
        rope_sin_gm: Tensor,
        window_cache_slots_gm: Tensor,
        block_table_gm: Tensor,
        extra_block_table_gm: Tensor,
        topk_length_gm: Tensor,
        extra_topk_length_gm: Tensor,
        out_gm: Tensor,
        workspace_gm: Tensor,
        workspace_bf16_gm: Tensor,
        workspace_fp8_gm: Tensor,
        workspace_e8m0_gm: Tensor,
        workspace_int32_gm: Tensor,
        owner_cu_q=None,
        owner_used_q=None,
        owner_used_win=None,
        owner_used_cmp=None,
        owner_slots=None,
        hidden_states_scale_gm=None,
    ):
        # Workspace regions are disjoint; attention reuses dead qfull
        # only after the query phase has globally joined.
        # Existing phase barriers publish them across their producer/consumer cores.
        w = self.workspace_layout.bind(
            workspace_gm,
            workspace_bf16_gm,
            workspace_fp8_gm,
            workspace_e8m0_gm,
            workspace_int32_gm,
        )
        qr_gm, kv_gm, qfull_gm = w["qr"], w["kv"], w["qfull"]
        x8_gm, sx_gm, qn8_gm, sqn_gm = w["x8"], w["sx"], w["qn8"], w["sqn"]
        if const_expr(hidden_states_scale_gm is not None):
            x8_gm, sx_gm = hidden_states_gm, hidden_states_scale_gm
        kvn_gm, zero_gm = w["kvn"], w["zero"]
        qb_gm = w["qb"]
        v_gm = w["cmp_dec"]
        ps = self.page_size
        if const_expr(k_cache_gm.stride[0] == ps * 544):
            win_flat = k_cache_gm.view(k_cache_gm.shape[0], ps * 544)
        else:
            # Only merge page-local contiguous axes; a packed reshape would
            # discard the caller's page pitch on the supported DSL package.
            win_flat = k_cache_gm.flatten(1, 3)
        wkc_gm = win_flat.view(dtypes.int8)
        if const_expr(extra_k_cache_gm.stride[0] == self.compressed_page_size * 320):
            ckc_gm = extra_k_cache_gm.view(
                extra_k_cache_gm.shape[0], self.compressed_page_size, 320
            )
        else:
            ckc_gm = extra_k_cache_gm.flatten(1, 2)
        block, nblk = get_block_idx(), get_block_num()
        # One shared flag triple, reused by every barrier (manual id reuse).
        # This kernel owns one reusable global-barrier triple. Cross-core
        # attention channels are created only after the phase drain/rewind.
        fid = (0, 1, 2)
        use_byte_offsets = (
            self.resident_projection
            and self.native_attention
            and k_cache_gm.stride[0] == ps * 544
            and ckc_gm.stride[0] == self.compressed_page_size * 320
            and k_cache_gm.stride[0] * k_cache_gm.shape[0] <= 2147483647
            and ckc_gm.stride[0] * ckc_gm.shape[0] <= 2147483647
        )
        prepared_offsets = None
        if const_expr(use_byte_offsets):
            prepared_offsets = w["offset_plan"]
        # Both consumers must see the same physical rows, including the
        # TopK mask and page mapping applied by PhysicalIndexNormalizer.
        if const_expr(
            owner_cu_q is not None
            or self.cache_batch_stride
            or self.win_length_stride
            or self.cmp_length_stride
        ):
            win_rows, cmp_rows = w["seq_win_idx"], w["seq_cmp_idx"]
        else:
            win_rows, cmp_rows = indices_in_kvcache_gm, extra_indices_in_kvcache_gm
        self._run_projection_stages(
            qr_gm,
            kv_gm,
            qfull_gm,
            hidden_states_gm,
            query_norm_weight_gm,
            kv_norm_weight_gm,
            query_down_proj_weight_gm,
            kv_proj_weight_gm,
            query_up_proj_weight_gm,
            x8_gm,
            sx_gm,
            qn8_gm,
            sqn_gm,
            query_down_proj_scale_gm,
            kv_proj_scale_gm,
            query_up_proj_scale_gm,
            kvn_gm,
            ckc_gm,
            v_gm,
            extra_indices_in_kvcache_gm,
            extra_topk_length_gm,
            zero_gm,
            extra_block_table_gm,
            rope_cos_gm,
            rope_sin_gm,
            window_cache_slots_gm,
            wkc_gm,
            block,
            nblk,
            fid,
            qb_gm,
            indices_in_kvcache_gm,
            block_table_gm,
            topk_length_gm,
            owner_cu_q,
            owner_used_q,
            owner_used_win,
            owner_used_cmp,
            owner_slots,
            win_rows,
            cmp_rows,
            k_cache_gm.shape[0],
            prepared_offsets,
            hidden_states_scale_gm is not None,
        )
        if const_expr(self.mode != "proj"):
            global_sync_all(flag_ids=fid)
            if const_expr(not self.resident_projection):
                self._prepare_query(
                    qfull_gm, rope_cos_gm, rope_sin_gm, qb_gm, block, nblk
                )
                global_sync_all(flag_ids=fid)
            if const_expr(self.mode != "cache"):
                partial, stats = None, None
                if const_expr(self.split_kv_parts > 1 or not self.native_attention):
                    partial, stats = w["partial_o"], w["softmax_stats"]
                if const_expr(self.resident_projection):
                    # Drain streamed projection reads before recycling Cube IDs.
                    cube_sync_all()
                vec_sync_all()
                onchip_rewind(reset_sync_id=True)
                zero_scratch = None
                if const_expr(
                    self.native_attention
                    and qfull_gm.shape[0] * qfull_gm.shape[1] >= 2 * self.grid * D
                ):
                    # Resident projection never writes qfull; streamed projection
                    # has finished every qfull read at the global query join above.
                    # Only now may attention reuse its prefix for private zeros.
                    zero_scratch = qfull_gm.view(qfull_gm.shape[0] * qfull_gm.shape[1])[
                        0:2 * self.grid * D,
                    ].view(2 * self.grid, D)
                self._run_online_attention(
                    qb_gm,
                    k_cache_gm.flatten(1, 2),
                    ckc_gm,
                    win_rows,
                    cmp_rows,
                    attn_sink_gm,
                    out_gm,
                    zero_gm,
                    prepared_offsets,
                    partial,
                    stats,
                    v_gm,
                    block,
                    zero_scratch,
                )
                if const_expr(self.split_kv_parts > 1 or not self.native_attention):
                    vec_sync_all()
                    global_sync_all(flag_ids=fid)
                    onchip_rewind(reset_sync_id=True)
                    merge = _SplitKvAttentionMerge(
                        self.heads, self.tokens, self.split_kv_parts, self.grid * 2
                    )
                    for row in range(
                        block * 2 + get_subblock_id(),
                        self.tokens * self.heads // merge.rows,
                        nblk * 2,
                    ):
                        merge.run(partial, stats, out_gm, row)

    @kernel
    def mega_mla(
        self,
        hidden_states_gm: Tensor,
        query_norm_weight_gm: Tensor,
        kv_norm_weight_gm: Tensor,
        query_down_proj_weight_gm: Tensor,
        kv_proj_weight_gm: Tensor,
        query_up_proj_weight_gm: Tensor,
        query_down_proj_scale_gm: Tensor,
        kv_proj_scale_gm: Tensor,
        query_up_proj_scale_gm: Tensor,
        k_cache_gm: Tensor,
        extra_k_cache_gm: Tensor,
        indices_in_kvcache_gm: Tensor,
        extra_indices_in_kvcache_gm: Tensor,
        attn_sink_gm: Tensor,
        rope_cos_gm: Tensor,
        rope_sin_gm: Tensor,
        window_cache_slots_gm: Tensor,
        block_table_gm: Tensor,
        extra_block_table_gm: Tensor,
        topk_length_gm: Tensor,
        extra_topk_length_gm: Tensor,
        out_gm: Tensor,
        workspace_gm: Tensor,
        workspace_bf16_gm: Tensor,
        workspace_fp8_gm: Tensor,
        workspace_e8m0_gm: Tensor,
        workspace_int32_gm: Tensor,
        hidden_states_scale_gm: Tensor = None,
        batch_count=1,
    ):
        if const_expr(self.dynamic_shapes):
            self._dynamic_mega_mla(
                hidden_states_gm,
                query_norm_weight_gm,
                kv_norm_weight_gm,
                query_down_proj_weight_gm,
                kv_proj_weight_gm,
                query_up_proj_weight_gm,
                query_down_proj_scale_gm,
                kv_proj_scale_gm,
                query_up_proj_scale_gm,
                k_cache_gm,
                extra_k_cache_gm,
                indices_in_kvcache_gm,
                extra_indices_in_kvcache_gm,
                attn_sink_gm,
                rope_cos_gm,
                rope_sin_gm,
                window_cache_slots_gm,
                block_table_gm,
                extra_block_table_gm,
                topk_length_gm,
                extra_topk_length_gm,
                out_gm,
                workspace_gm,
                workspace_bf16_gm,
                workspace_fp8_gm,
                workspace_e8m0_gm,
                workspace_int32_gm,
                cu_q=None,
                used_q=None,
                used_win=None,
                used_cmp=None,
                query_meta=None,
                sx=hidden_states_scale_gm,
                batch_count=batch_count,
            )
            return
        self._mega_mla_body(
            hidden_states_gm,
            query_norm_weight_gm,
            kv_norm_weight_gm,
            query_down_proj_weight_gm,
            kv_proj_weight_gm,
            query_up_proj_weight_gm,
            query_down_proj_scale_gm,
            kv_proj_scale_gm,
            query_up_proj_scale_gm,
            k_cache_gm,
            extra_k_cache_gm,
            indices_in_kvcache_gm,
            extra_indices_in_kvcache_gm,
            attn_sink_gm,
            rope_cos_gm,
            rope_sin_gm,
            window_cache_slots_gm,
            block_table_gm,
            extra_block_table_gm,
            topk_length_gm,
            extra_topk_length_gm,
            out_gm,
            workspace_gm,
            workspace_bf16_gm,
            workspace_fp8_gm,
            workspace_e8m0_gm,
            workspace_int32_gm,
            hidden_states_scale_gm=hidden_states_scale_gm,
        )

    @kernel
    def mega_mla_with_seqlens(
        self,
        hidden_states_gm: Tensor,
        query_norm_weight_gm: Tensor,
        kv_norm_weight_gm: Tensor,
        query_down_proj_weight_gm: Tensor,
        kv_proj_weight_gm: Tensor,
        query_up_proj_weight_gm: Tensor,
        query_down_proj_scale_gm: Tensor,
        kv_proj_scale_gm: Tensor,
        query_up_proj_scale_gm: Tensor,
        k_cache_gm: Tensor,
        extra_k_cache_gm: Tensor,
        indices_in_kvcache_gm: Tensor,
        extra_indices_in_kvcache_gm: Tensor,
        attn_sink_gm: Tensor,
        rope_cos_gm: Tensor,
        rope_sin_gm: Tensor,
        window_cache_slots_gm: Tensor,
        block_table_gm: Tensor,
        extra_block_table_gm: Tensor,
        topk_length_gm: Tensor,
        extra_topk_length_gm: Tensor,
        out_gm: Tensor,
        workspace_gm: Tensor,
        workspace_bf16_gm: Tensor,
        workspace_fp8_gm: Tensor,
        workspace_e8m0_gm: Tensor,
        workspace_int32_gm: Tensor,
        cu_seqlens_qo_gm: Tensor,
        seqused_q_gm: Tensor,
        cache_seqlens_gm: Tensor,
        extra_cache_seqlens_gm: Tensor,
        hidden_states_scale_gm: Tensor = None,
        batch_count=1,
    ):
        if const_expr(self.dynamic_shapes):
            self._dynamic_mega_mla(
                hidden_states_gm,
                query_norm_weight_gm,
                kv_norm_weight_gm,
                query_down_proj_weight_gm,
                kv_proj_weight_gm,
                query_up_proj_weight_gm,
                query_down_proj_scale_gm,
                kv_proj_scale_gm,
                query_up_proj_scale_gm,
                k_cache_gm,
                extra_k_cache_gm,
                indices_in_kvcache_gm,
                extra_indices_in_kvcache_gm,
                attn_sink_gm,
                rope_cos_gm,
                rope_sin_gm,
                window_cache_slots_gm,
                block_table_gm,
                extra_block_table_gm,
                topk_length_gm,
                extra_topk_length_gm,
                out_gm,
                workspace_gm,
                workspace_bf16_gm,
                workspace_fp8_gm,
                workspace_e8m0_gm,
                workspace_int32_gm,
                cu_q=cu_seqlens_qo_gm,
                used_q=seqused_q_gm,
                used_win=cache_seqlens_gm,
                used_cmp=extra_cache_seqlens_gm,
                query_meta=None,
                sx=hidden_states_scale_gm,
                batch_count=batch_count,
            )
            return
        w = self.workspace_layout.bind(
            workspace_gm,
            workspace_bf16_gm,
            workspace_fp8_gm,
            workspace_e8m0_gm,
            workspace_int32_gm,
        )
        # During P0 only subblock 1 filters indices. During P1 both AIVs
        # participate. Match the local row count allocated by run_grouped.
        workers = self.grid if self.sequence_in_p0 else 2 * self.grid
        local_rows = (self.tokens + workers - 1) // workers
        grouped = (
            self.sequence_filter.config.query_metadata_mode == "none"
            and (
                self.sequence_filter.config.batches * 24
                + self.tokens * 4
                + (block_table_gm.shape[1] + extra_block_table_gm.shape[1]) * 4
                + (4 + local_rows) * self.k * 4
            )
            <= get_mem_size("ub") - 64 * 1024
            and (
                not self.sequence_filter.config.paged
                or (
                    self.page_size in (64, 128, 256)
                    and self.compressed_page_size in (64, 128, 256)
                    and 0 < block_table_gm.shape[1] <= 8192
                    and 0 < extra_block_table_gm.shape[1] <= 8192
                )
            )
        )
        if const_expr(grouped):
            self._mega_mla_body(
                hidden_states_gm,
                query_norm_weight_gm,
                kv_norm_weight_gm,
                query_down_proj_weight_gm,
                kv_proj_weight_gm,
                query_up_proj_weight_gm,
                query_down_proj_scale_gm,
                kv_proj_scale_gm,
                query_up_proj_scale_gm,
                k_cache_gm,
                extra_k_cache_gm,
                indices_in_kvcache_gm,
                extra_indices_in_kvcache_gm,
                attn_sink_gm,
                rope_cos_gm,
                rope_sin_gm,
                w["seq_slot"],
                block_table_gm,
                extra_block_table_gm,
                topk_length_gm,
                extra_topk_length_gm,
                out_gm,
                workspace_gm,
                workspace_bf16_gm,
                workspace_fp8_gm,
                workspace_e8m0_gm,
                workspace_int32_gm,
                cu_seqlens_qo_gm,
                seqused_q_gm,
                cache_seqlens_gm,
                extra_cache_seqlens_gm,
                window_cache_slots_gm,
                hidden_states_scale_gm=hidden_states_scale_gm,
            )
        else:
            self.sequence_filter.run(
                indices_in_kvcache_gm,
                extra_indices_in_kvcache_gm,
                topk_length_gm,
                extra_topk_length_gm,
                block_table_gm,
                extra_block_table_gm,
                cu_seqlens_qo_gm,
                seqused_q_gm,
                cache_seqlens_gm,
                extra_cache_seqlens_gm,
                window_cache_slots_gm,
                w["seq_win_idx"],
                w["seq_cmp_idx"],
                w["seq_slot"],
                get_block_idx() * 2 + get_subblock_id(),
                get_block_num() * 2,
                k_cache_gm.shape[0],
                extra_k_cache_gm.shape[0],
            )
            # Drain local metadata writes. P0 only quantizes x and clears disjoint
            # projection buffers; its B0 barrier publishes metadata before the
            # first P1 indexed decode and the P2 cache writer consume it.
            vec_sync_all()
            # Sequence scratch is dead after the local drain; recycle its buffer IDs.
            onchip_rewind(reset_sync_id=True)
            global_sync_all(flag_ids=(0, 1, 2))
            self._mega_mla_body(
                hidden_states_gm,
                query_norm_weight_gm,
                kv_norm_weight_gm,
                query_down_proj_weight_gm,
                kv_proj_weight_gm,
                query_up_proj_weight_gm,
                query_down_proj_scale_gm,
                kv_proj_scale_gm,
                query_up_proj_scale_gm,
                k_cache_gm,
                extra_k_cache_gm,
                w["seq_win_idx"],
                w["seq_cmp_idx"],
                attn_sink_gm,
                rope_cos_gm,
                rope_sin_gm,
                w["seq_slot"],
                block_table_gm,
                extra_block_table_gm,
                topk_length_gm,
                extra_topk_length_gm,
                out_gm,
                workspace_gm,
                workspace_bf16_gm,
                workspace_fp8_gm,
                workspace_e8m0_gm,
                workspace_int32_gm,
                hidden_states_scale_gm=hidden_states_scale_gm,
            )

    @kernel
    def mega_mla_with_metadata(
        self,
        hidden_states_gm: Tensor,
        query_norm_weight_gm: Tensor,
        kv_norm_weight_gm: Tensor,
        query_down_proj_weight_gm: Tensor,
        kv_proj_weight_gm: Tensor,
        query_up_proj_weight_gm: Tensor,
        query_down_proj_scale_gm: Tensor,
        kv_proj_scale_gm: Tensor,
        query_up_proj_scale_gm: Tensor,
        k_cache_gm: Tensor,
        extra_k_cache_gm: Tensor,
        indices_in_kvcache_gm: Tensor,
        extra_indices_in_kvcache_gm: Tensor,
        attn_sink_gm: Tensor,
        rope_cos_gm: Tensor,
        rope_sin_gm: Tensor,
        window_cache_slots_gm: Tensor,
        block_table_gm: Tensor,
        extra_block_table_gm: Tensor,
        topk_length_gm: Tensor,
        extra_topk_length_gm: Tensor,
        out_gm: Tensor,
        workspace_gm: Tensor,
        workspace_bf16_gm: Tensor,
        workspace_fp8_gm: Tensor,
        workspace_e8m0_gm: Tensor,
        workspace_int32_gm: Tensor,
        cu_seqlens_qo_gm: Tensor,
        seqused_q_gm: Tensor,
        cache_seqlens_gm: Tensor,
        extra_cache_seqlens_gm: Tensor,
        query_metadata_gm: Tensor,
        hidden_states_scale_gm: Tensor = None,
        batch_count=1,
    ):
        if const_expr(self.dynamic_shapes):
            self._dynamic_mega_mla(
                hidden_states_gm,
                query_norm_weight_gm,
                kv_norm_weight_gm,
                query_down_proj_weight_gm,
                kv_proj_weight_gm,
                query_up_proj_weight_gm,
                query_down_proj_scale_gm,
                kv_proj_scale_gm,
                query_up_proj_scale_gm,
                k_cache_gm,
                extra_k_cache_gm,
                indices_in_kvcache_gm,
                extra_indices_in_kvcache_gm,
                attn_sink_gm,
                rope_cos_gm,
                rope_sin_gm,
                window_cache_slots_gm,
                block_table_gm,
                extra_block_table_gm,
                topk_length_gm,
                extra_topk_length_gm,
                out_gm,
                workspace_gm,
                workspace_bf16_gm,
                workspace_fp8_gm,
                workspace_e8m0_gm,
                workspace_int32_gm,
                cu_q=cu_seqlens_qo_gm,
                used_q=seqused_q_gm,
                used_win=cache_seqlens_gm,
                used_cmp=extra_cache_seqlens_gm,
                query_meta=query_metadata_gm,
                sx=hidden_states_scale_gm,
                batch_count=batch_count,
            )
            return
        w = self.workspace_layout.bind(
            workspace_gm,
            workspace_bf16_gm,
            workspace_fp8_gm,
            workspace_e8m0_gm,
            workspace_int32_gm,
        )
        self.sequence_filter.run(
            indices_in_kvcache_gm,
            extra_indices_in_kvcache_gm,
            topk_length_gm,
            extra_topk_length_gm,
            block_table_gm,
            extra_block_table_gm,
            cu_seqlens_qo_gm,
            seqused_q_gm,
            cache_seqlens_gm,
            extra_cache_seqlens_gm,
            window_cache_slots_gm,
            w["seq_win_idx"],
            w["seq_cmp_idx"],
            w["seq_slot"],
            get_block_idx() * 2 + get_subblock_id(),
            get_block_num() * 2,
            k_cache_gm.shape[0],
            extra_k_cache_gm.shape[0],
            query_metadata_gm,
        )
        vec_sync_all()
        # Sequence scratch is dead after the local drain; recycle its buffer IDs.
        onchip_rewind(reset_sync_id=True)
        global_sync_all(flag_ids=(0, 1, 2))
        self._mega_mla_body(
            hidden_states_gm,
            query_norm_weight_gm,
            kv_norm_weight_gm,
            query_down_proj_weight_gm,
            kv_proj_weight_gm,
            query_up_proj_weight_gm,
            query_down_proj_scale_gm,
            kv_proj_scale_gm,
            query_up_proj_scale_gm,
            k_cache_gm,
            extra_k_cache_gm,
            w["seq_win_idx"],
            w["seq_cmp_idx"],
            attn_sink_gm,
            rope_cos_gm,
            rope_sin_gm,
            w["seq_slot"],
            block_table_gm,
            extra_block_table_gm,
            topk_length_gm,
            extra_topk_length_gm,
            out_gm,
            workspace_gm,
            workspace_bf16_gm,
            workspace_fp8_gm,
            workspace_e8m0_gm,
            workspace_int32_gm,
            hidden_states_scale_gm=hidden_states_scale_gm,
        )
