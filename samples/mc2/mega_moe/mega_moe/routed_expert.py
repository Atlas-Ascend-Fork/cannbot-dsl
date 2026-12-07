# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


"""Routed-expert GMM1/activation/GMM2 and weight streaming stages."""

from cannbotdsl import range as dsl_range
from cannbotdsl import (
    Buffer,
    Constexpr,
    MemLoc,
    copy_options,
    dtypes,
    get_block_idx,
    get_ctrl,
    jit,
    mem_copy,
    scalar,
    set_ctrl,
)
from cannbotdsl.lang import const_expr, range_constexpr, vf
from cannbotdsl.ops import reg
from cannbotdsl.ops.matmul import matmul
from cannbotdsl.ring_buffer import RingBuffer
from cannbotdsl.tensor import (
    from_tensor,
    make_layout,
    tile_slice,
)

from .layout import (
    INTERMEDIATE,
    UINT32_BYTES,
    G2_DONE,
    DESCRIPTOR_SEQUENCE_STRIDE,
    ACT_PROGRESS_BASE,
    ACT_PROGRESS_STRIDE,
    BASE_M,
    BF16_BYTES,
    CACHE_LINE_WORDS,
    COMPUTE_ROWS,
    DESCRIPTOR_LAYER_STRIDE,
    DISPATCHED,
    DOWN_TILES,
    FP4_NIBBLE_BITS,
    FRAGMENT_ROWS,
    G1_DONE,
    GATE_UP_TILES,
    META_READY,
    MX_GROUP_ELEMENTS,
    POOL_BEGIN,
    POOL_COUNT,
    POOL_EXPERT,
    POOL_VALID,
    PREFETCH_GMM1_STARTED,
    ROUTED_HIDDEN,
    ROUTED_SCALES,
    TAIL_G1_ROTATION,
    TASK_CORE_ROTATION,
    TILE_K,
    TILE_N,
    TOKEN_COUNT,
    SCALE_PAIR,
)
from .config import QuantConfig
from .peer_sync import (
    wait_g2_fix_completion,
    sequence_reached,
    scalar_to_dma,
    release_g2_fix_credit,
    descriptor_row,
    acquire_g2_fix_credit,
    advance_weight_g2_completion,
    control_address,
    cube_ready,
    cube_wait,
    dma_out_to_scalar,
    issue_g2_fix_completion,
    issued_row,
    publish_descriptor,
    read_word,
    wait_word,
)
from .vector_math import (
    PAIR_PACKET_BYTES,
    PAIR_PACKET_WORDS,
    PAIR_SCALE_OFFSET,
    PAIR_SCALES,
    PAIR_WIDTH,
    quantize_n_tile_wide,
    quantize_paired_rows,
)

DISPATCH_PREFETCH_GROUPS = 4

SHARED_K = 2 * TILE_K
MAD_K = TILE_K // 2
K_PARTS = TILE_K // MAD_K
K_CHUNKS = ROUTED_HIDDEN // TILE_K
INPUT_SCALE_CACHE_SHAPE = (ROUTED_SCALES, COMPUTE_ROWS)
INPUT_SCALE_CACHE_STAGES = 1
PACKED_WEIGHT_CHUNK = TILE_N * TILE_K // 2
EXPANDED_WEIGHT_CHUNK = TILE_N * TILE_K
PACKED_WEIGHT_TILE = TILE_N * ROUTED_HIDDEN // 2
CACHE_READ = 1
CACHE_NOTALLOC_KEEP = 4
CACHE_WRITE = 0
UNIT_ACCUMULATE = 2
UNIT_FINAL = 3
COMM_SUBBLOCK = 1
FP4_CTRL_CLEAR_MASK = (1 << 60) | (1 << 48)
FP4_PAYLOAD_MASK = -100
BYTE_BITS = 8
DECODE_LANES = 256
DECODE_UNROLL = 8


@jit
def activate_n_tile(
    source,
    smooth,
    mid_q,
    mid_sf,
    block,
    n_tile,
    first,
    valid,
    quant: Constexpr[QuantConfig],
    clamp: Constexpr[float],
    has_smooth: Constexpr[bool],
):
    """Apply SwiGLU and MX quantization to one routed activation tile."""
    factor = Buffer(
        MemLoc.UB, dtypes.float32, make_layout((PAIR_WIDTH if has_smooth else 1,))
    )
    packets = Buffer(
        MemLoc.UB, dtypes.uint32, make_layout((FRAGMENT_ROWS, PAIR_PACKET_WORDS))
    )
    if has_smooth:
        mem_copy(factor, smooth)
    quantize_paired_rows(source, factor, packets, valid, quant, clamp, has_smooth)
    if valid % 2 != 0:
        tail_source = from_tensor(
            source,
            dtypes.bfloat16,
            make_layout((FRAGMENT_ROWS, TILE_N)),
            offset=(valid - 1) * TILE_N * BF16_BYTES,
        )
        tail_packets = from_tensor(
            packets,
            dtypes.uint32,
            make_layout((FRAGMENT_ROWS, PAIR_PACKET_WORDS)),
            offset=(valid - 1) * PAIR_PACKET_BYTES,
        )
        quantize_n_tile_wide(
            tail_source, factor, tail_packets, dtypes.int64(1), quant, clamp, has_smooth
        )
    mem_copy(
        from_tensor(
            mid_q,
            dtypes.uint8,
            make_layout((valid, PAIR_WIDTH), stride=(ROUTED_HIDDEN, 1)),
            offset=(block * BASE_M + first) * ROUTED_HIDDEN + n_tile * PAIR_WIDTH,
        ),
        from_tensor(
            packets,
            dtypes.uint8,
            make_layout((valid, PAIR_WIDTH), stride=(PAIR_PACKET_BYTES, 1)),
        ),
        options=copy_options(l2_cache_ctl=CACHE_WRITE),
    )
    mem_copy(
        from_tensor(
            mid_sf,
            dtypes.uint8,
            make_layout((valid, PAIR_SCALES), stride=(ROUTED_SCALES, 1)),
            offset=(block * BASE_M + first) * ROUTED_SCALES + n_tile * PAIR_SCALES,
        ),
        from_tensor(
            packets,
            dtypes.uint8,
            make_layout((valid, PAIR_SCALES), stride=(PAIR_PACKET_BYTES, 1)),
            offset=PAIR_SCALE_OFFSET,
        ),
        options=copy_options(l2_cache_ctl=CACHE_WRITE),
    )


@jit
def advance_mixed_epilogue(
    control,
    core,
    sequence,
    epoch,
    epilogue,
    expert_gu,
    mid_q,
    mid_sf,
    smooth,
    quant: Constexpr[QuantConfig],
    clamp: Constexpr[float],
    has_smooth: Constexpr[bool],
    cube_cores: Constexpr[int],
):
    if sequence_reached(
        scalar.load_bypass(issued_row(control, core).ptr(0)), epoch, sequence + 1
    ):
        descriptor = descriptor_row(control, core, sequence)
        code = dtypes.int64(
            scalar.load_bypass(descriptor.ptr(0)) % DESCRIPTOR_SEQUENCE_STRIDE
        )
        layer = dtypes.int64(1)
        task = code
        if code >= DESCRIPTOR_LAYER_STRIDE:
            layer = dtypes.int64(2)
            task = code - DESCRIPTOR_LAYER_STRIDE
        nt = dtypes.int64(GATE_UP_TILES)
        if layer == 2:
            nt = dtypes.int64(DOWN_TILES)
        block = task // nt
        n_tile = task % nt
        valid = dtypes.int64(read_word(control_address(control, POOL_VALID + block)))
        if layer == 2:
            wait_g2_fix_completion(task, cube_cores)
        elif valid <= FRAGMENT_ROWS:
            source = epilogue.next_read()
            expert = dtypes.int64(
                read_word(control_address(control, POOL_EXPERT + block))
            )
            factor = from_tensor(
                smooth,
                dtypes.float32,
                make_layout((PAIR_WIDTH,)),
                offset=(expert * INTERMEDIATE + n_tile * PAIR_WIDTH) * UINT32_BYTES,
            )
            activate_n_tile(
                source,
                factor,
                mid_q,
                mid_sf,
                block,
                n_tile,
                dtypes.int64(0),
                valid,
                quant,
                clamp,
                has_smooth,
            )
        else:
            expert = dtypes.int64(
                read_word(control_address(control, POOL_EXPERT + block))
            )
            factor = from_tensor(
                smooth,
                dtypes.float32,
                make_layout((PAIR_WIDTH,)),
                offset=(expert * INTERMEDIATE + n_tile * PAIR_WIDTH) * UINT32_BYTES,
            )
            scalar_to_dma()
            temporary = Buffer(
                MemLoc.UB, dtypes.bfloat16, make_layout((FRAGMENT_ROWS, TILE_N))
            )
            for first in range(0, valid, FRAGMENT_ROWS):
                rows = valid - first
                if rows > FRAGMENT_ROWS:
                    rows = dtypes.int64(FRAGMENT_ROWS)
                mem_copy(
                    from_tensor(
                        temporary, dtypes.bfloat16, make_layout((rows, TILE_N))
                    ),
                    from_tensor(
                        expert_gu,
                        dtypes.bfloat16,
                        make_layout((rows, TILE_N), stride=(2 * INTERMEDIATE, 1)),
                        offset=(
                            (block * BASE_M + first) * (2 * INTERMEDIATE)
                            + n_tile * TILE_N
                        )
                        * BF16_BYTES,
                    ),
                )
                activate_n_tile(
                    temporary,
                    factor,
                    mid_q,
                    mid_sf,
                    block,
                    n_tile,
                    first,
                    rows,
                    quant,
                    clamp,
                    has_smooth,
                )
        if layer == 1:
            dma_out_to_scalar()
            scalar.data_barrier(scope="gm")
            scalar.vec_store_bypass(
                control.ptr(ACT_PROGRESS_BASE + block * ACT_PROGRESS_STRIDE),
                dtypes.int32(1),
                atomic_add=True,
            )
        else:
            scalar.data_barrier(scope="gm")
            scalar.vec_store_bypass(
                control.ptr(G2_DONE + block * DOWN_TILES * CACHE_LINE_WORDS + 1),
                dtypes.int32(1),
                atomic_add=True,
            )
        if layer == 2:
            release_g2_fix_credit(task, cube_cores)
        sequence += 1
    return sequence


class RoutedExpert:
    @jit
    def _customer_streamed_tile(
        self,
        a,
        sa,
        b,
        sb,
        output,
        m_tile,
        n_tile,
        k: Constexpr[int],
        la,
        lb,
        lsa,
        lsb,
        l0a,
        l0b,
        l0c,
        tm: Constexpr[int],
    ):
        self._check_scale_cache_capacity(tm, k)
        accum = from_tensor(l0c.next_write(), dtypes.float32, make_layout((tm, TILE_N)))
        sa_full = from_tensor(
            lsa.next_write(),
            dtypes.float8_e8m0,
            make_layout((k // MX_GROUP_ELEMENTS, tm)),
            data_format="nz",
        )
        sb_full = from_tensor(
            lsb.next_write(),
            dtypes.float8_e8m0,
            make_layout((k // MX_GROUP_ELEMENTS, TILE_N)),
            data_format="nz",
        )
        sa_tile = tile_slice(sa, (tm, k // MX_GROUP_ELEMENTS), (m_tile, 0))
        mem_copy(
            sa_full.permute(1, 0)[: sa_tile.shape[0], None],
            sa_tile,
            options=copy_options(l2_cache_ctl=CACHE_READ),
        )
        self._load_weight_scales(
            sb, sb_full, n_tile, k, 0, k // (MX_GROUP_ELEMENTS * SCALE_PAIR)
        )
        for kt in range(k // TILE_K):
            a_tile = tile_slice(a, (tm, TILE_K), (m_tile, kt))
            aw = from_tensor(
                la.next_write(), dtypes.float8_e4m3fn, make_layout((tm, TILE_K))
            )
            mem_copy(
                aw[: a_tile.shape[0], None],
                a_tile,
                options=copy_options(l2_cache_ctl=CACHE_READ),
            )
            bw = from_tensor(
                lb.next_read(),
                dtypes.float8_e4m3fn,
                make_layout((TILE_N, TILE_K)),
                data_format="nz",
            )
            for ks in range(K_PARTS):
                aa = from_tensor(
                    l0a.next_write(), dtypes.float8_e4m3fn, make_layout((tm, MAD_K))
                )
                bb = from_tensor(
                    l0b.next_write(), dtypes.float8_e4m3fn, make_layout((TILE_N, MAD_K))
                )
                mem_copy(
                    aa,
                    tile_slice(aw, (tm, MAD_K), (0, ks)),
                    options=copy_options(
                        mx_scale=tile_slice(
                            sa_full.permute(1, 0),
                            (tm, MAD_K // MX_GROUP_ELEMENTS),
                            (0, kt * K_PARTS + ks),
                        )
                    ),
                )
                mem_copy(
                    bb,
                    tile_slice(bw, (TILE_N, MAD_K), (0, ks)),
                    options=copy_options(
                        mx_scale=tile_slice(
                            sb_full,
                            (MAD_K // MX_GROUP_ELEMENTS, TILE_N),
                            (kt * K_PARTS + ks, 0),
                        )
                    ),
                )
                accum = matmul(
                    accum,
                    aa,
                    bb,
                    init=kt * K_PARTS + ks == 0,
                    mx_mode=True,
                    unit_flag=dtypes.int32(UNIT_ACCUMULATE)
                    + dtypes.int32(kt * K_PARTS + ks == k // MAD_K - 1),
                )
        destination = tile_slice(output, (tm, TILE_N), (m_tile, n_tile))
        mem_copy(
            destination,
            accum[: destination.shape[0], : destination.shape[1]],
            options=copy_options(unit_flag=UNIT_FINAL, l2_cache_ctl=CACHE_WRITE),
        )

    @jit
    def _customer_full_a_tile(
        self,
        a,
        sa,
        b,
        sb,
        output,
        n_tile,
        k: Constexpr[int],
        la,
        lb,
        lsa,
        lsb,
        l0a,
        l0b,
        l0c,
        direct_ub: Constexpr[bool],
        valid_rows,
    ):
        self._check_scale_cache_capacity(FRAGMENT_ROWS, k)
        accum = from_tensor(
            l0c.next_write(), dtypes.float32, make_layout((FRAGMENT_ROWS, TILE_N))
        )
        aw = from_tensor(
            la.next_write(), dtypes.float8_e4m3fn, make_layout((FRAGMENT_ROWS, k))
        )
        af = from_tensor(
            lsa.next_write(),
            dtypes.float8_e8m0,
            make_layout((k // MX_GROUP_ELEMENTS, FRAGMENT_ROWS)),
            data_format="nz",
        )
        bf = from_tensor(
            lsb.next_write(),
            dtypes.float8_e8m0,
            make_layout((k // MX_GROUP_ELEMENTS, TILE_N)),
            data_format="nz",
        )
        mem_copy(
            aw[:valid_rows, None],
            a[:valid_rows, None],
            options=copy_options(l2_cache_ctl=CACHE_READ),
        )
        mem_copy(
            af.permute(1, 0)[:valid_rows, None],
            sa[:valid_rows, None],
            options=copy_options(l2_cache_ctl=CACHE_READ),
        )
        self._load_weight_scales(
            sb, bf, n_tile, k, 0, k // (MX_GROUP_ELEMENTS * SCALE_PAIR)
        )
        if const_expr(not direct_ub):
            a_resident = from_tensor(
                l0a.next_write(), dtypes.float8_e4m3fn, make_layout((FRAGMENT_ROWS, k))
            )
            for ak in range_constexpr(k // MAD_K):
                a_chunk = from_tensor(
                    a_resident,
                    dtypes.float8_e4m3fn,
                    make_layout((FRAGMENT_ROWS, MAD_K)),
                    offset=ak * FRAGMENT_ROWS * MAD_K,
                )
                mem_copy(
                    a_chunk,
                    tile_slice(aw, (FRAGMENT_ROWS, MAD_K), (0, ak)),
                    options=copy_options(
                        mx_scale=tile_slice(
                            af.permute(1, 0),
                            (FRAGMENT_ROWS, MAD_K // MX_GROUP_ELEMENTS),
                            (0, ak),
                        )
                    ),
                )
        for kt in dsl_range(k // TILE_K, unroll=K_CHUNKS):
            bw = from_tensor(
                lb.next_read(),
                dtypes.float8_e4m3fn,
                make_layout((TILE_N, TILE_K)),
                data_format="nz",
            )
            for ks in dsl_range(K_PARTS, unroll=K_PARTS):
                if const_expr(not direct_ub):
                    aa = from_tensor(
                        a_resident,
                        dtypes.float8_e4m3fn,
                        make_layout((FRAGMENT_ROWS, MAD_K)),
                        offset=(kt * K_PARTS + ks) * FRAGMENT_ROWS * MAD_K,
                    )
                else:
                    aa = from_tensor(
                        l0a.next_write(),
                        dtypes.float8_e4m3fn,
                        make_layout((FRAGMENT_ROWS, MAD_K)),
                    )
                bb = from_tensor(
                    l0b.next_write(), dtypes.float8_e4m3fn, make_layout((TILE_N, MAD_K))
                )
                if direct_ub:
                    mem_copy(
                        aa,
                        tile_slice(aw, (FRAGMENT_ROWS, MAD_K), (0, kt * K_PARTS + ks)),
                        options=copy_options(
                            mx_scale=tile_slice(
                                af.permute(1, 0),
                                (FRAGMENT_ROWS, MAD_K // MX_GROUP_ELEMENTS),
                                (0, kt * K_PARTS + ks),
                            )
                        ),
                    )
                mem_copy(
                    bb,
                    tile_slice(bw, (TILE_N, MAD_K), (0, ks)),
                    options=copy_options(
                        mx_scale=tile_slice(
                            bf,
                            (MAD_K // MX_GROUP_ELEMENTS, TILE_N),
                            (kt * K_PARTS + ks, 0),
                        )
                    ),
                )
                accum = matmul(
                    accum,
                    aa,
                    bb,
                    init=kt * K_PARTS + ks == 0,
                    mx_mode=True,
                    unit_flag=dtypes.int32(UNIT_ACCUMULATE)
                    + dtypes.int32(kt * K_PARTS + ks == k // MAD_K - 1),
                )
        if direct_ub:
            mem_copy(
                output.next_write(),
                accum,
                options=copy_options(dst_subblock=COMM_SUBBLOCK, unit_flag=UNIT_FINAL),
            )
        else:
            dst = tile_slice(output, (FRAGMENT_ROWS, TILE_N), (0, n_tile))
            mem_copy(
                dst[:valid_rows, None],
                accum[:valid_rows, None],
                options=copy_options(unit_flag=UNIT_FINAL, l2_cache_ctl=CACHE_WRITE),
            )

    @jit
    def _routed_streamed_tile(
        self,
        a,
        sa,
        b,
        sb,
        out,
        control,
        task,
        layer: Constexpr[int],
        epoch,
        la,
        lb,
        lsa,
        lsb,
        l0a,
        l0b,
        l0c,
        epilogue,
    ):
        nt = GATE_UP_TILES if layer == 1 else DOWN_TILES
        block = task // nt
        n_tile = task % nt
        expert = dtypes.int64(scalar.load_bypass(control.ptr(POOL_EXPERT + block)))
        valid = dtypes.int64(scalar.load_bypass(control.ptr(POOL_VALID + block)))
        if layer == 1:
            cube_wait(
                control,
                DISPATCHED + block * CACHE_LINE_WORDS + 1,
                dtypes.int64(DISPATCH_PREFETCH_GROUPS),
                True,
            )
        else:
            cube_wait(
                control,
                ACT_PROGRESS_BASE + block * ACT_PROGRESS_STRIDE,
                dtypes.int64(GATE_UP_TILES),
                True,
            )
            acquire_g2_fix_credit(task, self.cube_cores)
        input_block = block
        if layer == 1:
            begin = dtypes.int64(scalar.load_bypass(control.ptr(POOL_BEGIN + block)))
            if begin < 0:
                input_block = -begin - 1
        aa = from_tensor(
            a,
            dtypes.float8_e4m3fn,
            make_layout((valid, ROUTED_HIDDEN)),
            offset=input_block * BASE_M * ROUTED_HIDDEN,
        )
        ass = from_tensor(
            sa,
            dtypes.uint8,
            make_layout((valid, ROUTED_SCALES)),
            offset=input_block * BASE_M * ROUTED_SCALES,
        )
        bb = from_tensor(
            b, dtypes.float8_e4m3fn, make_layout((nt * TILE_N, ROUTED_HIDDEN)), offset=0
        )
        bss = from_tensor(
            sb,
            dtypes.uint8,
            make_layout((nt * TILE_N, ROUTED_SCALES)),
            offset=expert * nt * TILE_N * ROUTED_SCALES,
        )
        dest = from_tensor(
            out,
            dtypes.bfloat16,
            make_layout((BASE_M, nt * TILE_N)),
            offset=block * BASE_M * nt * TILE_N * BF16_BYTES,
        )
        if layer == 1:
            if block < TOKEN_COUNT // FRAGMENT_ROWS and n_tile == 0:
                scalar.cube_store_bypass(
                    control.ptr(PREFETCH_GMM1_STARTED), dtypes.int32(epoch)
                )
        if valid <= FRAGMENT_ROWS:
            if layer == 1:
                self._customer_full_a_tile(
                    aa,
                    ass,
                    bb,
                    bss,
                    epilogue,
                    n_tile,
                    ROUTED_HIDDEN,
                    la,
                    lb,
                    lsa,
                    lsb,
                    l0a,
                    l0b,
                    l0c,
                    True,
                    valid,
                )
            else:
                self._customer_full_a_tile(
                    aa,
                    ass,
                    bb,
                    bss,
                    dest,
                    n_tile,
                    ROUTED_HIDDEN,
                    la,
                    lb,
                    lsa,
                    lsb,
                    l0a,
                    l0b,
                    l0c,
                    False,
                    valid,
                )
        elif valid <= 2 * FRAGMENT_ROWS:
            self._customer_streamed_tile(
                aa,
                ass,
                bb,
                bss,
                dest,
                0,
                n_tile,
                ROUTED_HIDDEN,
                la,
                lb,
                lsa,
                lsb,
                l0a,
                l0b,
                l0c,
                2 * FRAGMENT_ROWS,
            )
        elif valid <= COMPUTE_ROWS:
            self._customer_streamed_tile(
                aa,
                ass,
                bb,
                bss,
                dest,
                0,
                n_tile,
                ROUTED_HIDDEN,
                la,
                lb,
                lsa,
                lsb,
                l0a,
                l0b,
                l0c,
                COMPUTE_ROWS,
            )
        else:
            for mt in range((valid + COMPUTE_ROWS - 1) // COMPUTE_ROWS):
                self._customer_streamed_tile(
                    aa,
                    ass,
                    bb,
                    bss,
                    dest,
                    mt,
                    n_tile,
                    ROUTED_HIDDEN,
                    la,
                    lb,
                    lsa,
                    lsb,
                    l0a,
                    l0b,
                    l0c,
                    COMPUTE_ROWS,
                )
        if layer == 1:
            if valid > FRAGMENT_ROWS:
                cube_ready(control, G1_DONE + task * CACHE_LINE_WORDS, epoch)
        else:
            issue_g2_fix_completion(
                control, dtypes.int64(get_block_idx()), task, epoch, self.cube_cores
            )

    @jit
    def _expand_customer_fp4_select(self, source, output):
        with vf(mode="simd"):
            mask = reg.full_mask(elem_bits=BYTE_BITS)
            alternating = reg.vreinterpret_lanes(
                reg.vdups(dtypes.uint16(1), dtype=dtypes.uint16), dtypes.uint8
            )
            low_byte = reg.veqs(alternating, dtypes.uint8(1), mask=mask)
            keep = reg.vdups(dtypes.int8(FP4_PAYLOAD_MASK), dtype=dtypes.int8)
            for index in dsl_range(
                EXPANDED_WEIGHT_CHUNK // DECODE_LANES, unroll=DECODE_UNROLL
            ):
                pair = reg.vload_upsample(source, DECODE_LANES // 2, post_update=True)
                shifted = reg.vshl(pair, FP4_NIBBLE_BITS, mask=mask)
                aligned = reg.vselect(shifted, pair, cond_mask=low_byte)
                value = reg.vbitwise_and(
                    reg.vshr(aligned, 2, mask=mask), keep, mask=mask
                )
                reg.vstore(
                    output,
                    DECODE_LANES,
                    reg.vreinterpret(value, dtypes.uint8),
                    mask,
                    post_update=True,
                )

    @jit
    def _stream_weight_tile(
        self, packed, control, task, layer: Constexpr[int], stream_b, raw, expanded
    ):
        nt = GATE_UP_TILES if layer == 1 else DOWN_TILES
        block = task // nt
        n_tile = task % nt
        expert = dtypes.int64(read_word(control_address(control, POOL_EXPERT + block)))
        valid = dtypes.int64(read_word(control_address(control, POOL_VALID + block)))
        expert_tile = expert * nt
        for mt in range((valid + COMPUTE_ROWS - 1) // COMPUTE_ROWS):
            for kt in dsl_range(K_CHUNKS, unroll=K_CHUNKS):
                contiguous = from_tensor(
                    packed,
                    dtypes.int8,
                    make_layout((PACKED_WEIGHT_CHUNK,)),
                    offset=(expert_tile + n_tile) * PACKED_WEIGHT_TILE
                    + kt * PACKED_WEIGHT_CHUNK,
                )
                mem_copy(
                    from_tensor(
                        raw.next_write(),
                        dtypes.int8,
                        make_layout((PACKED_WEIGHT_CHUNK,)),
                    ),
                    contiguous,
                    options=copy_options(l2_cache_ctl=CACHE_NOTALLOC_KEEP),
                )
                self._expand_customer_fp4_select(raw.next_read(), expanded.next_write())
                ev = from_tensor(
                    expanded.next_read(),
                    dtypes.uint8,
                    make_layout((TILE_N, TILE_K)),
                    data_format="nz",
                )
                mem_copy(stream_b.next_write(), ev)

    @jit
    def _ready_weight_activation_service(
        self, ew1, ew2, control, core, epoch, stream_b
    ):
        saved = get_ctrl()
        set_ctrl(saved & ~FP4_CTRL_CLEAR_MASK)
        raw = RingBuffer(
            MemLoc.UB, dtypes.int8, make_layout((PACKED_WEIGHT_CHUNK,)), depth=2
        )
        expanded = RingBuffer(
            MemLoc.UB, dtypes.uint8, make_layout((EXPANDED_WEIGHT_CHUNK,)), depth=2
        )
        wait_word(control_address(control, META_READY), epoch)
        blocks = dtypes.int64(read_word(control_address(control, POOL_COUNT)))
        task_core = (core + TASK_CORE_ROTATION) % self.cube_cores
        g1_base = dtypes.int64(0)
        g2_base = dtypes.int64(0)
        sequence = dtypes.int64(0)
        g2_retire = task_core
        gate_up_tasks = blocks * GATE_UP_TILES
        down_tasks = blocks * DOWN_TILES
        while g1_base < gate_up_tasks or g2_base < down_tasks:
            if g2_retire < down_tasks:
                g2_retire = advance_weight_g2_completion(
                    control, core, g2_retire, epoch, self.cube_cores
                )
            first = dtypes.int32(g2_base >= down_tasks)
            if g2_base < down_tasks and g1_base < gate_up_tasks:
                next_end = g2_base + self.cube_cores
                if next_end > down_tasks:
                    next_end = down_tasks
                required = ((next_end + DOWN_TILES - 1) // DOWN_TILES) * GATE_UP_TILES
                first = dtypes.int32(g1_base < required + self.cube_cores)
            if first != 0:
                task = g1_base + task_core
                if g1_base + self.cube_cores > gate_up_tasks:
                    task = g1_base + (task_core + TAIL_G1_ROTATION) % self.cube_cores
                g1_base += self.cube_cores
                if task < gate_up_tasks:
                    publish_descriptor(control, core, sequence, epoch, task, 1)
                    self._stream_weight_tile(
                        ew1, control, task, 1, stream_b, raw, expanded
                    )
                    sequence += 1
            else:
                task = g2_base + task_core
                g2_base += self.cube_cores
                if task < down_tasks:
                    publish_descriptor(control, core, sequence, epoch, task, 2)
                    self._stream_weight_tile(
                        ew2, control, task, 2, stream_b, raw, expanded
                    )
                    sequence += 1
        while g2_retire < down_tasks:
            g2_retire = advance_weight_g2_completion(
                control, core, g2_retire, epoch, self.cube_cores
            )
        dma_out_to_scalar()
        set_ctrl(saved)
