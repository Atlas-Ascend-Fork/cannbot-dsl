# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


"""Shared-expert G1/G2 compute and activation stage."""

from cannbotdsl import range as dsl_range
from cannbotdsl import (
    vec_sync_pipe,
    Buffer,
    Constexpr,
    MemLoc,
    PIPE,
    copy_options,
    cube_sync_pipe,
    dtypes,
    jit,
    mem_copy,
)
from cannbotdsl.ops.cube import set_mmad_direction
from cannbotdsl.ops.matmul import matmul
from cannbotdsl.ring_buffer import RingBuffer
from cannbotdsl.tensor import (
    from_tensor,
    make_layout,
    tile_slice,
)

from .layout import (
    UINT32_BYTES,
    TOKEN_TRAILER_HEADER_BYTES,
    SCALE_SCRATCH_STRIDE_WORDS,
    DMA_ALIGNMENT_BYTES,
    BF16_BYTES,
    COMPUTE_ROWS,
    MX_GROUP_ELEMENTS,
    ROUTED_HIDDEN,
    ROUTED_SCALES,
    TILE_K,
    TILE_N,
    TOKEN_COUNT,
    SCALE_PAIR,
)
from .config import QuantConfig
from .vector_math import quantize_row, swiglu_row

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


ACTIVATION_BATCH_ROWS = 4


@jit
def activation_bulk_rows(
    gate_up,
    smooth,
    output_q,
    output_sf,
    begin,
    valid,
    config: Constexpr[QuantConfig],
    clamp: Constexpr[float],
):
    stride = (
        config.hidden_size
        + TOKEN_TRAILER_HEADER_BYTES
        + config.hidden_size // MX_GROUP_ELEMENTS
        + DMA_ALIGNMENT_BYTES
        - 1
    )
    stride = stride // DMA_ALIGNMENT_BYTES * DMA_ALIGNMENT_BYTES
    tile = Buffer(
        MemLoc.UB,
        dtypes.bfloat16,
        make_layout((ACTIVATION_BATCH_ROWS, 2 * config.hidden_size)),
    )
    act = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((config.hidden_size,)))
    factor = Buffer(MemLoc.UB, dtypes.float32, make_layout((1,)))
    packets = Buffer(
        MemLoc.UB,
        dtypes.uint32,
        make_layout((ACTIVATION_BATCH_ROWS, stride // UINT32_BYTES)),
    )
    scratch = Buffer(
        MemLoc.UB,
        dtypes.uint32,
        make_layout(
            (config.hidden_size // MX_GROUP_ELEMENTS * SCALE_SCRATCH_STRIDE_WORDS,)
        ),
    )
    for first in range(0, valid, ACTIVATION_BATCH_ROWS):
        chunk = valid - first
        if chunk > ACTIVATION_BATCH_ROWS:
            chunk = dtypes.int64(ACTIVATION_BATCH_ROWS)
        mem_copy(
            tile[:chunk, None],
            from_tensor(
                gate_up,
                dtypes.bfloat16,
                make_layout((chunk, 2 * config.hidden_size)),
                offset=(begin + first) * 2 * config.hidden_size * BF16_BYTES,
            ),
        )
        for row in range(chunk):
            source = from_tensor(
                tile,
                dtypes.bfloat16,
                make_layout((2 * config.hidden_size,)),
                offset=row * 2 * config.hidden_size * BF16_BYTES,
            )
            packet = from_tensor(
                packets,
                dtypes.uint32,
                make_layout((stride // UINT32_BYTES,)),
                offset=row * stride,
            )
            swiglu_row(source, act, factor, config.hidden_size, clamp, False, False)
            quantize_row(packet, act, scratch, config)
        mem_copy(
            from_tensor(
                output_q,
                dtypes.uint8,
                make_layout((chunk, config.hidden_size)),
                offset=(begin + first) * config.hidden_size,
            ),
            from_tensor(
                packets,
                dtypes.uint8,
                make_layout((chunk, config.hidden_size), stride=(stride, 1)),
            ),
        )
        mem_copy(
            from_tensor(
                output_sf,
                dtypes.uint8,
                make_layout((chunk, config.hidden_size // MX_GROUP_ELEMENTS)),
                offset=(begin + first) * (config.hidden_size // MX_GROUP_ELEMENTS),
            ),
            from_tensor(
                packets,
                dtypes.uint8,
                make_layout(
                    (chunk, config.hidden_size // MX_GROUP_ELEMENTS), stride=(stride, 1)
                ),
                offset=config.hidden_size + TOKEN_TRAILER_HEADER_BYTES,
            ),
        )


@jit
def publish_activation_dma(control, index, epoch_buffer):
    vec_sync_pipe(PIPE.MTE3)
    mem_copy(
        from_tensor(
            control, dtypes.int32, make_layout((1,)), offset=index * UINT32_BYTES
        ),
        from_tensor(epoch_buffer, dtypes.int32, make_layout((1,))),
    )


class SharedExpert:
    @jit
    def _load_shared_stage(
        self, a, sa, b, sb, n_tile, k: Constexpr[int], kt, la, lb, lsa, lsb
    ):
        aw = la.next_write()
        bw = lb.next_write()
        asf = lsa.next_write()
        bsf = lsb.next_write()
        mem_copy(
            aw[:TOKEN_COUNT, None],
            tile_slice(a, (TOKEN_COUNT, SHARED_K), (0, kt)),
            options=copy_options(l2_cache_ctl=CACHE_READ),
        )
        mem_copy(
            from_tensor(
                bw, dtypes.uint8, make_layout((TILE_N * SHARED_K,)), data_format="nd"
            ),
            from_tensor(
                b,
                dtypes.uint8,
                make_layout((TILE_N * SHARED_K,)),
                offset=n_tile * TILE_N * k + kt * TILE_N * SHARED_K,
            ),
            options=copy_options(l2_cache_ctl=CACHE_NOTALLOC_KEEP),
        )
        mem_copy(
            asf.permute(1, 0)[:TOKEN_COUNT, None],
            tile_slice(sa, (TOKEN_COUNT, SHARED_K // MX_GROUP_ELEMENTS), (0, kt)),
            options=copy_options(l2_cache_ctl=CACHE_READ),
        )
        pairs_per_stage = SHARED_K // (MX_GROUP_ELEMENTS * SCALE_PAIR)
        self._load_weight_scales(
            sb, bsf, n_tile, k, kt * pairs_per_stage, pairs_per_stage
        )

    @jit
    def _shared_dense_tile(self, a, sa, b, sb, output, n_tile, k: Constexpr[int]):
        set_mmad_direction("n")
        la = RingBuffer(
            MemLoc.L1,
            dtypes.float8_e4m3fn,
            make_layout((TOKEN_COUNT, SHARED_K)),
            depth=2,
        )
        lb = RingBuffer(
            MemLoc.L1,
            dtypes.float8_e4m3fn,
            make_layout((TILE_N, SHARED_K)),
            depth=2,
            data_format="nz",
        )
        lsa = RingBuffer(
            MemLoc.L1,
            dtypes.float8_e8m0,
            make_layout((SHARED_K // MX_GROUP_ELEMENTS, TOKEN_COUNT)),
            depth=2,
            data_format="nz",
        )
        lsb = RingBuffer(
            MemLoc.L1,
            dtypes.float8_e8m0,
            make_layout((SHARED_K // MX_GROUP_ELEMENTS, TILE_N)),
            depth=2,
        )
        l0a = RingBuffer(
            MemLoc.L0A,
            dtypes.float8_e4m3fn,
            make_layout((TOKEN_COUNT, TILE_K)),
            depth=1,
        )
        l0b = RingBuffer(
            MemLoc.L0B, dtypes.float8_e4m3fn, make_layout((TILE_N, TILE_K)), depth=1
        )
        l0c = RingBuffer(
            MemLoc.L0C, dtypes.float32, make_layout((TOKEN_COUNT, TILE_N)), depth=1
        )
        accum = l0c.next_write()
        self._load_shared_stage(a, sa, b, sb, n_tile, k, 0, la, lb, lsa, lsb)
        for kt in dsl_range(k // SHARED_K, unroll=k // SHARED_K):
            if kt + 1 < k // SHARED_K:
                self._load_shared_stage(
                    a, sa, b, sb, n_tile, k, kt + 1, la, lb, lsa, lsb
                )
            aw = la.next_read()
            bw = lb.next_read()
            asf = lsa.next_read()
            bsf = lsb.next_read()
            for ks in dsl_range(2, unroll=2):
                aa = l0a.next_write()
                bb = l0b.next_write()
                mem_copy(
                    aa,
                    tile_slice(aw, (TOKEN_COUNT, TILE_K), (0, ks)),
                    options=copy_options(
                        mx_scale=tile_slice(
                            asf.permute(1, 0),
                            (TOKEN_COUNT, TILE_K // MX_GROUP_ELEMENTS),
                            (0, ks),
                        )
                    ),
                )
                mem_copy(
                    bb,
                    tile_slice(bw, (TILE_N, TILE_K), (0, ks)),
                    options=copy_options(
                        mx_scale=tile_slice(
                            bsf, (TILE_K // MX_GROUP_ELEMENTS, TILE_N), (ks, 0)
                        )
                    ),
                )
                accum = matmul(
                    accum,
                    aa,
                    bb,
                    init=kt * 2 + ks == 0,
                    mx_mode=True,
                    unit_flag=dtypes.int32(UNIT_FINAL)
                    * dtypes.int32(kt * 2 + ks == k // TILE_K - 1),
                )
        destination = tile_slice(output, (TOKEN_COUNT, TILE_N), (0, n_tile))
        mem_copy(
            destination,
            accum[:TOKEN_COUNT, None],
            options=copy_options(unit_flag=UNIT_FINAL, l2_cache_ctl=CACHE_WRITE),
        )
        cube_sync_pipe(PIPE.ALL)
