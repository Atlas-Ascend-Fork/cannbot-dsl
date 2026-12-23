# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# fmt: off

"""Mega MLA output projection, MX quantization and in-place inverse RoPE.

This module owns the fused kernel's tiling, buffers and producer/consumer
protocol. It does not import or change the standalone attn_epilogue operator.
"""

from dataclasses import dataclass
from functools import lru_cache
from math import gcd
import cannbotdsl as dsl
from cannbotdsl import dtypes, make_layout
from cannbotdsl.buffer import Buffer
from cannbotdsl.lang.constexpr import const_expr
from cannbotdsl.lang.control_flow import range as dsl_range
from cannbotdsl.lang.jit import jit
from cannbotdsl.lang.vf import vf
from cannbotdsl.ops import reg
from cannbotdsl.ops.arch import get_block_idx, get_subblock_id
from cannbotdsl.ops.memcpy import mem_copy, copy_options
from cannbotdsl.ops.sync import (
    PIPE,
    cube_sync_all,
    vec_sync_block_arrive,
    vec_sync_block_wait,
    cube_sync_block_wait,
)
from cannbotdsl.tensor import MemLoc, tile_slice

if __package__:
    from .mxfp8_matmul import (
        MxMatmulTile,
        MxOperands,
        TileIndex,
        matrix_view,
        scale_view,
        _ring_buffer,
        make_mx_channels,
    )
    from .mx_quantization import QuantBuffers, _quant_row, store_bf16_rn
else:
    from mxfp8_matmul import (
        MxMatmulTile,
        MxOperands,
        TileIndex,
        matrix_view,
        scale_view,
        _ring_buffer,
        make_mx_channels,
    )
    from mx_quantization import QuantBuffers, _quant_row, store_bf16_rn

NG = 8

F = 4096

O_LORA = 1024

DIM = 5120

BASE_K = 128

HEAD_DIM = 512

ROPE_DIM = 64

NOPE_DIM = HEAD_DIM - ROPE_DIM

QUANT_GROUP = 32

MX_DIVISOR = 64

FP8 = dtypes.float8_e4m3fn

E8M0 = dtypes.float8_e8m0

_MEMORY_BYTES = {
    name: int(dsl.get_mem_size(name))
    for name in ("l1", "l0a", "l0b", "l0c", "ub")
}

L1_BYTES, L0A_BYTES, L0B_BYTES, L0C_BYTES, UB_BYTES = (
    int(_MEMORY_BYTES[name])
    for name in ("l1", "l0a", "l0b", "l0c", "ub")
)
if min(_MEMORY_BYTES.values()) <= 0:
    raise RuntimeError("DSL must report positive on-chip memory capacities")


def _buffer(location, shape, dtype):
    """Allocate bounded vector scratch using the DSL 0.8.3 layout interface."""
    return Buffer(location, dtype, make_layout(shape))


@dataclass(frozen=True)
class ProjectionShape:
    """Logical sequence, group and projection dimensions."""

    t: int
    ng: int
    first_nz: bool = False
    second_nz: bool = False


@dataclass(frozen=True)
class ProjectionTiles:
    """Shared M tile and the N tile of each projection."""

    rows: int
    first_n: int
    second_n: int


@dataclass(frozen=True)
class QuantOutput:
    """Quantized bytes and their per-group scales."""

    data: object
    scales: object


@dataclass(frozen=True)
class TileExtent:
    """Logical output origin and the valid tile extent."""

    row: object
    col: object
    rows: object
    cols: object


@dataclass(frozen=True)
class MatmulShape:
    """Grouped matrix dimensions including the padded input row extent."""

    groups: object
    n: object
    k: object
    m: object


def _quant_padded_count(count):
    """Round to a whole unmasked FP8 interleaved store."""
    return (count + 511) // 512 * 512


def _quant_tile_plan(base_m, base_n, reserved_ub, receive_depth):
    """Bound live FP32 receive slots and reusable quantization scratch in UB."""
    choices = []
    row_alignment = 256 // gcd(base_n, 256)
    row_limit = (base_m // 2 + row_alignment - 1) // row_alignment * row_alignment
    for rows in range(1, row_limit + 1):
        count = rows * base_n
        if count % 256:
            continue
        chunks = (base_m // 2 + rows - 1) // rows
        padded = chunks * rows
        # Per 32 elements, BF16 input, reciprocals and scales use 64+4+1 bytes.
        # Cover the padded FP8 output and both half-sized inputs. Retain the
        # previous three-byte budget per element to keep large tiles unchanged.
        fp8_bytes = max(3 * count, 2 * _quant_padded_count(count))
        ub_bytes = (
            reserved_ub
            + 4 * padded * base_n * receive_depth
            + count * 69 // 32
            + fp8_bytes
            + rows * 32
            + 512
        )
        if ub_bytes <= UB_BYTES:
            choices.append((chunks, padded - base_m // 2, -rows))
    if not choices:
        raise ValueError("no quant chunk fits UB")
    chunks, _, negative_rows = min(choices)
    return (chunks, -negative_rows)


class QuantTile:
    """Quantize a full Cube tile using bounded Vec temporary storage."""

    def __init__(self, base_m, base_n, reserved_ub=65536, receive_depth=1):
        """Fit a full Fixpipe receive tile and reusable quantization chunks within UB."""
        self.rows = int(base_m) // 2
        self.cols = int(base_n)
        self.receive_depth = int(receive_depth)
        self.chunks, self.chunk_rows = _quant_tile_plan(
            base_m, base_n, reserved_ub, self.receive_depth
        )
        self.padded_rows = self.chunks * self.chunk_rows
        self.count = self.chunk_rows * self.cols
        count = self.count
        padded_count = _quant_padded_count(count)
        self.x = _ring_buffer(
            MemLoc.UB,
            (self.padded_rows, self.cols),
            dtypes.float32,
            depth=self.receive_depth,
        )
        self.bf = _buffer(MemLoc.UB, (1, count), dtypes.bfloat16)
        self.q = _buffer(MemLoc.UB, (1, padded_count), dtypes.uint8)
        self.s = _buffer(MemLoc.UB, (1, count // 32 + 256), dtypes.uint8)
        self.spad = _buffer(MemLoc.UB, (self.chunk_rows, 32), dtypes.uint8)
        self.recip = _buffer(MemLoc.UB, (count // 16,), dtypes.uint16)
        self.qz = _buffer(MemLoc.UB, (padded_count // 2,), dtypes.uint8)
        self.qo = _buffer(MemLoc.UB, (padded_count // 2,), dtypes.uint8)

    @jit
    def run(self, accumulator, output, tile):
        """Receive half of an MM1 tile per AIV and quantize only its active rows."""
        actual_m = tile.rows
        if const_expr(self.padded_rows == self.rows):
            mem_copy(
                self.x.next_write(),
                accumulator.partition(dim=0),
                options=copy_options(unit_flag=3),
            )
        else:
            mem_copy(
                matrix_view(self.x.next_write(), 0, self.rows, 0, self.cols),
                accumulator.partition(dim=0),
                options=copy_options(unit_flag=3),
            )
        src = self.x.next_read()
        valid_rows = max(0, min(self.rows, actual_m - get_subblock_id() * self.rows))
        if const_expr(self.chunks == 1):
            self._chunk(src, output, tile, 0, valid_rows)
        else:
            for rb in dsl_range(0, max(valid_rows, 1), self.chunk_rows):
                valid = max(0, min(self.chunk_rows, valid_rows - rb))
                self._chunk(src, output, tile, rb, valid)

    @jit
    def _chunk(self, src, output, tile, rb, valid):
        """Round FP32 to BF16, quantize, and store valid FP8 payload/scale byte pairs."""
        gm_q, gm_s = (output.data, output.scales)
        row, col = (tile.row, tile.col)
        actual_n = tile.cols
        active_count = (max(valid, 1) * self.cols + 255) // 256 * 256
        with vf(mode="simd"):
            mask = reg.full_mask()
            for offset in dsl_range(0, active_count, 64):
                value = reg.vload(src, rb * self.cols + offset)
                store_bf16_rn(self.bf, offset, value, mask)
        _quant_row(
            QuantBuffers(self.bf, self.q, self.s, self.recip, self.qz, self.qo),
            active_count,
        )
        with vf(mode="simd"):
            smask, _ = reg.update_mask(self.cols // 32, elem_bits=8)
            for row_index in dsl_range(0, valid, 1):
                offset = row_index * (self.cols // 32)
                reg.vload_unalign_init(self.s, offset)
                sv = reg.vload_unalign(self.s, offset)
                reg.vstore(self.spad, row_index * 32, sv, smask)
        begin = row + get_subblock_id() * self.rows + rb
        q = self.q[0:1, 0:self.count].reshape(self.chunk_rows, self.cols)
        if valid > 0:
            mem_copy(
                matrix_view(gm_q, begin, begin + valid, col, col + actual_n),
                q[0:valid, 0:actual_n],
            )
            mem_copy(
                matrix_view(
                    gm_s, begin, begin + valid, col // 32, (col + actual_n) // 32
                ),
                matrix_view(self.spad, 0, valid, 0, actual_n // 32),
            )


def _l1_weight_width(n):
    # The shared byte slots also back FP8 NZ [K, N] views. The L1 copy
    # pads N to 64 columns, including the zeros after a 160-column tile.
    return (n + 63) // 64 * 64


def _projection_l1_bytes(m, n, k, k_l1, depth):
    payload = (m + _l1_weight_width(n)) * k_l1 * depth
    scales = (m + n) * (k // QUANT_GROUP)
    return payload + scales


def _tile_fits(base_m, base_n, k):
    """Both stages must fit the architecture buffers, independent of core count."""
    if base_m * BASE_K * 2 > L0A_BYTES or base_n * BASE_K * 2 > L0B_BYTES:
        return False
    if base_m * base_n * 4 > L0C_BYTES:
        return False
    return _projection_l1_bytes(base_m, base_n, k, BASE_K, 4) <= L1_BYTES


@lru_cache(maxsize=1024)
def tiling_for_cores(block_num, t=72, m_pad=None, ng=NG):
    """Select M/N tiles from the stream core quota and Cube buffer limits."""
    block_num, t = (int(block_num), int(t))
    if block_num <= 0 or t <= 0:
        raise ValueError("core count and T must be positive")
    aligned_t = (t + 15) // 16 * 16
    if m_pad is not None and (int(m_pad) < t or int(m_pad) % 16):
        raise ValueError("m_pad must cover T and be a multiple of 16")
    candidates = []
    if ng not in (1, 2, 8):
        raise ValueError("local groups must be 1, 2 or 8")
    k_max = max(F, ng * O_LORA)
    widths = range(32, 257, 32)
    for base_m in range(16, min(aligned_t, 256) + 1, 16):
        legal_n = [n for n in widths if _tile_fits(base_m, n, k_max)]
        if not legal_n:
            continue
        m_tiles = (t + base_m - 1) // base_m
        score, selected = (0, [])
        for groups, n_size, k, n_align, allow_tail in (
            (ng, O_LORA, F, MX_DIVISOR, False),
            (1, DIM, ng * O_LORA, QUANT_GROUP, True),
        ):
            stage = []
            for n in legal_n:
                if n % n_align or (not allow_tail and n_size % n):
                    continue
                tiles = groups * m_tiles * ((n_size + n - 1) // n)
                waves = (tiles + block_num - 1) // block_num
                cost = waves * k * (2 * base_m * n + 256 * (base_m + n))
                stage.append((cost, waves, n))
            best = min(stage)
            score += best[0]
            selected.append(best[2])
        candidates.append((score, -base_m, *selected))
    if not candidates:
        raise ValueError("no projection tile fits the configured Cube buffers")
    _, negative_m, n1, n2 = min(candidates)
    return (-negative_m, n1, n2)


def _matmul_resources(
    base_m, base_n1, base_n2, k=NG * O_LORA, k_min=None, pipeline_depth=2
):
    """Use the largest legal K window shared by the two projection stages."""
    width = max(base_n1, base_n2)
    k_min = min(F // 2, k) if k_min is None else int(k_min)
    steps = []
    step = 1
    while step * BASE_K <= k_min:
        if (
            k_min % (step * BASE_K) == 0
            and _projection_l1_bytes(base_m, width, k, BASE_K * step, pipeline_depth)
            <= L1_BYTES
        ):
            steps.append(step)
        step *= 2
    depths = [
        min(pipeline_depth, L0C_BYTES // (base_m * n * 4))
        for n in (base_n1, base_n2)
    ]
    if not steps or min(depths) < 1:
        raise ValueError("projection matmul tile exceeds Cube buffers")
    return (max(steps), depths[0], depths[1])


def _projection_depth(base_m, n1, n2, k, k_min):
    """Maximize the resident K span, preferring fewer slots on a tie."""
    candidates = []
    for depth in (2, 3, 4):
        try:
            step, _, _ = _matmul_resources(base_m, n1, n2, k, k_min, depth)
            _quant_tile_plan(base_m, n1, 0, depth if depth > 2 else 1)
        except ValueError:
            continue
        candidates.append((-depth * step, depth))
    if not candidates:
        raise ValueError("no projection pipeline fits the configured buffers")
    return min(candidates)[1]


class MlaOutputProjection:
    """Projection stages owned by the fused MLA kernel, without a standalone entry."""

    def __init__(
        self,
        shape,
        m_pad,
        block_num,
        tiling,
        *,
        pipeline_depth=None,
        balanced_n=None,
    ):
        """Choose projection tiles, legal buffers, and a quota-compatible streaming schedule."""
        self.block_num = int(block_num)
        self.shared_channels = None
        self.base_n1 = int(tiling.first_n)
        self.base_n2 = int(tiling.second_n)
        self.mm2_unit = gcd(self.base_n2, MX_DIVISOR)
        self.first_nz, self.second_nz = (shape.first_nz, shape.second_nz)
        self.split_tiles = (
            self.base_n1 != self.base_n2 or self.first_nz != self.second_nz
        )
        self.reuse_n = max(self.base_n1, self.base_n2)
        self.t = int(shape.t)
        self.ng = int(shape.ng)
        self.f = F
        self.o_lora = O_LORA
        self.dim = DIM
        self.max_k = max(self.f, self.ng * self.o_lora)
        self.m_pad = int(m_pad)
        self.m_work = (self.t + 1) // 2 * 2
        self.base_m = int(tiling.rows) if tiling.rows else self.m_pad
        self.pipeline_depth = (
            _projection_depth(
                self.base_m,
                self.base_n1,
                self.base_n2,
                self.max_k,
                min(self.f // 2, self.ng * self.o_lora),
            )
            if pipeline_depth is None
            else int(pipeline_depth)
        )
        if self.pipeline_depth not in (2, 3, 4):
            raise ValueError("projection pipeline depth must be 2, 3 or 4")
        self.l2_cache_ctl_b = 4 if self.t <= self.base_m else 0
        self.step_k, self.depth1, self.depth2 = _matmul_resources(
            self.base_m,
            self.base_n1,
            self.base_n2,
            self.max_k,
            k_min=min(self.f // 2, self.ng * self.o_lora),
            pipeline_depth=self.pipeline_depth,
        )
        self.l0a_depth = min(self.pipeline_depth, L0A_BYTES // (self.base_m * BASE_K))
        self.l0b_depth = min(self.pipeline_depth, L0B_BYTES // (self.reuse_n * BASE_K))
        mm1_tiles = (
            self.ng
            * ((self.t + self.base_m - 1) // self.base_m)
            * ((self.o_lora + self.base_n1 - 1) // self.base_n1)
        )
        mm2_tiles = (
            (self.t + self.base_m - 1)
            // self.base_m
            * ((self.dim + self.base_n2 - 1) // self.base_n2)
        )
        self.balanced_n = (
            bool(mm1_tiles % self.block_num or mm2_tiles % self.block_num)
            if balanced_n is None
            else bool(balanced_n)
        )
        # MM2 computes base_n2 columns, but Fixpipe releases only the columns
        # owned by this block. A balanced partition can also split a full tile.
        self.mm2_use_unit_flag = self.dim % self.base_n2 == 0 and (
            not self.balanced_n
            or self.mm2_unit == self.base_n2
            or mm2_tiles % self.block_num == 0
        )

    def _common_matmul(self):
        return MxMatmulTile(
            self.max_k,
            self.base_m,
            self.base_n1,
            BASE_K,
            step_k=self.step_k,
            prefetch_tiles=1,
            weight_nz=self.first_nz,
            shared_channels=self.shared_channels,
            l1_depth=self.pipeline_depth,
        )

    def _owned_channels(self):
        k_l1, m, n = (BASE_K * self.step_k, self.base_m, self.reuse_n)
        widths = {
            "a": (MemLoc.L1, m * k_l1, self.pipeline_depth),
            "b": (MemLoc.L1, _l1_weight_width(n) * k_l1, self.pipeline_depth),
            "sa": (MemLoc.L1, m * (self.max_k // 32), 1),
            "sb": (MemLoc.L1, n * (self.max_k // 32), 1),
            "l0a": (MemLoc.L0A, m * BASE_K, self.l0a_depth),
            "l0b": (MemLoc.L0B, n * BASE_K, self.l0b_depth),
            "l0c": (MemLoc.L0C, m * n * 4, min(self.depth1, self.depth2)),
        }
        return make_mx_channels(
            {
                name: (loc, dtypes.uint8, (size,), depth, "nd")
                for name, (loc, size, depth) in widths.items()
            }
        )

    @jit
    def project(
        self,
        woaq,
        dwa,
        wobq,
        dwb,
        gm_aq,
        gm_asc,
        gm_yq,
        gm_ysc,
        gm_out,
        reserved_ub=65536,
    ):
        """Consume grouped MX activations and fuse MM1/QuantY/MM2."""
        ng = self.ng
        m_pad = self.m_pad
        k2 = ng * self.o_lora
        mm1 = self.prepared_mm1
        qy = QuantTile(
            self.base_m,
            self.base_n1,
            reserved_ub,
            receive_depth=self.pipeline_depth if self.pipeline_depth > 2 else 1,
        )
        self._tile_mm1_quant(
            mm1, qy, MxOperands(gm_aq, woaq, gm_asc, dwa), QuantOutput(gm_yq, gm_ysc)
        )
        cube_sync_all()
        mm2 = self._second_matmul()
        self._prefetch_weight(
            mm2, wobq, dwb, 1, self.dim, balanced=self.balanced_n, unit=self.mm2_unit
        )
        vec_sync_block_arrive(PIPE.MTE3, 13, mode=0)
        vec_sync_block_wait(PIPE.MTE3, 13, mode=0)
        vec_sync_block_arrive(PIPE.MTE3, 7)
        cube_sync_block_wait(PIPE.MTE2, 7)
        self._tile_mm(
            mm2,
            MxOperands(gm_yq, wobq, gm_ysc, dwb),
            gm_out,
            MatmulShape(1, self.dim, k2, m_pad),
        )

    @jit
    def prepare_projection(self, woaq, dwa, tiles=0):
        """Own released Cube arenas and prefetch MM1 weights before its input join."""
        # The caller drains its last PV before reusing these arenas. Keep the
        # prepared channels alive across the Aq join; project must not rewind them.
        self.shared_channels = self._owned_channels()
        if const_expr(not self.split_tiles):
            self.mm = self._common_matmul()
        self.prepared_mm1 = self._first_matmul()
        if const_expr(tiles):
            self.prepared_mm1.prefetch_tiles = min(
                tiles, self.pipeline_depth, self.f // self.prepared_mm1.k_l1
            )
        self._prefetch_weight(
            self.prepared_mm1, woaq, dwa, self.ng, self.o_lora, balanced=self.balanced_n
        )

    @jit
    def _first_matmul(self):
        """Create MM1 on aliased Cube storage or reuse the common equal-tile instance."""
        if const_expr(self.split_tiles):
            mm = MxMatmulTile(
                self.max_k,
                self.base_m,
                self.base_n1,
                BASE_K,
                step_k=self.step_k,
                prefetch_tiles=self.pipeline_depth,
                weight_nz=self.first_nz,
                shared_channels=self.shared_channels,
                l2_cache_ctl_b=self.l2_cache_ctl_b,
                l1_depth=self.pipeline_depth,
            )
        else:
            mm = self.mm
        return mm

    @jit
    def _second_matmul(self):
        """Create MM2 only after the prior Cube pipeline has drained shared storage."""
        if const_expr(self.split_tiles):
            mm = MxMatmulTile(
                self.max_k,
                self.base_m,
                self.base_n2,
                BASE_K,
                step_k=self.step_k,
                prefetch_tiles=self.pipeline_depth if self.pipeline_depth > 2 else 1,
                weight_nz=self.second_nz,
                shared_channels=self.shared_channels,
                l2_cache_ctl_b=self.l2_cache_ctl_b,
                l1_depth=self.pipeline_depth,
            )
        else:
            mm = self.mm
        return mm

    @jit
    def _tile_mm(self, mm, operands, out, shape):
        """Distribute final projection tiles across Cube blocks and write valid output rows."""
        gpr, n = (shape.groups, shape.n)
        bi = get_block_idx()
        nb = self.block_num
        n_tiles = (n + mm.base_n - 1) // mm.base_n
        m_tiles = (self.t + mm.base_m - 1) // mm.base_m
        if const_expr(self.balanced_n):
            begin, end = self._column_partition(mm.base_m, gpr, n, self.mm2_unit)
            units = n // self.mm2_unit
            cursor = begin
            while cursor < end:
                group_row = cursor // units
                column = cursor % units * self.mm2_unit
                width = min(mm.base_n, min((end - cursor) * self.mm2_unit, n - column))
                self._compute_mm_tile(
                    mm,
                    operands,
                    out,
                    shape,
                    group_row // m_tiles,
                    group_row % m_tiles,
                    column,
                    column + width,
                    cursor == begin,
                )
                cursor += width // self.mm2_unit
        else:
            for tile in dsl_range(bi, gpr * m_tiles * n_tiles, nb):
                column = tile % n_tiles * mm.base_n
                self._compute_mm_tile(
                    mm,
                    operands,
                    out,
                    shape,
                    tile // (m_tiles * n_tiles),
                    tile // n_tiles % m_tiles,
                    column,
                    min(column + mm.base_n, n),
                    tile < nb,
                )

    @jit
    def _compute_mm_tile(
        self, mm, operands, out, shape, gl, m0, column, end, prefetched
    ):
        a, b = (operands.a, operands.b)
        sa, sb = (operands.a_scale, operands.b_scale)
        n, k, m = (shape.n, shape.k, shape.m)
        gk = k // MX_DIVISOR
        sa3 = sa.view(sa.shape[0], gk, 2)
        a_g = matrix_view(a, gl * m, gl * m + self.m_work, 0, k)
        b_g = self._weight_group(b, gl, n, k, mm.weight_nz)
        sa_g = scale_view(sa3, gl * m, gl * m + self.m_work, 0, gk)
        sb_g = self._scale_group(sb, gl, n, k, mm.weight_nz)
        out_g = matrix_view(out, 0, m, gl * n, (gl + 1) * n)
        mm.tile(
            MxOperands(a_g, b_g, sa_g, sb_g),
            out_g,
            TileIndex(m0, column // mm.base_n, k, prefetched, column, end),
            use_unit_flag=self.mm2_use_unit_flag,
        )

    @jit
    def _tile_mm1_quant(self, mm, quant, operands, output):
        """Deliver each FP32 MM1 tile directly to paired AIV quantization without a GM Y buffer."""
        m_tiles = (self.t + mm.base_m - 1) // mm.base_m
        if const_expr(self.balanced_n):
            begin, end = self._column_partition(
                mm.base_m, self.ng, self.o_lora, MX_DIVISOR
            )
            units = self.o_lora // MX_DIVISOR
            cursor = begin
            while cursor < end:
                group_row = cursor // units
                column = cursor % units * MX_DIVISOR
                width = min(
                    mm.base_n, min((end - cursor) * MX_DIVISOR, self.o_lora - column)
                )
                self._compute_mm1_tile(
                    mm,
                    quant,
                    operands,
                    output,
                    group_row // m_tiles,
                    group_row % m_tiles,
                    column,
                    column + width,
                    cursor == begin,
                )
                cursor += width // MX_DIVISOR
        else:
            bi = get_block_idx()
            n_tiles = (self.o_lora + mm.base_n - 1) // mm.base_n
            for tile in dsl_range(bi, self.ng * m_tiles * n_tiles, self.block_num):
                column = tile % n_tiles * mm.base_n
                self._compute_mm1_tile(
                    mm,
                    quant,
                    operands,
                    output,
                    tile // (m_tiles * n_tiles),
                    tile // n_tiles % m_tiles,
                    column,
                    min(column + mm.base_n, self.o_lora),
                    tile < self.block_num,
                )

    @jit
    def _column_partition(self, base_m, groups, columns, unit):
        """Give each block a contiguous, aligned quotient/remainder interval."""
        units = groups * ((self.t + base_m - 1) // base_m) * (columns // unit)
        quotient, remainder = (units // self.block_num, units % self.block_num)
        block = get_block_idx()
        begin = block * quotient + min(block, remainder)
        return (begin, begin + quotient + (1 if block < remainder else 0))

    @jit
    def _compute_mm1_tile(
        self, mm, quant, operands, output, gl, m0, column, end, prefetched
    ):
        a, b = (operands.a, operands.b)
        sa, sb = (operands.a_scale, operands.b_scale)
        q, scales = (output.data, output.scales)
        sa3 = sa.view(sa.shape[0], self.f // MX_DIVISOR, 2)
        a_g = matrix_view(a, gl * self.m_pad, gl * self.m_pad + self.m_work, 0, self.f)
        b_g = self._weight_group(b, gl, self.o_lora, self.f, mm.weight_nz)
        sa_g = scale_view(
            sa3, gl * self.m_pad, gl * self.m_pad + self.m_work, 0, self.f // MX_DIVISOR
        )
        sb_g = self._scale_group(sb, gl, self.o_lora, self.f, mm.weight_nz)
        acc = mm.compute(
            MxOperands(a_g, b_g, sa_g, sb_g),
            TileIndex(m0, column // mm.base_n, self.f, prefetched, column, end),
        )
        actual_m = min(mm.base_m, self.m_work - m0 * mm.base_m)
        quant.run(
            acc,
            QuantOutput(q, scales),
            TileExtent(
                m0 * mm.base_m, gl * self.o_lora + column, actual_m, end - column
            ),
        )

    @jit
    def _weight_group(self, b, group, n, k, nz):
        """Select one logical weight group without reinterpreting private NZ storage."""
        if const_expr(nz):
            if const_expr(len(b.shape) == 3):
                return tile_slice(
                    tile_slice(b, (1, k, n), (group, 0, 0)), (k, n), (0, 0)
                )
            else:
                return b
        else:
            return matrix_view(b, group * n, (group + 1) * n, 0, k)

    @jit
    def _scale_group(self, sb, group, n, k, nz):
        """Select the ND MX scale group in the logical axes required by its weight format."""
        if const_expr(nz):
            if const_expr(len(sb.shape) == 4):
                return sb[group:group + 1, 0:k // MX_DIVISOR, 0:n, 0:2].view(
                    k // MX_DIVISOR, n, 2
                )
            else:
                return sb
        else:
            return scale_view(sb, group * n, (group + 1) * n, 0, k // MX_DIVISOR)

    @jit
    def _prefetch_weight(self, mm, b, sb, groups, n, balanced=False, unit=MX_DIVISOR):
        """Prefetch the first owned B tile on blocks that have projection work."""
        bi = get_block_idx()
        nn = (n + mm.base_n - 1) // mm.base_n
        mn = (self.t + mm.base_m - 1) // mm.base_m
        k = b.shape[-2] if mm.weight_nz else b.shape[-1]
        if const_expr(balanced):
            begin, end = self._column_partition(mm.base_m, groups, n, unit)
            if begin < end:
                units = n // unit
                gl = begin // (mn * units)
                column = begin % units * unit
                width = min(mm.base_n, min((end - begin) * unit, n - column))
                mm.prefetch(
                    self._weight_group(b, gl, n, k, mm.weight_nz),
                    column // mm.base_n,
                    self._scale_group(sb, gl, n, k, mm.weight_nz),
                    n_begin=column,
                    n_end=column + width,
                )
        elif bi < groups * mn * nn:
            gl = bi // (mn * nn)
            mm.prefetch(
                self._weight_group(b, gl, n, k, mm.weight_nz),
                bi % nn,
                self._scale_group(sb, gl, n, k, mm.weight_nz),
            )
