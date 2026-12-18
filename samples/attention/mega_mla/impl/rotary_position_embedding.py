# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Forward or inverse partial interleaved rotary position embedding.

RotaryEmbeddingKernel accepts duplicated interleaved coefficients.
CompactRotaryEmbeddingKernel accepts 32 coefficients for the final 64 features
and is the mega-kernel path. Both retain FP32 arithmetic and BF16 rounding.
"""

from __future__ import annotations

from cannbotdsl import (
    make_layout,
    MemLoc,
    RegLayout,
    dtypes,
    Tensor,
    tile_slice as tile_view,
    vec_sync_all,
)
from cannbotdsl.buffer import Buffer
from cannbotdsl.lang.host import host
from cannbotdsl.lang.jit import jit
from cannbotdsl.lang.constexpr import const_expr
from cannbotdsl.lang.control_flow import range as dsl_range
from cannbotdsl.types import RoundingMode
from cannbotdsl.lang.kernel import kernel
from cannbotdsl.lang.vf import vf
from cannbotdsl.ops import reg as rr
from cannbotdsl.ops.memcpy import mem_copy
from cannbotdsl.ring_buffer import RingBuffer


if __package__:
    from .attention_geometry import HEAD_DIM
else:
    from attention_geometry import HEAD_DIM

ATTENTION_ROPE_DIM = 64
NOPE_DIM = HEAD_DIM - ATTENTION_ROPE_DIM

VECTOR_CHUNK_ELEMENTS = 64  # Logical feature elements processed per SIMD chunk.


@jit
def _load_rotary_pairs(src, offset):
    # Each chunk has one FP32 vector. A deinterleaving load would read two,
    # past the last chunk. Only the lower 32 pairs are stored.
    values = rr.vload(src, offset)
    return rr.vdeinterleave(values, values)


@jit
def rotate_pair(even, odd, cos, sin, mask, forward=False):
    """Rotate interleaved FP32 registers without owning any UB storage."""
    if const_expr(forward):
        ec = rr.vmul(even, cos, mask=mask)
        oc = rr.vmul(odd, cos, mask=mask)
        es = rr.vmul(even, sin, mask=mask)
        os = rr.vmul(odd, sin, mask=mask)
        return (
            rr.vadd(ec, rr.vmuls(os, -1.0, mask=mask), mask=mask),
            rr.vsub(oc, rr.vmuls(es, -1.0, mask=mask), mask=mask),
        )
    return (
        rr.vadd(rr.vmul(even, cos, mask=mask), rr.vmul(odd, sin, mask=mask), mask=mask),
        rr.vsub(rr.vmul(odd, cos, mask=mask), rr.vmul(even, sin, mask=mask), mask=mask),
    )


class RotaryEmbeddingKernel:
    def __init__(self, m: int, d: int, rope_dim: int, forward: bool = False):
        if (
            d % VECTOR_CHUNK_ELEMENTS
            or rope_dim > d
            or rope_dim % VECTOR_CHUNK_ELEMENTS
        ):
            raise ValueError("D and rope_dim must be multiples of 64")
        self.m, self.d, self.rope_dim = m, d, rope_dim
        self.forward = forward

    @jit
    def _upcast_bf16_input(self, xb_ub, x_f_ub):
        with vf(mode="simd"):
            full = rr.full_mask()
            for r in range(self.m):
                for c in range(self.d // VECTOR_CHUNK_ELEMENTS):
                    rr.vstore(
                        x_f_ub,
                        r * self.d + c * VECTOR_CHUNK_ELEMENTS,
                        rr.vcast(
                            rr.vload_unpack(
                                xb_ub,
                                r * self.d + c * VECTOR_CHUNK_ELEMENTS,
                                unpack_mode=rr.UnpackMode.B16_TO_B32,
                            ),
                            dtypes.float32,
                            mask=full,
                        ),
                        full,
                    )
            rr.vmem_bar("vst_vld")

    @jit
    def _apply_rotary_embedding(self, x_f_ub, cos_ub, sin_ub, outb_ub):
        with vf(mode="simd"):
            full = rr.full_mask()
            mask64_16 = rr.create_mask("vl64", elem_bits=16)
            one = rr.vdups(1, dtypes.uint32, mask=full)
            rnd = rr.vdups(0x7FFF, dtypes.uint32, mask=full)
            hi = rr.vdups(0xFFFF0000, dtypes.uint32, mask=full)
            head_chunks = (self.d - self.rope_dim) // VECTOR_CHUNK_ELEMENTS

            def round_to_bf16_bits(b):
                t = rr.vadd(
                    rr.vadd(b, rnd, mask=full),
                    rr.vbitwise_and(rr.vshr(b, 16, mask=full), one, mask=full),
                    mask=full,
                )
                return rr.vbitwise_and(t, hi, mask=full)

            for r in range(self.m):
                for c in range(self.d // VECTOR_CHUNK_ELEMENTS):
                    off = r * self.d + c * VECTOR_CHUNK_ELEMENTS
                    if c < head_chunks:
                        # non-RoPE prefix: narrow back to bf16 unchanged
                        rr.vstore_pack(
                            outb_ub,
                            off,
                            rr.vcast(
                                rr.vload(x_f_ub, off),
                                dtypes.bfloat16,
                                mask=full,
                                reg_layout=RegLayout.ZERO,
                            ),
                            full,
                            pack_mode=rr.PackMode.B32_TO_B16,
                        )
                    else:
                        even, odd = _load_rotary_pairs(x_f_ub, off)
                        # cos/sin table row is [T, rope_dim] in the network's
                        # interleaved layout (each frequency duplicated); the
                        # even lanes are the rope_dim/2 frequencies.
                        tbase = (
                            r * self.rope_dim
                            + (c - head_chunks) * VECTOR_CHUNK_ELEMENTS
                        )
                        cos, _ = _load_rotary_pairs(cos_ub, tbase)
                        sin, _ = _load_rotary_pairs(sin_ub, tbase)
                        sgn = -1.0 if self.forward else 1.0
                        oe = rr.vadd(
                            rr.vmul(even, cos, mask=full),
                            rr.vmuls(rr.vmul(odd, sin, mask=full), sgn, mask=full),
                            mask=full,
                        )
                        oo = rr.vsub(
                            rr.vmul(odd, cos, mask=full),
                            rr.vmuls(rr.vmul(even, sin, mask=full), sgn, mask=full),
                            mask=full,
                        )
                        packed = rr.vbitwise_or(
                            rr.vshr(
                                round_to_bf16_bits(rr.vreinterpret(oe, dtypes.uint32)),
                                16,
                                mask=full,
                            ),
                            rr.vbitwise_and(
                                round_to_bf16_bits(rr.vreinterpret(oo, dtypes.uint32)),
                                hi,
                                mask=full,
                            ),
                            mask=full,
                        )
                        rr.vstore(
                            outb_ub,
                            off,
                            rr.vreinterpret_lanes(packed, dtypes.bfloat16),
                            mask64_16,
                        )
            rr.vmem_bar("vst_vld")

    @kernel
    def rotary_embedding_kernel(
        self, out_gm: Tensor, x_gm: Tensor, cos_gm: Tensor, sin_gm: Tensor
    ):
        m, d = self.m, self.d
        xb_ub = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((m, d)))
        x_f_ub = Buffer(MemLoc.UB, dtypes.float32, make_layout((m, d)))
        outb_ub = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((m, d)))
        cos_ub = Buffer(MemLoc.UB, dtypes.float32, make_layout((1, m * self.rope_dim)))
        sin_ub = Buffer(MemLoc.UB, dtypes.float32, make_layout((1, m * self.rope_dim)))
        mem_copy(xb_ub, x_gm)
        mem_copy(cos_ub, tile_view(cos_gm, (1, m * self.rope_dim), (0, 0)))
        mem_copy(sin_ub, tile_view(sin_gm, (1, m * self.rope_dim), (0, 0)))
        self._upcast_bf16_input(xb_ub, x_f_ub)
        self._apply_rotary_embedding(x_f_ub, cos_ub, sin_ub, outb_ub)
        mem_copy(out_gm, outb_ub)


class RotaryEmbeddingOp:
    def __init__(self, m: int, d: int, rope_dim: int, forward: bool = False):
        self.kernel = RotaryEmbeddingKernel(m, d, rope_dim, forward=forward)

    @host
    def run(self, out_gm, x_gm, cos_gm, sin_gm):
        self.kernel.rotary_embedding_kernel[1](out_gm, x_gm, cos_gm, sin_gm)


class CompactRotaryEmbeddingKernel(RotaryEmbeddingKernel):
    def __init__(self, m, d, rope_dim, forward=False):
        if m != 1 or rope_dim != 64:
            raise ValueError("compact RoPE requires one row and rope_dim=64")
        super().__init__(m, d, rope_dim, forward=forward)

    @jit
    def _apply_rotary_embedding_vf(
        self, x_f_ub, cos_ub, sin_ub, outb_ub, output_offset=0
    ):
        """Rotate into an owning UB allocation; offset counts BF16 elements."""
        full = rr.full_mask()
        mask64_16 = rr.create_mask("vl64", elem_bits=16)
        one = rr.vdups(1, dtypes.uint32, mask=full)
        rnd = rr.vdups(0x7FFF, dtypes.uint32, mask=full)
        hi = rr.vdups(0xFFFF0000, dtypes.uint32, mask=full)
        head_chunks = (self.d - self.rope_dim) // VECTOR_CHUNK_ELEMENTS

        def round_to_bf16_bits(b):
            t = rr.vadd(
                rr.vadd(b, rnd, mask=full),
                rr.vbitwise_and(rr.vshr(b, 16, mask=full), one, mask=full),
                mask=full,
            )
            return rr.vbitwise_and(t, hi, mask=full)

        for c in range(self.d // VECTOR_CHUNK_ELEMENTS):
            off = c * VECTOR_CHUNK_ELEMENTS
            if c < head_chunks:
                rr.vstore_pack(
                    outb_ub,
                    output_offset + off,
                    rr.vcast(
                        rr.vload(x_f_ub, off),
                        dtypes.bfloat16,
                        mask=full,
                        reg_layout=RegLayout.ZERO,
                    ),
                    full,
                    pack_mode=rr.PackMode.B32_TO_B16,
                )
            else:
                even, odd = _load_rotary_pairs(x_f_ub, off)
                cos, sin = rr.vload(cos_ub, 0), rr.vload(sin_ub, 0)
                oe, oo = rotate_pair(even, odd, cos, sin, full, self.forward)
                packed = rr.vbitwise_or(
                    rr.vshr(
                        round_to_bf16_bits(rr.vreinterpret(oe, dtypes.uint32)),
                        16,
                        mask=full,
                    ),
                    rr.vbitwise_and(
                        round_to_bf16_bits(rr.vreinterpret(oo, dtypes.uint32)),
                        hi,
                        mask=full,
                    ),
                    mask=full,
                )
                rr.vstore(
                    outb_ub,
                    output_offset + off,
                    rr.vreinterpret_lanes(packed, dtypes.bfloat16),
                    mask64_16,
                )
        rr.vmem_bar("vst_vld")

    @jit
    def _apply_rotary_embedding(self, x_f_ub, cos_ub, sin_ub, outb_ub):
        with vf(mode="simd"):
            self._apply_rotary_embedding_vf(x_f_ub, cos_ub, sin_ub, outb_ub)

    @kernel
    def compact_rotary_embedding_kernel(
        self, out_gm: Tensor, x_gm: Tensor, cos_gm: Tensor, sin_gm: Tensor
    ):
        xb_ub = RingBuffer(
            MemLoc.UB, dtypes.bfloat16, make_layout((1, self.d)), depth=1
        )
        x_f_ub = Buffer(MemLoc.UB, dtypes.float32, make_layout((1, self.d)))
        outb_ub = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((1, self.d)))
        cos_ub = Buffer(MemLoc.UB, dtypes.float32, make_layout((1, 64)))
        sin_ub = Buffer(MemLoc.UB, dtypes.float32, make_layout((1, 64)))
        mem_copy(xb_ub.next_write(), x_gm)
        mem_copy(tile_view(cos_ub, (1, 32), (0, 0)), cos_gm)
        mem_copy(tile_view(sin_ub, (1, 32), (0, 0)), sin_gm)
        vec_sync_all()
        self._upcast_bf16_input(xb_ub, x_f_ub)
        self._apply_rotary_embedding(x_f_ub, cos_ub, sin_ub, outb_ub)
        vec_sync_all()
        mem_copy(out_gm, outb_ub)


class InverseRope:
    """Inverse RoPE on the BF16 result bank owned by the fused MLA producer."""

    @jit
    def apply_inverse_rope_from_ub(self, src, cos, sin, dst):
        """Apply the same BF16 rounding when the producer already owns UB input."""
        num_heads = self.num_heads
        with vf(mode="simd"):
            full = rr.full_mask()
            rr.vmem_bar("vst_vld")
            cos_lanes = rr.vload(cos, 0)
            sin_lanes = rr.vload(sin, 0)
            for h in dsl_range(0, self.rows * num_heads, 1):
                base = h * HEAD_DIM
                xu = rr.vload_unpack(
                    src, base + NOPE_DIM, unpack_mode=rr.UnpackMode.B16_TO_B32
                )
                values = rr.vcast(xu, dtypes.float32, mask=full)
                self._rotate_tail(dst, h, cos_lanes, sin_lanes, full, values)
            rr.vmem_bar("vst_vld")

    @jit
    def _rotate_tail(self, dst, h, cos_lanes, sin_lanes, full, values):
        """Apply interleaved inverse RoPE and round its 64 FP32 tail values to BF16."""
        even, odd = rr.vdeinterleave(values, values)
        new_even, new_odd = rotate_pair(even, odd, cos_lanes, sin_lanes, full)
        merged, _ = rr.vinterleave(new_even, new_odd)
        rr.vstore_pack(
            dst,
            h * HEAD_DIM + NOPE_DIM,
            rr.vcast(merged, dtypes.bfloat16, mask=full, rounding=RoundingMode.RN),
            full,
            pack_mode=rr.PackMode.B32_TO_B16,
        )
