# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


# fmt: off

"""Forward or inverse partial interleaved rotary position embedding.

RotaryEmbeddingKernel accepts duplicated interleaved coefficients.
CompactRotaryEmbeddingKernel accepts 32 coefficients for the final 64 features
and is the mega-kernel path. Both retain FP32 arithmetic and BF16 rounding.
"""

from __future__ import annotations

import cannbotdsl as cbd
import cannbotdsl.reg as reg


VECTOR_CHUNK_ELEMENTS = 64  # Logical feature elements processed per SIMD chunk.


class RotaryEmbeddingKernel:
    def __init__(self, m: int, d: int, rope_dim: int, forward: bool = False):
        if d % VECTOR_CHUNK_ELEMENTS or rope_dim > d or rope_dim % VECTOR_CHUNK_ELEMENTS:
            raise ValueError("D and rope_dim must be multiples of 64")
        self.m, self.d, self.rope_dim = m, d, rope_dim
        self.forward = forward

    @cbd.jit
    def _upcast_bf16_input(self, xb_ub, x_f_ub):
        with cbd.vf(mode="simd"):
            full = reg.full_mask()
            for r in range(self.m):
                for c in range(self.d // VECTOR_CHUNK_ELEMENTS):
                    reg.vstore(x_f_ub, r * self.d + c * VECTOR_CHUNK_ELEMENTS, reg.vcast(reg.vload_unpack(
                               xb_ub, r * self.d + c * VECTOR_CHUNK_ELEMENTS, unpack_mode=reg.UnpackMode.B16_TO_B32),
                               cbd.dtypes.float32, mask=full), full)
            reg.vmem_bar("vst_vld")

    @cbd.jit
    def _apply_rotary_embedding(self, x_f_ub, cos_ub, sin_ub, outb_ub):
        with cbd.vf(mode="simd"):
            full = reg.full_mask()
            mask64_16 = reg.create_mask("vl64", elem_bits=16)
            one = reg.vdups(1, cbd.dtypes.uint32, mask=full)
            rnd = reg.vdups(0x7FFF, cbd.dtypes.uint32, mask=full)
            hi = reg.vdups(0xFFFF0000, cbd.dtypes.uint32, mask=full)
            head_chunks = (self.d - self.rope_dim) // VECTOR_CHUNK_ELEMENTS

            def round_to_bf16_bits(b):
                t = reg.vadd(reg.vadd(b, rnd, mask=full), reg.vbitwise_and(reg.vshr(b, 16, mask=full), one, mask=full),
                             mask=full)
                return reg.vbitwise_and(t, hi, mask=full)

            for r in range(self.m):
                for c in range(self.d // VECTOR_CHUNK_ELEMENTS):
                    off = r * self.d + c * VECTOR_CHUNK_ELEMENTS
                    if c < head_chunks:
                        # non-RoPE prefix: narrow back to bf16 unchanged
                        reg.vstore_pack(outb_ub, off, reg.vcast(reg.vload(x_f_ub, off), cbd.dtypes.bfloat16, mask=full,
                                        reg_layout=cbd.RegLayout.ZERO), full, pack_mode=reg.PackMode.B32_TO_B16)
                    else:
                        even, odd = reg.vload_deinterleave(x_f_ub, off, width="b32")
                        # cos/sin table row is [T, rope_dim] in the network's
                        # interleaved layout (each frequency duplicated); the
                        # even lanes are the rope_dim/2 frequencies.
                        tbase = r * self.rope_dim + (c - head_chunks) * VECTOR_CHUNK_ELEMENTS
                        cos, _ = reg.vload_deinterleave(cos_ub, tbase, width="b32")
                        sin, _ = reg.vload_deinterleave(sin_ub, tbase, width="b32")
                        sgn = -1.0 if self.forward else 1.0
                        oe = reg.vadd(reg.vmul(even, cos, mask=full),
                                      reg.vmuls(reg.vmul(odd, sin, mask=full), sgn, mask=full), mask=full)
                        oo = reg.vsub(reg.vmul(odd, cos, mask=full),
                                      reg.vmuls(reg.vmul(even, sin, mask=full), sgn, mask=full), mask=full)
                        packed = reg.vbitwise_or(
                            reg.vshr(round_to_bf16_bits(reg.vreinterpret(oe, cbd.dtypes.uint32)), 16, mask=full),
                            reg.vbitwise_and(
                            round_to_bf16_bits(reg.vreinterpret(oo, cbd.dtypes.uint32)), hi, mask=full), mask=full)
                        reg.vstore(outb_ub, off, reg.vreinterpret_lanes(packed, cbd.dtypes.bfloat16), mask64_16)
            reg.vmem_bar("vst_vld")

    @cbd.kernel
    def rotary_embedding_kernel(self, out_gm: cbd.Tensor, x_gm: cbd.Tensor, cos_gm: cbd.Tensor, sin_gm: cbd.Tensor):
        m, d = self.m, self.d
        xb_ub = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.bfloat16, cbd.make_layout((m, d)))
        x_f_ub = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.float32, cbd.make_layout((m, d)))
        outb_ub = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.bfloat16, cbd.make_layout((m, d)))
        cos_ub = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.float32, cbd.make_layout((1, m * self.rope_dim)))
        sin_ub = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.float32, cbd.make_layout((1, m * self.rope_dim)))
        cbd.mem_copy(xb_ub, x_gm)
        cbd.mem_copy(cos_ub, cbd.tile_slice(cos_gm, (1, m * self.rope_dim), (0, 0)))
        cbd.mem_copy(sin_ub, cbd.tile_slice(sin_gm, (1, m * self.rope_dim), (0, 0)))
        self._upcast_bf16_input(xb_ub, x_f_ub)
        self._apply_rotary_embedding(x_f_ub, cos_ub, sin_ub, outb_ub)
        cbd.mem_copy(out_gm, outb_ub)


class RotaryEmbeddingOp:
    def __init__(self, m: int, d: int, rope_dim: int, forward: bool = False):
        self.kernel = RotaryEmbeddingKernel(m, d, rope_dim, forward=forward)

    @cbd.host
    def run(self, out_gm, x_gm, cos_gm, sin_gm):
        self.kernel.rotary_embedding_kernel[1](out_gm, x_gm, cos_gm, sin_gm)


class CompactRotaryEmbeddingKernel(RotaryEmbeddingKernel):
    def __init__(self, m, d, rope_dim, forward=False):
        if m != 1 or rope_dim != 64:
            raise ValueError("compact RoPE requires one row and rope_dim=64")
        super().__init__(m, d, rope_dim, forward=forward)

    @cbd.jit
    def _apply_rotary_embedding_vf(self, x_f_ub, cos_ub, sin_ub, outb_ub, output_offset=0):
        """Rotate into an owning UB allocation; offset counts BF16 elements."""
        full = reg.full_mask()
        mask64_16 = reg.create_mask("vl64", elem_bits=16)
        one = reg.vdups(1, cbd.dtypes.uint32, mask=full)
        rnd = reg.vdups(0x7FFF, cbd.dtypes.uint32, mask=full)
        hi = reg.vdups(0xFFFF0000, cbd.dtypes.uint32, mask=full)
        head_chunks = (self.d - self.rope_dim) // VECTOR_CHUNK_ELEMENTS

        def round_to_bf16_bits(b):
            t = reg.vadd(
                reg.vadd(b, rnd, mask=full), reg.vbitwise_and(reg.vshr(b, 16, mask=full), one, mask=full), mask=full)
            return reg.vbitwise_and(t, hi, mask=full)

        for c in range(self.d // VECTOR_CHUNK_ELEMENTS):
            off = c * VECTOR_CHUNK_ELEMENTS
            if c < head_chunks:
                reg.vstore_pack(outb_ub, output_offset + off, reg.vcast(
                                reg.vload(x_f_ub, off), cbd.dtypes.bfloat16, mask=full, reg_layout=cbd.RegLayout.ZERO),
                                full, pack_mode=reg.PackMode.B32_TO_B16)
            else:
                even, odd = reg.vload_deinterleave(x_f_ub, off, width="b32")
                cos, sin = reg.vload(cos_ub, 0), reg.vload(sin_ub, 0)
                sgn = -1.0 if self.forward else 1.0
                oe = reg.vadd(reg.vmul(even, cos, mask=full), reg.vmuls(reg.vmul(odd, sin, mask=full), sgn, mask=full),
                              mask=full)
                oo = reg.vsub(reg.vmul(odd, cos, mask=full), reg.vmuls(reg.vmul(even, sin, mask=full), sgn, mask=full),
                              mask=full)
                packed = reg.vbitwise_or(
                    reg.vshr(round_to_bf16_bits(reg.vreinterpret(oe, cbd.dtypes.uint32)), 16, mask=full),
                    reg.vbitwise_and(round_to_bf16_bits(reg.vreinterpret(oo, cbd.dtypes.uint32)), hi, mask=full),
                    mask=full)
                reg.vstore(outb_ub, output_offset + off, reg.vreinterpret_lanes(packed, cbd.dtypes.bfloat16), mask64_16)
        reg.vmem_bar("vst_vld")

    @cbd.jit
    def _apply_rotary_embedding(self, x_f_ub, cos_ub, sin_ub, outb_ub):
        with cbd.vf(mode="simd"):
            self._apply_rotary_embedding_vf(x_f_ub, cos_ub, sin_ub, outb_ub)

    @cbd.kernel
    def compact_rotary_embedding_kernel(
        self, out_gm: cbd.Tensor, x_gm: cbd.Tensor, cos_gm: cbd.Tensor, sin_gm: cbd.Tensor):
        xb_ub = cbd.RingBuffer(cbd.MemLoc.UB, cbd.dtypes.bfloat16, cbd.make_layout((1, self.d)), depth=1)
        x_f_ub = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.float32, cbd.make_layout((1, self.d)))
        outb_ub = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.bfloat16, cbd.make_layout((1, self.d)))
        cos_ub = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.float32, cbd.make_layout((1, 64)))
        sin_ub = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.float32, cbd.make_layout((1, 64)))
        cbd.mem_copy(xb_ub.next_write(), x_gm)
        cbd.mem_copy(cbd.tile_slice(cos_ub, (1, 32), (0, 0)), cos_gm)
        cbd.mem_copy(cbd.tile_slice(sin_ub, (1, 32), (0, 0)), sin_gm)
        cbd.vec_sync_all()
        self._upcast_bf16_input(xb_ub, x_f_ub)
        self._apply_rotary_embedding(x_f_ub, cos_ub, sin_ub, outb_ub)
        cbd.vec_sync_all()
        cbd.mem_copy(out_gm, outb_ub)
