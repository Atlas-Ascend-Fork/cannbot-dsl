# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


# fmt: off

"""CANNBot-DSL implementation of the Engram residual gate."""

import inspect
import math

import cannbotdsl as cbd
import cannbotdsl.reg as reg
import torch


__all__ = ["EngramGate", "EngramGateKernel", "engram_gate"]


VL = 64  # fp32 lanes in one 256-byte raw vector register
BYTES_PER_ELEMENT_RESIDENT = 30  # 11 BF16 row buffers + out pair + FP32 weight/x caches
BYTES_PER_ELEMENT_CHUNKED = 12  # 4 BF16 chunk buffers + one FP32 weight chunk buffer
CHUNKED_UB_RESERVE = 8192  # FP32 accumulators, gate buffer and alignment slack
PAIRS_PER_GROUP = 3  # row pairs unrolled per pipeline group

# Keep the sample usable with both layout-based DSL builds and the 0.8.0
# CI wheel, whose constructors still expose the shape-based call convention.
_BUFFER_POSITIONAL_PARAMETERS = tuple(
    name for name, parameter in inspect.signature(cbd.Buffer).parameters.items()
    if parameter.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD))
_BUFFER_USES_LAYOUT = _BUFFER_POSITIONAL_PARAMETERS[1:3] == ("dtype", "layout")


def _make_buffer(location, dtype, shape):
    if _BUFFER_USES_LAYOUT:
        return cbd.Buffer(location, dtype, cbd.make_layout(shape))
    return cbd.Buffer(location, shape, dtype)


def _vector_core_count() -> int:
    info = cbd.get_platform_info()
    count = info.vector_core_num
    if not isinstance(count, int) or count <= 0:
        raise RuntimeError("Cannot determine the NPU vector core count " f"(platform info available={info.available}, "
                           f"vector_core_num={count!r}); " "pass max_blocks explicitly to EngramGate")
    return count


@cbd.kernel
class EngramGateKernel:
    """One vector task per ``(token, hc)`` row."""

    def __init__(self, total_tokens: int, hc_mult: int, dim: int):
        self.total_tokens = int(total_tokens)
        self.hc_mult = int(hc_mult)
        self.dim = int(dim)
        self.num_full = self.dim // VL  # number of full 64-lane segments per row
        self.tail = self.dim - self.num_full * VL  # lanes in the trailing partial segment
        self.w = self.dim + (VL - self.tail) % VL  # padded row width in elements, a multiple of VL

        ub_capacity = cbd.get_mem_size("ub")
        if self.w * BYTES_PER_ELEMENT_RESIDENT <= ub_capacity:
            self.chunked = False
            self.x_a = _make_buffer(cbd.MemLoc.UB, cbd.dtypes.bfloat16, (self.w,))
            self.x_b = _make_buffer(cbd.MemLoc.UB, cbd.dtypes.bfloat16, (self.w,))
            self.x_c = _make_buffer(cbd.MemLoc.UB, cbd.dtypes.bfloat16, (self.w,))
            self.key_a = _make_buffer(cbd.MemLoc.UB, cbd.dtypes.bfloat16, (self.w,))
            self.key_b = _make_buffer(cbd.MemLoc.UB, cbd.dtypes.bfloat16, (self.w,))
            self.key_c = _make_buffer(cbd.MemLoc.UB, cbd.dtypes.bfloat16, (self.w,))
            self.value_a = _make_buffer(cbd.MemLoc.UB, cbd.dtypes.bfloat16, (self.w,))
            self.value_b = _make_buffer(cbd.MemLoc.UB, cbd.dtypes.bfloat16, (self.w,))
            self.value_c = _make_buffer(cbd.MemLoc.UB, cbd.dtypes.bfloat16, (self.w,))
            self.weight_ub = _make_buffer(cbd.MemLoc.UB, cbd.dtypes.float32, (self.w,))
            self.out_a = _make_buffer(cbd.MemLoc.UB, cbd.dtypes.bfloat16, (self.w,))
            self.out_b = _make_buffer(cbd.MemLoc.UB, cbd.dtypes.bfloat16, (self.w,))
            self.x_fp32_ub = _make_buffer(cbd.MemLoc.UB, cbd.dtypes.float32, (self.w,))
            self.x_ub = self.x_a
            self.key_ub = self.key_a
            self.value_ub = self.value_a
            self.out_ub = self.out_a
        else:
            budget = ub_capacity - CHUNKED_UB_RESERVE
            max_chunk = budget // BYTES_PER_ELEMENT_CHUNKED // VL * VL
            if max_chunk < VL:
                raise RuntimeError(f"EngramGateKernel needs at least one {VL}-element chunk "
                                   f"({BYTES_PER_ELEMENT_CHUNKED} B/elem) but runtime reports {ub_capacity} B UB")
            self.chunked = True
            self.chunk = min(self.w, int(max_chunk))
            self.num_chunks = (self.w + self.chunk - 1) // self.chunk
            self.last_len = self.w - (self.num_chunks - 1) * self.chunk
            self.last_gm_len = self.dim - (self.num_chunks - 1) * self.chunk
            self.last_full = self.last_gm_len // VL
            self.x_ch = _make_buffer(cbd.MemLoc.UB, cbd.dtypes.bfloat16, (self.chunk,))
            self.key_ch = _make_buffer(cbd.MemLoc.UB, cbd.dtypes.bfloat16, (self.chunk,))
            self.value_ch = _make_buffer(cbd.MemLoc.UB, cbd.dtypes.bfloat16, (self.chunk,))
            self.weight_ch = _make_buffer(cbd.MemLoc.UB, cbd.dtypes.float32, (self.chunk,))
            self.out_ch = _make_buffer(cbd.MemLoc.UB, cbd.dtypes.bfloat16, (self.chunk,))
            self.acc_x2 = _make_buffer(cbd.MemLoc.UB, cbd.dtypes.float32, (VL,))
            self.acc_k2 = _make_buffer(cbd.MemLoc.UB, cbd.dtypes.float32, (VL,))
            self.acc_dot = _make_buffer(cbd.MemLoc.UB, cbd.dtypes.float32, (VL,))
            self.gate_buf = _make_buffer(cbd.MemLoc.UB, cbd.dtypes.float32, (VL,))

    @cbd.jit
    def _compute(self, epsilon: cbd.dtypes.float32, clamp_value: cbd.dtypes.float32):
        dim = self.dim
        with cbd.vf(mode="simd"):
            full_mask = reg.full_mask()
            lane0 = reg.update_mask(1, elem_bits=32)[0]
            x_square_acc = reg.vdups(0.0, cbd.dtypes.float32, mask=full_mask)
            key_square_acc = reg.vdups(0.0, cbd.dtypes.float32, mask=full_mask)
            dot_acc = reg.vdups(0.0, cbd.dtypes.float32, mask=full_mask)

            for segment in range(self.num_full):
                segment_offset = segment * VL
                x = reg.vcast(reg.vload_unpack(self.x_ub, segment_offset, unpack_mode=reg.UnpackMode.B16_TO_B32),
                              cbd.dtypes.float32, mask=full_mask)
                reg.vstore(self.x_fp32_ub, segment_offset, x, full_mask)
                key = reg.vcast(reg.vload_unpack(self.key_ub, segment_offset, unpack_mode=reg.UnpackMode.B16_TO_B32),
                                cbd.dtypes.float32, mask=full_mask)
                weight = reg.vload(self.weight_ub, segment_offset)
                x_square_acc = reg.vadd(x_square_acc, reg.vmul(x, x, mask=full_mask), mask=full_mask)
                key_square_acc = reg.vadd(key_square_acc, reg.vmul(key, key, mask=full_mask), mask=full_mask)
                dot_acc = reg.vadd(
                    dot_acc, reg.vmul(reg.vmul(x, weight, mask=full_mask), key, mask=full_mask), mask=full_mask)

            x_square_sum = reg.vreduce_sum(x_square_acc, mask=full_mask)
            key_square_sum = reg.vreduce_sum(key_square_acc, mask=full_mask)
            dot_sum = reg.vreduce_sum(dot_acc, mask=full_mask)

            if cbd.const_expr(self.tail != 0):
                tail_mask = reg.update_mask(self.tail, elem_bits=32)[0]
                tail_offset = self.num_full * VL
                x_t = reg.vcast(reg.vload_unpack(self.x_ub, tail_offset, unpack_mode=reg.UnpackMode.B16_TO_B32),
                                cbd.dtypes.float32, mask=tail_mask)
                key_t = reg.vcast(reg.vload_unpack(self.key_ub, tail_offset, unpack_mode=reg.UnpackMode.B16_TO_B32),
                                  cbd.dtypes.float32, mask=tail_mask)
                weight_t = reg.vload(self.weight_ub, tail_offset)
                x_square_sum = reg.vadd(
                    x_square_sum, reg.vreduce_sum(reg.vmul(x_t, x_t, mask=tail_mask), mask=tail_mask), mask=lane0)
                key_square_sum = reg.vadd(key_square_sum,
                                          reg.vreduce_sum(reg.vmul(key_t, key_t, mask=tail_mask), mask=tail_mask),
                                          mask=lane0)
                dot_sum = reg.vadd(
                    dot_sum, reg.vreduce_sum(
                    reg.vmul(reg.vmul(x_t, weight_t, mask=tail_mask), key_t, mask=tail_mask), mask=tail_mask),
                    mask=lane0)
                reg.vstore(self.x_fp32_ub, tail_offset, x_t, tail_mask)

            one = reg.vdups(1.0, cbd.dtypes.float32, mask=lane0)
            x_rms = reg.vsqrt(
                reg.vadds(reg.vmuls(x_square_sum, 1.0 / dim, mask=lane0), epsilon, mask=lane0), mask=lane0)
            key_rms = reg.vsqrt(
                reg.vadds(reg.vmuls(key_square_sum, 1.0 / dim, mask=lane0), epsilon, mask=lane0), mask=lane0)
            normalized_dot = reg.vdiv(reg.vmuls(dot_sum, 1.0 / math.sqrt(dim), mask=lane0),
                                      reg.vmul(x_rms, key_rms, mask=lane0), mask=lane0)

            magnitude = reg.vsqrt(reg.vmaxs(reg.vabs(normalized_dot, mask=lane0), clamp_value, mask=lane0), mask=lane0)
            negative = reg.vlts(normalized_dot, 0.0, mask=lane0)
            signed_root = reg.vselect(reg.vmuls(magnitude, -1.0, mask=lane0), magnitude, cond_mask=negative)
            gate = reg.vdiv(one,
                            reg.vadd(one, reg.vexp(reg.vmuls(signed_root, -1.0, mask=lane0), mask=lane0), mask=lane0),
                            mask=lane0)
            gate = reg.vdup(gate, mask=full_mask)

            for segment in range(self.num_full):
                segment_offset = segment * VL
                x = reg.vload(self.x_fp32_ub, segment_offset)
                value = reg.vcast(
                    reg.vload_unpack(self.value_ub, segment_offset, unpack_mode=reg.UnpackMode.B16_TO_B32),
                    cbd.dtypes.float32, mask=full_mask)
                out = reg.vadd(x, reg.vmul(gate, value, mask=full_mask), mask=full_mask)
                reg.vstore_pack(self.out_ub, segment_offset, reg.vcast(out, cbd.dtypes.bfloat16, mask=full_mask),
                                full_mask, pack_mode=reg.PackMode.B32_TO_B16)
            if cbd.const_expr(self.tail != 0):
                tail_mask = reg.update_mask(self.tail, elem_bits=32)[0]
                tail_offset = self.num_full * VL
                x_t = reg.vload(self.x_fp32_ub, tail_offset)
                value_t = reg.vcast(reg.vload_unpack(self.value_ub, tail_offset, unpack_mode=reg.UnpackMode.B16_TO_B32),
                                    cbd.dtypes.float32, mask=tail_mask)
                out_t = reg.vadd(x_t, reg.vmul(gate, value_t, mask=tail_mask), mask=tail_mask)
                reg.vstore_pack(self.out_ub, tail_offset, reg.vcast(out_t, cbd.dtypes.bfloat16, mask=tail_mask),
                                tail_mask, pack_mode=reg.PackMode.B32_TO_B16)
            reg.vmem_bar("vst_vld")

    @cbd.jit
    def _acc_init(self):
        with cbd.vf(mode="simd"):
            full_mask = reg.full_mask()
            zero_reg = reg.vdups(0.0, cbd.dtypes.float32, mask=full_mask)
            reg.vstore(self.acc_x2, 0, zero_reg, full_mask)
            reg.vstore(self.acc_k2, 0, zero_reg, full_mask)
            reg.vstore(self.acc_dot, 0, zero_reg, full_mask)

    @cbd.jit
    def _acc_full_chunk(self):
        with cbd.vf(mode="simd"):
            full_mask = reg.full_mask()
            lane0 = reg.update_mask(1, elem_bits=32)[0]
            x_acc = reg.vdups(0.0, cbd.dtypes.float32, mask=full_mask)
            k_acc = reg.vdups(0.0, cbd.dtypes.float32, mask=full_mask)
            d_acc = reg.vdups(0.0, cbd.dtypes.float32, mask=full_mask)
            for segment in range(self.chunk // VL):
                segment_offset = segment * VL
                x = reg.vcast(reg.vload_unpack(self.x_ch, segment_offset, unpack_mode=reg.UnpackMode.B16_TO_B32),
                              cbd.dtypes.float32, mask=full_mask)
                key = reg.vcast(reg.vload_unpack(self.key_ch, segment_offset, unpack_mode=reg.UnpackMode.B16_TO_B32),
                                cbd.dtypes.float32, mask=full_mask)
                weight = reg.vload(self.weight_ch, segment_offset)
                x_acc = reg.vadd(x_acc, reg.vmul(x, x, mask=full_mask), mask=full_mask)
                k_acc = reg.vadd(k_acc, reg.vmul(key, key, mask=full_mask), mask=full_mask)
                d_acc = reg.vadd(
                    d_acc, reg.vmul(reg.vmul(x, weight, mask=full_mask), key, mask=full_mask), mask=full_mask)
            reg.vstore(self.acc_x2, 0,
                       reg.vadd(reg.vload(self.acc_x2, 0), reg.vreduce_sum(x_acc, mask=full_mask), mask=lane0),
                       full_mask)
            reg.vstore(self.acc_k2, 0,
                       reg.vadd(reg.vload(self.acc_k2, 0), reg.vreduce_sum(k_acc, mask=full_mask), mask=lane0),
                       full_mask)
            reg.vstore(self.acc_dot, 0,
                       reg.vadd(reg.vload(self.acc_dot, 0), reg.vreduce_sum(d_acc, mask=full_mask), mask=lane0),
                       full_mask)

    @cbd.jit
    def _acc_last_chunk(self):
        with cbd.vf(mode="simd"):
            full_mask = reg.full_mask()
            lane0 = reg.update_mask(1, elem_bits=32)[0]
            x_acc = reg.vdups(0.0, cbd.dtypes.float32, mask=full_mask)
            k_acc = reg.vdups(0.0, cbd.dtypes.float32, mask=full_mask)
            d_acc = reg.vdups(0.0, cbd.dtypes.float32, mask=full_mask)
            for segment in range(self.last_full):
                segment_offset = segment * VL
                x = reg.vcast(reg.vload_unpack(self.x_ch, segment_offset, unpack_mode=reg.UnpackMode.B16_TO_B32),
                              cbd.dtypes.float32, mask=full_mask)
                key = reg.vcast(reg.vload_unpack(self.key_ch, segment_offset, unpack_mode=reg.UnpackMode.B16_TO_B32),
                                cbd.dtypes.float32, mask=full_mask)
                weight = reg.vload(self.weight_ch, segment_offset)
                x_acc = reg.vadd(x_acc, reg.vmul(x, x, mask=full_mask), mask=full_mask)
                k_acc = reg.vadd(k_acc, reg.vmul(key, key, mask=full_mask), mask=full_mask)
                d_acc = reg.vadd(
                    d_acc, reg.vmul(reg.vmul(x, weight, mask=full_mask), key, mask=full_mask), mask=full_mask)
            if cbd.const_expr(self.tail != 0):
                tail_mask = reg.update_mask(self.tail, elem_bits=32)[0]
                x_t = reg.vcast(reg.vload_unpack(self.x_ch, self.last_full * VL, unpack_mode=reg.UnpackMode.B16_TO_B32),
                                cbd.dtypes.float32, mask=tail_mask)
                key_t = reg.vcast(
                    reg.vload_unpack(self.key_ch, self.last_full * VL, unpack_mode=reg.UnpackMode.B16_TO_B32),
                    cbd.dtypes.float32, mask=tail_mask)
                weight_t = reg.vload(self.weight_ch, self.last_full * VL)
                x_sum_t = reg.vreduce_sum(reg.vmul(x_t, x_t, mask=tail_mask), mask=tail_mask)
                k_sum_t = reg.vreduce_sum(reg.vmul(key_t, key_t, mask=tail_mask), mask=tail_mask)
                d_sum_t = reg.vreduce_sum(
                    reg.vmul(reg.vmul(x_t, weight_t, mask=tail_mask), key_t, mask=tail_mask), mask=tail_mask)
                reg.vstore(self.acc_x2, 0, reg.vadd(
                           reg.vadd(reg.vload(self.acc_x2, 0), reg.vreduce_sum(x_acc, mask=full_mask), mask=lane0),
                           x_sum_t, mask=lane0), full_mask)
                reg.vstore(self.acc_k2, 0, reg.vadd(
                           reg.vadd(reg.vload(self.acc_k2, 0), reg.vreduce_sum(k_acc, mask=full_mask), mask=lane0),
                           k_sum_t, mask=lane0), full_mask)
                reg.vstore(self.acc_dot, 0, reg.vadd(
                           reg.vadd(reg.vload(self.acc_dot, 0), reg.vreduce_sum(d_acc, mask=full_mask), mask=lane0),
                           d_sum_t, mask=lane0), full_mask)
            else:
                reg.vstore(self.acc_x2, 0,
                           reg.vadd(reg.vload(self.acc_x2, 0), reg.vreduce_sum(x_acc, mask=full_mask), mask=lane0),
                           full_mask)
                reg.vstore(self.acc_k2, 0,
                           reg.vadd(reg.vload(self.acc_k2, 0), reg.vreduce_sum(k_acc, mask=full_mask), mask=lane0),
                           full_mask)
                reg.vstore(self.acc_dot, 0,
                           reg.vadd(reg.vload(self.acc_dot, 0), reg.vreduce_sum(d_acc, mask=full_mask), mask=lane0),
                           full_mask)

    @cbd.jit
    def _finalize_gate(self, epsilon: cbd.dtypes.float32, clamp_value: cbd.dtypes.float32):
        dim = self.dim
        with cbd.vf(mode="simd"):
            full_mask = reg.full_mask()
            lane0 = reg.update_mask(1, elem_bits=32)[0]
            x_square_sum = reg.vload(self.acc_x2, 0)
            key_square_sum = reg.vload(self.acc_k2, 0)
            dot_sum = reg.vload(self.acc_dot, 0)
            one = reg.vdups(1.0, cbd.dtypes.float32, mask=lane0)
            x_rms = reg.vsqrt(
                reg.vadds(reg.vmuls(x_square_sum, 1.0 / dim, mask=lane0), epsilon, mask=lane0), mask=lane0)
            key_rms = reg.vsqrt(
                reg.vadds(reg.vmuls(key_square_sum, 1.0 / dim, mask=lane0), epsilon, mask=lane0), mask=lane0)
            normalized_dot = reg.vdiv(reg.vmuls(dot_sum, 1.0 / math.sqrt(dim), mask=lane0),
                                      reg.vmul(x_rms, key_rms, mask=lane0), mask=lane0)
            magnitude = reg.vsqrt(reg.vmaxs(reg.vabs(normalized_dot, mask=lane0), clamp_value, mask=lane0), mask=lane0)
            negative = reg.vlts(normalized_dot, 0.0, mask=lane0)
            signed_root = reg.vselect(reg.vmuls(magnitude, -1.0, mask=lane0), magnitude, cond_mask=negative)
            gate = reg.vdiv(one,
                            reg.vadd(one, reg.vexp(reg.vmuls(signed_root, -1.0, mask=lane0), mask=lane0), mask=lane0),
                            mask=lane0)
            reg.vstore(self.gate_buf, 0, reg.vdup(gate, mask=full_mask), full_mask)

    @cbd.jit
    def _emit_full_chunk(self):
        with cbd.vf(mode="simd"):
            full_mask = reg.full_mask()
            gate = reg.vload(self.gate_buf, 0)
            for segment in range(self.chunk // VL):
                segment_offset = segment * VL
                x = reg.vcast(reg.vload_unpack(self.x_ch, segment_offset, unpack_mode=reg.UnpackMode.B16_TO_B32),
                              cbd.dtypes.float32, mask=full_mask)
                value = reg.vcast(
                    reg.vload_unpack(self.value_ch, segment_offset, unpack_mode=reg.UnpackMode.B16_TO_B32),
                    cbd.dtypes.float32, mask=full_mask)
                out = reg.vadd(x, reg.vmul(gate, value, mask=full_mask), mask=full_mask)
                reg.vstore_pack(self.out_ch, segment_offset, reg.vcast(out, cbd.dtypes.bfloat16, mask=full_mask),
                                full_mask, pack_mode=reg.PackMode.B32_TO_B16)
            reg.vmem_bar("vst_vld")

    @cbd.jit
    def _emit_last_chunk(self):
        with cbd.vf(mode="simd"):
            full_mask = reg.full_mask()
            gate = reg.vload(self.gate_buf, 0)
            for segment in range(self.last_full):
                segment_offset = segment * VL
                x = reg.vcast(reg.vload_unpack(self.x_ch, segment_offset, unpack_mode=reg.UnpackMode.B16_TO_B32),
                              cbd.dtypes.float32, mask=full_mask)
                value = reg.vcast(
                    reg.vload_unpack(self.value_ch, segment_offset, unpack_mode=reg.UnpackMode.B16_TO_B32),
                    cbd.dtypes.float32, mask=full_mask)
                out = reg.vadd(x, reg.vmul(gate, value, mask=full_mask), mask=full_mask)
                reg.vstore_pack(self.out_ch, segment_offset, reg.vcast(out, cbd.dtypes.bfloat16, mask=full_mask),
                                full_mask, pack_mode=reg.PackMode.B32_TO_B16)
            if cbd.const_expr(self.tail != 0):
                tail_mask = reg.update_mask(self.tail, elem_bits=32)[0]
                x_t = reg.vcast(reg.vload_unpack(self.x_ch, self.last_full * VL, unpack_mode=reg.UnpackMode.B16_TO_B32),
                                cbd.dtypes.float32, mask=tail_mask)
                value_t = reg.vcast(
                    reg.vload_unpack(self.value_ch, self.last_full * VL, unpack_mode=reg.UnpackMode.B16_TO_B32),
                    cbd.dtypes.float32, mask=tail_mask)
                out_t = reg.vadd(x_t, reg.vmul(gate, value_t, mask=tail_mask), mask=tail_mask)
                reg.vstore_pack(self.out_ch, self.last_full * VL, reg.vcast(out_t, cbd.dtypes.bfloat16, mask=tail_mask),
                                tail_mask, pack_mode=reg.PackMode.B32_TO_B16)
            reg.vmem_bar("vst_vld")

    @cbd.jit
    def _init_rotation_buffers(self):
        with cbd.vf(mode="simd"):
            full_mask = reg.full_mask()
            zero_reg = reg.vcast(
                reg.vdups(0.0, cbd.dtypes.float32, mask=full_mask), cbd.dtypes.bfloat16, mask=full_mask)
            reg.vstore_pack(self.x_b, 0, zero_reg, full_mask, pack_mode=reg.PackMode.B32_TO_B16)
            reg.vstore_pack(self.x_c, 0, zero_reg, full_mask, pack_mode=reg.PackMode.B32_TO_B16)
            reg.vstore_pack(self.key_b, 0, zero_reg, full_mask, pack_mode=reg.PackMode.B32_TO_B16)
            reg.vstore_pack(self.key_c, 0, zero_reg, full_mask, pack_mode=reg.PackMode.B32_TO_B16)
            reg.vstore_pack(self.value_b, 0, zero_reg, full_mask, pack_mode=reg.PackMode.B32_TO_B16)
            reg.vstore_pack(self.value_c, 0, zero_reg, full_mask, pack_mode=reg.PackMode.B32_TO_B16)

    @cbd.jit
    def _chunked_row(
        self, x_row, key_row, w_row, v_row, o_row, epsilon: cbd.dtypes.float32, clamp_value: cbd.dtypes.float32):
        """Accumulate and emit one (token, hc) row through the chunk buffers."""
        self._acc_init()
        for chunk_idx in range(self.num_chunks):
            cbd.mem_copy(self.x_ch, cbd.tile_slice(x_row, (self.chunk,), (chunk_idx,)))
            cbd.mem_copy(self.key_ch, cbd.tile_slice(key_row, (self.chunk,), (chunk_idx,)))
            cbd.mem_copy(self.weight_ch, cbd.tile_slice(w_row, (self.chunk,), (chunk_idx,)))
            if chunk_idx + 1 < self.num_chunks:
                self._acc_full_chunk()
            else:
                self._acc_last_chunk()
        self._finalize_gate(epsilon, clamp_value)
        for chunk_idx in range(self.num_chunks):
            if self.num_chunks > 1:
                cbd.mem_copy(self.x_ch, cbd.tile_slice(x_row, (self.chunk,), (chunk_idx,)))
            cbd.mem_copy(self.value_ch, cbd.tile_slice(v_row, (self.chunk,), (chunk_idx,)))
            if chunk_idx + 1 < self.num_chunks:
                self._emit_full_chunk()
                cbd.mem_copy(cbd.tile_slice(o_row, (self.chunk,), (chunk_idx,)), self.out_ch)
            else:
                self._emit_last_chunk()
                # The GM row tile only covers the valid tail extent; clip the
                # chunk-sized UB source to it so the store cannot overrun
                # into the next cache row.
                cbd.mem_copy(cbd.tile_slice(o_row, (self.chunk,), (chunk_idx,)),
                             cbd.tile_slice(self.out_ch, (self.last_gm_len,), (0,)))

    @cbd.jit
    def _load_row(self, slot, gm_x, gm_key, gm_value, gm_mask, token, hc):
        """Prefetch one row into a rotation slot, trimmed by the mask."""
        if gm_mask is None:
            cbd.mem_copy(slot[2], gm_value[token, None].flatten())
            cbd.mem_copy(slot[0], gm_x[token, hc, None].flatten())
            cbd.mem_copy(slot[1], gm_key[token, hc, None].flatten())
        else:
            masked = gm_mask[token]
            if masked != 0:
                cbd.mem_copy(slot[0], gm_x[token, hc, None].flatten())
            else:
                cbd.mem_copy(slot[2], gm_value[token, None].flatten())
                cbd.mem_copy(slot[0], gm_x[token, hc, None].flatten())
                cbd.mem_copy(slot[1], gm_key[token, hc, None].flatten())

    @cbd.jit
    def _emit_row(self, gm_out, gm_mask, gm_weight, token, hc, epsilon: cbd.dtypes.float32,
                  clamp_value: cbd.dtypes.float32, weight_resident):
        """Compute (or pass through) the bound row and store it."""
        # The UB row is padded to a multiple of VL; clip the stored source to
        # the row's valid extent so a padded tail cannot overrun the GM row.
        out_valid = cbd.tile_slice(self.out_ub, (self.dim,), (0,))
        if gm_mask is None:
            if not weight_resident:
                cbd.mem_copy(self.weight_ub, gm_weight[hc, None].flatten())
            self._compute(epsilon, clamp_value)
            cbd.mem_copy(gm_out[token, hc, None].flatten(), out_valid)
        else:
            masked = gm_mask[token]
            if masked != 0:
                cbd.mem_copy(self.out_ub, self.x_ub)
                cbd.mem_copy(gm_out[token, hc, None].flatten(), out_valid)
            else:
                if not weight_resident:
                    cbd.mem_copy(self.weight_ub, gm_weight[hc, None].flatten())
                self._compute(epsilon, clamp_value)
                cbd.mem_copy(gm_out[token, hc, None].flatten(), out_valid)

    @cbd.jit
    def _prologue(self, gm_x, gm_key, gm_value, gm_weight, gm_mask, first_token, first_hc, weight_resident):
        """Preload the first row into slot a before the pair pipeline."""
        if gm_mask is None:
            cbd.mem_copy(self.x_a, gm_x[first_token, first_hc, None].flatten())
            cbd.mem_copy(self.key_a, gm_key[first_token, first_hc, None].flatten())
            cbd.mem_copy(self.weight_ub, gm_weight[first_hc, None].flatten())
            cbd.mem_copy(self.value_a, gm_value[first_token, None].flatten())
        else:
            first_masked = gm_mask[first_token]
            if first_masked != 0:
                cbd.mem_copy(self.x_a, gm_x[first_token, first_hc, None].flatten())
                if weight_resident:
                    cbd.mem_copy(self.weight_ub, gm_weight[first_hc, None].flatten())
            else:
                cbd.mem_copy(self.x_a, gm_x[first_token, first_hc, None].flatten())
                cbd.mem_copy(self.key_a, gm_key[first_token, first_hc, None].flatten())
                cbd.mem_copy(self.weight_ub, gm_weight[first_hc, None].flatten())
                cbd.mem_copy(self.value_a, gm_value[first_token, None].flatten())

    @cbd.jit
    def _pair_step(self, gm_x, gm_key, gm_value, gm_weight, gm_out, gm_mask, row0, rows, block_num, pair_stride,
                   epsilon: cbd.dtypes.float32, clamp_value: cbd.dtypes.float32, weight_resident, s0, s1, s2, load_s0,
                   prefetch_row2, guard_row2):
        """Run one (row0, row0 + block_num) pair of the rotation pipeline.

        s0/s1/s2 are (x, key, value) buffer triples for the current row, the
        pair's second row, and the next pair's first row.  load_s0 pulls the
        current row into s0 here (remainder tail only); prefetch_row2 and
        guard_row2 control the next-pair prefetch, which is skipped or
        bounds-guarded at the pipeline tail.
        """
        row1 = row0 + block_num
        row2 = row0 + pair_stride
        token0 = row0 // self.hc_mult
        token1 = row1 // self.hc_mult
        token2 = row2 // self.hc_mult
        hc0 = row0 - token0 * self.hc_mult
        hc1 = row1 - token1 * self.hc_mult
        hc2 = row2 - token2 * self.hc_mult
        if load_s0:
            self._load_row(s0, gm_x, gm_key, gm_value, gm_mask, token0, hc0)
        if row1 < rows:
            self._load_row(s1, gm_x, gm_key, gm_value, gm_mask, token1, hc1)
        self.x_ub = s0[0]
        self.key_ub = s0[1]
        self.value_ub = s0[2]
        self.out_ub = self.out_a
        self._emit_row(gm_out, gm_mask, gm_weight, token0, hc0, epsilon, clamp_value, weight_resident)
        if prefetch_row2:
            if guard_row2:
                if row2 < rows:
                    self._load_row(s2, gm_x, gm_key, gm_value, gm_mask, token2, hc2)
            else:
                self._load_row(s2, gm_x, gm_key, gm_value, gm_mask, token2, hc2)
        if row1 < rows:
            self.x_ub = s1[0]
            self.key_ub = s1[1]
            self.value_ub = s1[2]
            self.out_ub = self.out_b
            self._emit_row(gm_out, gm_mask, gm_weight, token1, hc1, epsilon, clamp_value, weight_resident)

    @cbd.jit
    def _resident_pipeline(self, gm_x, gm_key, gm_value, gm_weight, gm_out, gm_mask, block_idx, block_num, rows,
                           epsilon: cbd.dtypes.float32, clamp_value: cbd.dtypes.float32, weight_resident):
        """Row-pair rotation pipeline over this block's rows.

        The three slots rotate (a, b, c) -> (c, a, b) -> (b, c, a) per pair,
        so the pair loop prefetches two rows ahead of the current compute.
        """
        slot_a = (self.x_a, self.key_a, self.value_a)
        slot_b = (self.x_b, self.key_b, self.value_b)
        slot_c = (self.x_c, self.key_c, self.value_c)
        first_row = block_idx
        pair_stride = 2 * block_num
        pairs = (rows - first_row + pair_stride - 1) // pair_stride
        first_token = first_row // self.hc_mult
        first_hc = first_row - first_token * self.hc_mult
        self._prologue(gm_x, gm_key, gm_value, gm_weight, gm_mask, first_token, first_hc, weight_resident)
        n_groups = pairs // PAIRS_PER_GROUP
        for group_idx in range(n_groups):
            base = first_row + group_idx * PAIRS_PER_GROUP * pair_stride
            self._pair_step(gm_x, gm_key, gm_value, gm_weight, gm_out, gm_mask, base, rows, block_num, pair_stride,
                            epsilon, clamp_value, weight_resident, slot_a, slot_b, slot_c, False, True, False)
            self._pair_step(gm_x, gm_key, gm_value, gm_weight, gm_out, gm_mask, base + pair_stride, rows, block_num,
                            pair_stride, epsilon, clamp_value, weight_resident, slot_c, slot_a, slot_b, False, True,
                            False)
            self._pair_step(gm_x, gm_key, gm_value, gm_weight, gm_out, gm_mask,
                            base + (PAIRS_PER_GROUP - 1) * pair_stride, rows, block_num, pair_stride, epsilon,
                            clamp_value, weight_resident, slot_b, slot_c, slot_a, False, True, True)
        rem = pairs - PAIRS_PER_GROUP * n_groups
        if rem >= 1:
            base = first_row + n_groups * PAIRS_PER_GROUP * pair_stride
            self._pair_step(gm_x, gm_key, gm_value, gm_weight, gm_out, gm_mask, base, rows, block_num, pair_stride,
                            epsilon, clamp_value, weight_resident, slot_a, slot_b, slot_c, False, False, False)
            if rem >= 2:
                self._pair_step(gm_x, gm_key, gm_value, gm_weight, gm_out, gm_mask, base + pair_stride, rows, block_num,
                                pair_stride, epsilon, clamp_value, weight_resident, slot_c, slot_a, slot_b, True, False,
                                False)

    def __call__(self, gm_x: cbd.Tensor, gm_key: cbd.Tensor, gm_value: cbd.Tensor, gm_weight: cbd.Tensor,
                 gm_out: cbd.Tensor, epsilon: cbd.dtypes.float32, clamp_value: cbd.dtypes.float32,
                 gm_mask: cbd.Tensor | None = None):
        block_idx = cbd.get_block_idx()
        block_num = cbd.get_block_num()
        rows = self.total_tokens * self.hc_mult
        if cbd.const_expr(self.chunked):
            for token_idx in range(block_idx, self.total_tokens, block_num):
                for hc_idx in cbd.range(cbd.dtypes.int64(0), cbd.dtypes.int64(self.hc_mult), cbd.dtypes.int64(1)):
                    if gm_mask is None:
                        x_row = gm_x[token_idx, hc_idx, None].flatten()
                        key_row = gm_key[token_idx, hc_idx, None].flatten()
                        w_row = gm_weight[hc_idx, None].flatten()
                        v_row = gm_value[token_idx, None].flatten()
                        o_row = gm_out[token_idx, hc_idx, None].flatten()
                        self._chunked_row(x_row, key_row, w_row, v_row, o_row, epsilon, clamp_value)
                    else:
                        masked = gm_mask[token_idx]
                        if masked != 0:
                            x_row = gm_x[token_idx, hc_idx, None].flatten()
                            o_row = gm_out[token_idx, hc_idx, None].flatten()
                            for chunk_idx in range(self.num_chunks):
                                cbd.mem_copy(self.x_ch, cbd.tile_slice(x_row, (self.chunk,), (chunk_idx,)))
                                if chunk_idx + 1 < self.num_chunks:
                                    cbd.mem_copy(cbd.tile_slice(o_row, (self.chunk,), (chunk_idx,)), self.x_ch)
                                else:
                                    cbd.mem_copy(cbd.tile_slice(o_row, (self.chunk,), (chunk_idx,)),
                                                 cbd.tile_slice(self.x_ch, (self.last_gm_len,), (0,)))
                        else:
                            x_row = gm_x[token_idx, hc_idx, None].flatten()
                            key_row = gm_key[token_idx, hc_idx, None].flatten()
                            w_row = gm_weight[hc_idx, None].flatten()
                            v_row = gm_value[token_idx, None].flatten()
                            o_row = gm_out[token_idx, hc_idx, None].flatten()
                            self._chunked_row(x_row, key_row, w_row, v_row, o_row, epsilon, clamp_value)
            return
        self._init_rotation_buffers()
        if block_num % self.hc_mult == 0:
            self._resident_pipeline(gm_x, gm_key, gm_value, gm_weight, gm_out, gm_mask, block_idx, block_num, rows,
                                    epsilon, clamp_value, True)
        else:
            self._resident_pipeline(gm_x, gm_key, gm_value, gm_weight, gm_out, gm_mask, block_idx, block_num, rows,
                                    epsilon, clamp_value, False)


class EngramGate:
    """Host-side CANNBot-DSL launcher for one static Engram shape."""

    def __init__(self, eps: float, clamp_value: float, dim: int = 5120, hc_mult: int = 4, max_blocks: int = 0):
        self.dim = int(dim)
        self.hc_mult = int(hc_mult)
        self.eps = float(eps)
        self.clamp_value = float(clamp_value)
        if max_blocks <= 0:
            raise ValueError("max_blocks is required: pass the device vector core count "
                             "(e.g. from engram_gate, which queries it automatically)")
        self.max_blocks = int(max_blocks)

    @cbd.host
    def run(self, gm_x, gm_key, gm_value, gm_weight, gm_out, mask: cbd.Tensor | None = None):
        total_tokens = gm_x.shape[0]
        if cbd.const_expr(len(gm_x.shape) != 3 or gm_x.shape[1] != self.hc_mult or gm_x.shape[2] != self.dim):
            raise ValueError(f"x must have shape [T, {self.hc_mult}, {self.dim}] to match this EngramGate instance")
        if cbd.const_expr(tuple(gm_key.shape) != tuple(gm_x.shape) or tuple(gm_out.shape) != tuple(gm_x.shape)
                          or tuple(gm_value.shape) != (total_tokens, self.dim)
                          or tuple(gm_weight.shape) != (self.hc_mult, self.dim)):
            raise ValueError("key and out must match x; value must have shape "
                             f"[{total_tokens}, {self.dim}]; weight must have shape " f"[{self.hc_mult}, {self.dim}]")
        if cbd.const_expr(mask is not None and mask.shape[0] != total_tokens):
            raise ValueError(f"mask must have shape [{total_tokens}] to match x")
        rows = total_tokens * self.hc_mult
        block_num = min(self.max_blocks, rows)
        op = EngramGateKernel(total_tokens, self.hc_mult, self.dim)
        if mask is not None:
            op[block_num](gm_x, gm_key, gm_value, gm_weight, gm_out, self.eps, self.clamp_value, mask)
        else:
            op[block_num](gm_x, gm_key, gm_value, gm_weight, gm_out, self.eps, self.clamp_value)

    def __call__(self, x, key, value, weight, image_mask=None):
        return engram_gate(x, key, value, weight, image_mask=image_mask, eps=self.eps, clamp_value=self.clamp_value)


_RUN_CALLABLE_CACHE = {}


def _validate_engram_gate_inputs(x, key, value, weight, image_mask):
    """Validate the public entry contract in one pass.

    Returns ``(lead, hc_mult, dim, total_tokens)`` with the leading dims that
    flatten into tokens.
    """
    if x.ndim < 2:
        raise ValueError("x must have shape [..., hc_mult, dim] with ndim >= 2")
    if x.ndim == 2:
        lead = x.shape[:-1]
        hc_mult = 1
    else:
        lead = x.shape[:-2]
        hc_mult = int(x.shape[-2])
    dim = int(x.shape[-1])
    total_tokens = 1
    for size in lead:
        total_tokens *= int(size)
    if total_tokens <= 0 or hc_mult <= 0 or dim <= 0:
        raise ValueError("x dimensions must be positive")
    if tuple(key.shape) != tuple(x.shape):
        raise ValueError("key must have the same shape as x")
    if tuple(value.shape) != tuple(lead) + (dim,):
        raise ValueError(f"value must have shape {tuple(lead) + (dim,)}")
    if tuple(weight.shape) != (hc_mult, dim):
        raise ValueError(f"weight must have shape {(hc_mult, dim)}")
    if (x.dtype, key.dtype, value.dtype, weight.dtype) != (torch.bfloat16, torch.bfloat16, torch.bfloat16,
        torch.float32,):
        raise TypeError("x, key and value must be bfloat16 and weight must be float32")
    tensors = (x, key, value, weight)
    if any(not tensor.is_contiguous() for tensor in tensors):
        raise ValueError("x, key, value and weight must be contiguous")
    if any(tensor.device != x.device for tensor in tensors[1:]):
        raise ValueError("all inputs must be on the same device")
    if image_mask is not None:
        if tuple(image_mask.shape) != tuple(lead) or image_mask.dtype != torch.bool:
            raise ValueError(f"image_mask must be bool with shape {tuple(lead)}")
        if image_mask.device != x.device:
            raise ValueError("image_mask must be on the same device as x")
        if not image_mask.is_contiguous():
            raise ValueError("image_mask must be contiguous")
    return lead, hc_mult, dim, total_tokens


def _get_run_callable(eps, clamp_value, dim, hc_mult, max_blocks, total_tokens, has_mask):
    """Return a cached compiled launcher; each specialization compiles once.

    eps/clamp_value are baked into the instance at compile time, so they are
    part of the cache key.  Repeated calls reuse the compiled artifact and
    launch directly instead of re-tracing the @host entry.

    The mask ABI is uint8: 0.8.0 cannot lower an i1 GM point load, and the
    public entry reinterprets the bool torch mask as uint8 without a copy.
    """
    key = (eps, clamp_value, dim, hc_mult, max_blocks, total_tokens, has_mask)
    fn = _RUN_CALLABLE_CACHE.get(key)
    if fn is None:
        specs = (cbd.TensorSpec((total_tokens, hc_mult, dim), cbd.dtypes.bfloat16),
                 cbd.TensorSpec((total_tokens, hc_mult, dim), cbd.dtypes.bfloat16),
                 cbd.TensorSpec((total_tokens, dim), cbd.dtypes.bfloat16),
                 cbd.TensorSpec((hc_mult, dim), cbd.dtypes.float32),
                 cbd.TensorSpec((total_tokens, hc_mult, dim), cbd.dtypes.bfloat16),)
        if has_mask:
            specs = specs + (cbd.TensorSpec((total_tokens,), cbd.dtypes.uint8),)
        fn = cbd.compile(EngramGate(eps, clamp_value, dim, hc_mult, max_blocks).run, *specs)
        _RUN_CALLABLE_CACHE[key] = fn
    return fn


def engram_gate(x: torch.Tensor, key: torch.Tensor, value: torch.Tensor, weight: torch.Tensor,
                image_mask: torch.Tensor | None = None, *, eps: float = 1.0e-6, clamp_value: float = 1.0e-6
                ) -> torch.Tensor:
    """Apply the Engram gate and return a BF16 residual tensor.

    ``x``/``key`` accept any ndim >= 2: the last dim is ``dim``, the
    second-to-last is ``hc_mult`` (a 2-D input means ``hc_mult == 1``), and
    all leading dims flatten into tokens. ``value`` and ``image_mask`` follow
    the leading dims; the output keeps ``x``'s shape.
    """
    lead, hc_mult, dim, total_tokens = _validate_engram_gate_inputs(x, key, value, weight, image_mask)

    out = torch.empty_like(x)
    if x.ndim == 3:
        x3, key3, value2, out3, mask1 = x, key, value, out, image_mask
    elif x.ndim == 2:
        x3 = x.view(total_tokens, hc_mult, dim)
        key3 = key.view(total_tokens, hc_mult, dim)
        value2 = value
        out3 = out.view(total_tokens, hc_mult, dim)
        mask1 = image_mask
    else:
        x3 = x.flatten(0, -3)
        key3 = key.flatten(0, -3)
        value2 = value.flatten(0, -2)
        out3 = out.flatten(0, -3)
        mask1 = image_mask.flatten() if image_mask is not None else None
    max_blocks = _vector_core_count()
    fn = _get_run_callable(eps, clamp_value, dim, hc_mult, max_blocks, total_tokens, mask1 is not None)
    if mask1 is not None:
        # Zero-copy reinterpret: bool and uint8 share the one-byte layout.
        fn(x3, key3, value2, weight, out3, mask1.view(torch.uint8))
    else:
        fn(x3, key3, value2, weight, out3)
    return out


@cbd.aot.export("engram_gate")
def export_engram_gate():
    """Compile the default model profiles without NPU execution.

    ``total_tokens`` enters the compiled program (tensor shapes and the
    launch grid), and ``eps``/``clamp_value``/``max_blocks`` are captured by
    the compiled host launcher, so the catalogue enumerates the default
    token count for both supported vector-core quotas and both mask ABI
    variants; other values fall back to JIT.
    ``CANNBOTDSL_DS41_PROFILES`` may replace the list with an ``engram_gate``
    array of ``{"max_blocks": int, "tokens": [int, ...], "has_mask":
    [bool, ...]}`` entries; unlisted fields keep the defaults below.
    """
    import json
    import os

    dim, hc_mult = 5120, 4
    eps, clamp_value = 1.0e-6, 1.0e-6
    default_tokens = (72,)
    default_masks = (False, True)
    entries = [{"max_blocks": 56, "tokens": default_tokens, "has_mask": default_masks},
               {"max_blocks": 64, "tokens": default_tokens, "has_mask": default_masks}]
    profile_path = os.environ.get("CANNBOTDSL_DS41_PROFILES")
    if profile_path:
        with open(profile_path, encoding="utf-8") as stream:
            loaded = json.load(stream).get("engram_gate")
        if loaded is not None:
            entries = loaded
    profiles = []
    for entry in entries:
        quota = int(entry.get("max_blocks", 56))
        for tokens in entry.get("tokens", default_tokens):
            for has_mask in entry.get("has_mask", default_masks):
                profiles.append((quota, int(tokens), bool(has_mask)))
    for handle in _RUN_CALLABLE_CACHE.values():
        handle.close()
    _RUN_CALLABLE_CACHE.clear()
    try:
        for max_blocks, tokens, has_mask in dict.fromkeys(profiles):
            _get_run_callable(eps, clamp_value, dim, hc_mult, max_blocks, tokens, has_mask)
    finally:
        for handle in _RUN_CALLABLE_CACHE.values():
            handle.close()
        _RUN_CALLABLE_CACHE.clear()
