# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


"""Pure Vector math for MX quantization, SwiGLU and owner combine."""

from cannbotdsl import (
    Constexpr,
    dtypes,
    jit,
)
from cannbotdsl import range as dsl_range
from cannbotdsl.tensor import make_layout, from_tensor
from cannbotdsl.lang import const_expr, vf
from cannbotdsl.ops import reg
from .layout import (
    FP32_VECTOR_LANES,
    FRAGMENT_ROWS,
    ROUTED_HIDDEN,
    TILE_N,
    UINT32_BYTES,
    TOKEN_TRAILER_HEADER_BYTES,
    SCALE_SCRATCH_STRIDE_WORDS,
    MX_GROUP_ELEMENTS,
    FP32_ELEMENT_BITS,
    FP32_ABS_MASK,
    MX_SCALE_ROUNDING_BIAS,
    MX_EXPONENT_SHIFT,
    MX_FP8_EXPONENT_OFFSET,
    FP32_INF_BITS,
    MX_SPECIAL_EXPONENT,
    MX_INVERSE_EXPONENT_BIAS,
    MX_SUBNORMAL_INVERSE_BITS,
    MX_SPECIAL_INVERSE_BITS,
    WORLD_SIZE,
)
from .config import QuantConfig

PAIR_WIDTH = TILE_N // 2
PAIR_SCALES = PAIR_WIDTH // MX_GROUP_ELEMENTS
PAIR_PACKET_BYTES = 192
PAIR_SCALE_OFFSET = PAIR_WIDTH + TOKEN_TRAILER_HEADER_BYTES
PAIR_PACKET_WORDS = PAIR_PACKET_BYTES // UINT32_BYTES
BF16_SHIFT = 16
MX_GROUP_SHIFT = 5
EXPONENT_UNIT = 1 << MX_EXPONENT_SHIFT
ACTIVATION_BATCH_ROWS = 4
CACHE_WRITE = 0


@jit
def quantize_row(
    payload_words, token_bf16, scale_scratch_words, config: Constexpr[QuantConfig]
):
    """Quantize one BF16 row to MXFP8 payload and paired E8M0 scales."""
    fp8_payload = from_tensor(
        payload_words,
        dtypes.float8_e4m3fn,
        make_layout((payload_words.shape[0] * UINT32_BYTES,)),
    )
    with vf(mode="simd"):
        for group_index in range(config.hidden_size // MX_GROUP_ELEMENTS):
            mask, _ = reg.update_mask(MX_GROUP_ELEMENTS, elem_bits=FP32_ELEMENT_BITS)
            one, _ = reg.update_mask(1, elem_bits=FP32_ELEMENT_BITS)
            input_values = reg.vcast(
                reg.vload_unpack(
                    token_bf16,
                    group_index * MX_GROUP_ELEMENTS,
                    unpack_mode=reg.UnpackMode.B16_TO_B32,
                ),
                dtypes.float32,
                mask=mask,
            )
            input_bits = reg.vreinterpret(input_values, dtypes.uint32)
            absolute_bits = reg.vbitwise_and(
                input_bits,
                reg.vdups(dtypes.uint32(FP32_ABS_MASK), dtype=dtypes.uint32),
                mask=mask,
            )
            maximum_bits = reg.vdup(
                reg.vreduce_max(absolute_bits, mask=mask), mask=mask
            )
            # scale_alg=1: ceil(log2(amax / 448)); nonzero blocks may use E8M0 code 0.
            if const_expr(config.scale_alg == 1):
                rounded_exponent = reg.vshr(
                    reg.vadds(
                        maximum_bits, dtypes.uint32(MX_SCALE_ROUNDING_BIAS), mask=mask
                    ),
                    MX_EXPONENT_SHIFT,
                    mask=mask,
                )
                scale_exponent = reg.vsub(
                    reg.vmaxs(
                        rounded_exponent,
                        dtypes.uint32(MX_FP8_EXPONENT_OFFSET),
                        mask=mask,
                    ),
                    reg.vdups(
                        dtypes.uint32(MX_FP8_EXPONENT_OFFSET), dtype=dtypes.uint32
                    ),
                    mask=mask,
                )
            else:
                exponent = reg.vshr(maximum_bits, MX_EXPONENT_SHIFT, mask=mask)
                scale_exponent = reg.vsub(
                    reg.vmaxs(
                        exponent, dtypes.uint32(MX_FP8_EXPONENT_OFFSET), mask=mask
                    ),
                    reg.vdups(
                        dtypes.uint32(MX_FP8_EXPONENT_OFFSET), dtype=dtypes.uint32
                    ),
                    mask=mask,
                )
            zero_groups = reg.veqs(maximum_bits, dtypes.uint32(0), mask=mask)
            special_groups = reg.vges(
                maximum_bits, dtypes.uint32(FP32_INF_BITS), mask=mask
            )
            scale_exponent = reg.vselect(
                reg.vdups(dtypes.uint32(MX_SPECIAL_EXPONENT), dtype=dtypes.uint32),
                scale_exponent,
                cond_mask=special_groups,
            )
            scale_exponent = reg.vselect(
                reg.vdups(dtypes.uint32(0), dtype=dtypes.uint32),
                scale_exponent,
                cond_mask=zero_groups,
            )
            reg.vstore(
                scale_scratch_words,
                group_index * SCALE_SCRATCH_STRIDE_WORDS,
                scale_exponent,
                one,
            )
            inverse_scale_bits = reg.vshl(
                reg.vsub(
                    reg.vdups(
                        dtypes.uint32(MX_INVERSE_EXPONENT_BIAS), dtype=dtypes.uint32
                    ),
                    scale_exponent,
                    mask=mask,
                ),
                MX_EXPONENT_SHIFT,
                mask=mask,
            )
            inverse_scale_bits = reg.vselect(
                reg.vdups(
                    dtypes.uint32(MX_SUBNORMAL_INVERSE_BITS), dtype=dtypes.uint32
                ),
                inverse_scale_bits,
                cond_mask=reg.veqs(
                    scale_exponent, dtypes.uint32(MX_INVERSE_EXPONENT_BIAS), mask=mask
                ),
            )
            inverse_scale_bits = reg.vselect(
                reg.vdups(dtypes.uint32(MX_SPECIAL_INVERSE_BITS), dtype=dtypes.uint32),
                inverse_scale_bits,
                cond_mask=special_groups,
            )
            inverse_scale_bits = reg.vselect(
                reg.vdups(dtypes.uint32(0), dtype=dtypes.uint32),
                inverse_scale_bits,
                cond_mask=zero_groups,
            )
            if const_expr(config.scale_alg == 0):
                inverse_scale_bits = reg.vselect(
                    reg.vdups(dtypes.uint32(0), dtype=dtypes.uint32),
                    inverse_scale_bits,
                    cond_mask=reg.veqs(scale_exponent, dtypes.uint32(0), mask=mask),
                )
            scaled_values = reg.vmul(
                input_values,
                reg.vreinterpret(inverse_scale_bits, dtypes.float32),
                mask=mask,
            )
            scaled_bf16 = reg.vcast(scaled_values, dtypes.bfloat16, mask=mask)
            rounded_values = reg.vcast(scaled_bf16, dtypes.float32, mask=mask)
            fp8_values = reg.vcast(
                rounded_values, dtypes.float8_e4m3fn, mask=mask, saturate=True
            )
            reg.vstore_pack(
                fp8_payload,
                group_index * MX_GROUP_ELEMENTS,
                fp8_values,
                mask,
                pack_mode=reg.PackMode.B32_TO_B8,
            )
    payload_bytes = from_tensor(
        payload_words,
        dtypes.uint8,
        make_layout((payload_words.shape[0] * UINT32_BYTES,)),
    )
    with vf(mode="simd"):
        for start in range(
            0, config.hidden_size // MX_GROUP_ELEMENTS, FP32_VECTOR_LANES
        ):
            mask, _ = reg.update_mask(
                min(FP32_VECTOR_LANES, config.hidden_size // MX_GROUP_ELEMENTS - start),
                elem_bits=FP32_ELEMENT_BITS,
            )
            indices = reg.vmuls(
                reg.varange(dtypes.uint32(start), dtypes.uint32),
                dtypes.uint32(SCALE_SCRATCH_STRIDE_WORDS),
                mask=mask,
            )
            values = reg.vgather(scale_scratch_words, indices, mask=mask)
            reg.vstore_pack(
                payload_bytes,
                config.hidden_size + TOKEN_TRAILER_HEADER_BYTES + start,
                values,
                mask,
                pack_mode=reg.PackMode.B32_TO_B8,
            )


@jit
def swiglu_row(
    gate_up,
    output,
    smooth,
    width: Constexpr[int],
    clamp: Constexpr[float],
    routed: Constexpr[bool],
    has_smooth: Constexpr[bool],
):
    """One BF16 row, continuous gate/up halves, exact BF16 conversion boundaries."""
    with vf(mode="simd"):
        for col in range(0, width, FP32_VECTOR_LANES):
            mask = reg.full_mask()
            gate = reg.vcast(
                reg.vload_unpack(gate_up, col, unpack_mode=reg.UnpackMode.B16_TO_B32),
                dtypes.float32,
                mask=mask,
            )
            up = reg.vcast(
                reg.vload_unpack(
                    gate_up, width + col, unpack_mode=reg.UnpackMode.B16_TO_B32
                ),
                dtypes.float32,
                mask=mask,
            )
            if const_expr(routed):
                gate = reg.vmins(gate, dtypes.float32(clamp), mask=mask)
                up = reg.vmaxs(
                    reg.vmins(up, dtypes.float32(clamp), mask=mask),
                    dtypes.float32(-clamp),
                    mask=mask,
                )
            denominator = reg.vadds(
                reg.vexp(reg.vneg(gate, mask=mask), mask=mask),
                dtypes.float32(1.0),
                mask=mask,
            )
            value = reg.vmul(reg.vdiv(gate, denominator, mask=mask), up, mask=mask)
            narrow = reg.vcast(value, dtypes.bfloat16, mask=mask)
            if const_expr(has_smooth):
                factor = reg.vload(smooth, col)
                value = reg.vmul(
                    reg.vcast(narrow, dtypes.float32, mask=mask), factor, mask=mask
                )
                narrow = reg.vcast(value, dtypes.bfloat16, mask=mask)
            reg.vstore_pack(
                output, col, narrow, mask, pack_mode=reg.PackMode.B32_TO_B16
            )


def _round_bf16(value, mask):
    narrow = reg.vcast(value, dtypes.bfloat16, mask=mask)
    return reg.vreinterpret(
        reg.vshl(reg.vreinterpret_lanes(narrow, dtypes.uint32), BF16_SHIFT, mask=mask),
        dtypes.float32,
    )


def _prepare(gate, up, clamp, mask, zero):
    gate = reg.vmins(
        reg.vreinterpret_lanes(gate, dtypes.float32), dtypes.float32(clamp), mask=mask
    )
    up = reg.vreinterpret_lanes(up, dtypes.float32)
    up = reg.vmaxs(
        reg.vmins(up, dtypes.float32(clamp), mask=mask),
        dtypes.float32(-clamp),
        mask=mask,
    )
    return gate, up, reg.vexp_sub(zero, gate, mask=mask)


def _activate(gate, up, exponent, mask):
    return _round_bf16(
        reg.vmul(
            reg.vdiv(
                gate, reg.vadds(exponent, dtypes.float32(1.0), mask=mask), mask=mask
            ),
            up,
            mask=mask,
        ),
        mask,
    )


def _quantize(x, mask, low_mask, high_indices, quant):
    bits = reg.vbitwise_and(
        reg.vreinterpret(x, dtypes.uint32),
        reg.vdups(dtypes.uint32(FP32_ABS_MASK), dtype=dtypes.uint32),
        mask=mask,
    )
    high = reg.vgather_reg(bits, high_indices)
    low_max = reg.vdup(reg.vreduce_max(bits, mask=low_mask), mask=mask)
    high_max = reg.vdup(reg.vreduce_max(high, mask=low_mask), mask=mask)
    maximum = reg.vselect(low_max, high_max, cond_mask=low_mask)
    if quant.scale_alg == 0:
        exponent_bits = reg.vbitwise_and(
            maximum,
            reg.vdups(dtypes.uint32(FP32_INF_BITS), dtype=dtypes.uint32),
            mask=mask,
        )
        candidate = reg.vmaxs(
            reg.vadds(
                reg.vreinterpret(exponent_bits, dtypes.int32),
                dtypes.int32(-MX_FP8_EXPONENT_OFFSET * EXPONENT_UNIT),
                mask=mask,
            ),
            dtypes.int32(0),
            mask=mask,
        )
        scale = reg.vshr(
            reg.vreinterpret(candidate, dtypes.uint32), MX_EXPONENT_SHIFT, mask=mask
        )
        invalid = reg.vges(maximum, dtypes.uint32(FP32_INF_BITS), mask=mask)
        inverse = reg.vsub(
            reg.vdups(
                dtypes.uint32(MX_INVERSE_EXPONENT_BIAS * EXPONENT_UNIT),
                dtype=dtypes.uint32,
            ),
            reg.vreinterpret(candidate, dtypes.uint32),
            mask=mask,
        )
        inverse = reg.vselect(
            reg.vdups(dtypes.uint32(0), dtype=dtypes.uint32),
            inverse,
            cond_mask=reg.veqs(candidate, dtypes.int32(0), mask=mask),
        )
        inverse = reg.vselect(
            reg.vdups(dtypes.uint32(MX_SPECIAL_INVERSE_BITS), dtype=dtypes.uint32),
            inverse,
            cond_mask=invalid,
        )
        scale = reg.vselect(
            reg.vdups(dtypes.uint32(MX_SPECIAL_EXPONENT), dtype=dtypes.uint32),
            scale,
            cond_mask=invalid,
        )
    else:
        exponent = reg.vshr(
            reg.vadds(maximum, dtypes.uint32(MX_SCALE_ROUNDING_BIAS), mask=mask),
            MX_EXPONENT_SHIFT,
            mask=mask,
        )
        scale = reg.vsub(
            reg.vmaxs(exponent, dtypes.uint32(MX_FP8_EXPONENT_OFFSET), mask=mask),
            reg.vdups(dtypes.uint32(MX_FP8_EXPONENT_OFFSET), dtype=dtypes.uint32),
            mask=mask,
        )
        scale = reg.vselect(
            reg.vdups(dtypes.uint32(MX_SPECIAL_EXPONENT), dtype=dtypes.uint32),
            scale,
            cond_mask=reg.vges(maximum, dtypes.uint32(FP32_INF_BITS), mask=mask),
        )
        scale = reg.vselect(
            reg.vdups(dtypes.uint32(0), dtype=dtypes.uint32),
            scale,
            cond_mask=reg.veqs(maximum, dtypes.uint32(0), mask=mask),
        )
        inverse = reg.vshl(
            reg.vsub(
                reg.vdups(dtypes.uint32(MX_INVERSE_EXPONENT_BIAS), dtype=dtypes.uint32),
                scale,
                mask=mask,
            ),
            MX_EXPONENT_SHIFT,
            mask=mask,
        )
        inverse = reg.vselect(
            reg.vdups(dtypes.uint32(MX_SUBNORMAL_INVERSE_BITS), dtype=dtypes.uint32),
            inverse,
            cond_mask=reg.veqs(
                scale, dtypes.uint32(MX_INVERSE_EXPONENT_BIAS), mask=mask
            ),
        )
        inverse = reg.vselect(
            reg.vdups(dtypes.uint32(MX_SPECIAL_INVERSE_BITS), dtype=dtypes.uint32),
            inverse,
            cond_mask=reg.veqs(scale, dtypes.uint32(MX_SPECIAL_EXPONENT), mask=mask),
        )
    value = _round_bf16(
        reg.vmul(x, reg.vreinterpret(inverse, dtypes.float32), mask=mask), mask
    )
    return reg.vcast(value, dtypes.float8_e4m3fn, mask=mask, saturate=True), scale


@jit
def quantize_paired_rows(
    source,
    factor,
    packets,
    valid,
    quant: Constexpr[QuantConfig],
    clamp: Constexpr[float],
    has_smooth: Constexpr[bool],
):
    """Quantize two adjacent rows into paired MXFP8 carriers."""
    q = from_tensor(
        packets, dtypes.float8_e4m3fn, make_layout((FRAGMENT_ROWS * PAIR_PACKET_BYTES,))
    )
    sf = from_tensor(
        packets, dtypes.uint8, make_layout((FRAGMENT_ROWS * PAIR_PACKET_BYTES,))
    )
    with vf(mode="simd"):
        m = reg.full_mask()
        m32, _ = reg.update_mask(MX_GROUP_ELEMENTS, elem_bits=FP32_ELEMENT_BITS)
        m4, _ = reg.update_mask(PAIR_SCALES, elem_bits=FP32_ELEMENT_BITS)
        m2, _ = reg.update_mask(2, elem_bits=FP32_ELEMENT_BITS)
        zero = reg.vdups(dtypes.float32(0), dtype=dtypes.float32)
        zero_bf16 = reg.vdups(dtypes.bfloat16(0), dtype=dtypes.bfloat16)
        indices = reg.varange(dtypes.uint32(0), dtypes.uint32)
        hi = reg.vadds(
            reg.vbitwise_and(
                indices,
                reg.vdups(dtypes.uint32(MX_GROUP_ELEMENTS - 1), dtype=dtypes.uint32),
                mask=m,
            ),
            dtypes.uint32(MX_GROUP_ELEMENTS),
            mask=m,
        )
        sf_indices = reg.vshl(
            reg.vbitwise_and(
                indices, reg.vdups(dtypes.uint32(1), dtype=dtypes.uint32), mask=m
            ),
            MX_GROUP_SHIFT,
            mask=m,
        )
        for row in dsl_range(0, valid // 2 * 2, 2):
            g0, g1 = reg.vinterleave(zero_bf16, reg.vload(source, row * TILE_N))
            u0, u1 = reg.vinterleave(
                zero_bf16, reg.vload(source, row * TILE_N + PAIR_WIDTH)
            )
            g2, g3 = reg.vinterleave(zero_bf16, reg.vload(source, (row + 1) * TILE_N))
            u2, u3 = reg.vinterleave(
                zero_bf16, reg.vload(source, (row + 1) * TILE_N + PAIR_WIDTH)
            )
            g0, u0, e0 = _prepare(g0, u0, clamp, m, zero)
            g1, u1, e1 = _prepare(g1, u1, clamp, m, zero)
            g2, u2, e2 = _prepare(g2, u2, clamp, m, zero)
            g3, u3, e3 = _prepare(g3, u3, clamp, m, zero)
            x0 = _activate(g0, u0, e0, m)
            x1 = _activate(g1, u1, e1, m)
            x2 = _activate(g2, u2, e2, m)
            x3 = _activate(g3, u3, e3, m)
            if has_smooth:
                f0 = reg.vload(factor, 0)
                f1 = reg.vload(factor, FP32_VECTOR_LANES)
                x0 = _round_bf16(reg.vmul(x0, f0, mask=m), m)
                x1 = _round_bf16(reg.vmul(x1, f1, mask=m), m)
                x2 = _round_bf16(reg.vmul(x2, f0, mask=m), m)
                x3 = _round_bf16(reg.vmul(x3, f1, mask=m), m)
            q0, s0 = _quantize(x0, m, m32, hi, quant)
            q1, s1 = _quantize(x1, m, m32, hi, quant)
            q2, s2 = _quantize(x2, m, m32, hi, quant)
            q3, s3 = _quantize(x3, m, m32, hi, quant)
            reg.vstore_pack(
                q, row * PAIR_PACKET_BYTES, q0, m, pack_mode=reg.PackMode.B32_TO_B8
            )
            reg.vstore_pack(
                q,
                row * PAIR_PACKET_BYTES + FP32_VECTOR_LANES,
                q1,
                m,
                pack_mode=reg.PackMode.B32_TO_B8,
            )
            reg.vstore_pack(
                q,
                (row + 1) * PAIR_PACKET_BYTES,
                q2,
                m,
                pack_mode=reg.PackMode.B32_TO_B8,
            )
            reg.vstore_pack(
                q,
                (row + 1) * PAIR_PACKET_BYTES + FP32_VECTOR_LANES,
                q3,
                m,
                pack_mode=reg.PackMode.B32_TO_B8,
            )
            codes0 = reg.vselect(
                reg.vgather_reg(s0, sf_indices),
                reg.vgather_reg(s1, sf_indices),
                cond_mask=m2,
            )
            codes1 = reg.vselect(
                reg.vgather_reg(s2, sf_indices),
                reg.vgather_reg(s3, sf_indices),
                cond_mask=m2,
            )
            reg.vstore_pack(
                sf,
                row * PAIR_PACKET_BYTES + PAIR_SCALE_OFFSET,
                codes0,
                m4,
                pack_mode=reg.PackMode.B32_TO_B8,
            )
            reg.vstore_pack(
                sf,
                (row + 1) * PAIR_PACKET_BYTES + PAIR_SCALE_OFFSET,
                codes1,
                m4,
                pack_mode=reg.PackMode.B32_TO_B8,
            )


@jit
def quantize_n_tile_wide(
    source,
    factor,
    packets,
    valid,
    quant: Constexpr[QuantConfig],
    clamp: Constexpr[float],
    has_smooth: Constexpr[bool],
):
    q = from_tensor(
        packets, dtypes.float8_e4m3fn, make_layout((FRAGMENT_ROWS * PAIR_PACKET_BYTES,))
    )
    bytes_out = from_tensor(
        packets, dtypes.uint8, make_layout((FRAGMENT_ROWS * PAIR_PACKET_BYTES,))
    )
    with vf(mode="simd"):
        m32, _ = reg.update_mask(MX_GROUP_ELEMENTS, elem_bits=FP32_ELEMENT_BITS)
        m64 = reg.full_mask()
        m4, _ = reg.update_mask(PAIR_SCALES, elem_bits=FP32_ELEMENT_BITS)
        indices = reg.varange(dtypes.uint32(0), dtypes.uint32)
        high_indices = reg.vadds(
            reg.vbitwise_and(
                indices,
                reg.vdups(dtypes.uint32(MX_GROUP_ELEMENTS - 1), dtype=dtypes.uint32),
                mask=m64,
            ),
            dtypes.uint32(MX_GROUP_ELEMENTS),
            mask=m64,
        )
        zero_bf16 = reg.vdups(dtypes.bfloat16(0), dtype=dtypes.bfloat16)
        for row in dsl_range(valid):
            gate_lo, gate_hi = reg.vinterleave(
                zero_bf16, reg.vload(source, row * TILE_N)
            )
            up_lo, up_hi = reg.vinterleave(
                zero_bf16, reg.vload(source, row * TILE_N + PAIR_WIDTH)
            )
            sf_codes = reg.vdups(dtypes.uint32(0), dtype=dtypes.uint32)
            for group in (0, 1):
                if const_expr(group == 0):
                    gate = reg.vreinterpret_lanes(gate_lo, dtypes.float32)
                    up = reg.vreinterpret_lanes(up_lo, dtypes.float32)
                else:
                    gate = reg.vreinterpret_lanes(gate_hi, dtypes.float32)
                    up = reg.vreinterpret_lanes(up_hi, dtypes.float32)
                gate = reg.vmins(gate, dtypes.float32(clamp), mask=m64)
                up = reg.vmaxs(
                    reg.vmins(up, dtypes.float32(clamp), mask=m64),
                    dtypes.float32(-clamp),
                    mask=m64,
                )
                denominator = reg.vadds(
                    reg.vexp_sub(
                        reg.vdups(dtypes.float32(0), dtype=dtypes.float32),
                        gate,
                        mask=m64,
                    ),
                    dtypes.float32(1.0),
                    mask=m64,
                )
                x = reg.vmul(reg.vdiv(gate, denominator, mask=m64), up, mask=m64)
                x = _round_bf16(x, m64)
                if const_expr(has_smooth):
                    f = reg.vload(factor, group * FP32_VECTOR_LANES)
                    x = _round_bf16(reg.vmul(x, f, mask=m64), m64)
                encoded, scale = _quantize(x, m64, m32, high_indices, quant)
                reg.vstore_pack(
                    q,
                    row * PAIR_PACKET_BYTES + group * FP32_VECTOR_LANES,
                    encoded,
                    m64,
                    pack_mode=reg.PackMode.B32_TO_B8,
                )
                lo_code = reg.vgather_reg(
                    scale, reg.vdups(dtypes.uint32(0), dtype=dtypes.uint32)
                )
                hi_code = reg.vgather_reg(
                    scale,
                    reg.vdups(dtypes.uint32(MX_GROUP_ELEMENTS), dtype=dtypes.uint32),
                )
                sf_codes = reg.vselect(
                    lo_code,
                    sf_codes,
                    cond_mask=reg.veqs(indices, dtypes.uint32(group * 2), mask=m4),
                )
                sf_codes = reg.vselect(
                    hi_code,
                    sf_codes,
                    cond_mask=reg.veqs(indices, dtypes.uint32(group * 2 + 1), mask=m4),
                )
            reg.vstore_pack(
                bytes_out,
                row * PAIR_PACKET_BYTES + PAIR_SCALE_OFFSET,
                sf_codes,
                m4,
                pack_mode=reg.PackMode.B32_TO_B8,
            )


@jit
def compact_partial(rows, probabilities, slots, result, count):
    with vf(mode="simd"):
        mask = reg.full_mask()
        for col in range(0, ROUTED_HIDDEN, FP32_VECTOR_LANES):
            total = reg.vdups(dtypes.float32(0), dtype=dtypes.float32)
            for row in range(count):
                index = reg.vdups(dtypes.uint32(row), dtype=dtypes.uint32)
                slot = reg.vreinterpret(
                    reg.vgather(slots, index, mask=mask), dtypes.uint32
                )
                weight = reg.vgather(probabilities, slot, mask=mask)
                value = reg.vcast(
                    reg.vload_unpack(
                        rows,
                        row * ROUTED_HIDDEN + col,
                        unpack_mode=reg.UnpackMode.B16_TO_B32,
                    ),
                    dtypes.float32,
                    mask=mask,
                )
                total = reg.vadd(total, reg.vmul(value, weight, mask=mask), mask=mask)
            reg.vstore_pack(
                result,
                col,
                reg.vcast(total, dtypes.bfloat16, mask=mask),
                mask,
                pack_mode=reg.PackMode.B32_TO_B16,
            )


@jit
def add_owner_rounded(parts, output, owner, width: Constexpr[int]):
    base = dtypes.int64(owner) * width
    with vf(mode="simd"):
        mask = reg.full_mask()
        for col in range(0, width, FP32_VECTOR_LANES):
            total = reg.vcast(
                reg.vload_unpack(output, col, unpack_mode=reg.UnpackMode.B16_TO_B32),
                dtypes.float32,
                mask=mask,
            )
            partial = reg.vcast(
                reg.vload_unpack(
                    parts, base + col, unpack_mode=reg.UnpackMode.B16_TO_B32
                ),
                dtypes.float32,
                mask=mask,
            )
            value = reg.vcast(
                reg.vadd(total, partial, mask=mask), dtypes.bfloat16, mask=mask
            )
            reg.vstore_pack(output, col, value, mask, pack_mode=reg.PackMode.B32_TO_B16)


@jit
def combine_owner_row(parts, output, source_rank, width: Constexpr[int]):
    with vf(mode="simd"):
        mask = reg.full_mask()
        zero = reg.vcast(
            reg.vdups(dtypes.float32(0.0), dtype=dtypes.float32),
            dtypes.bfloat16,
            mask=mask,
        )
        for col in range(0, width, FP32_VECTOR_LANES):
            reg.vstore_pack(output, col, zero, mask, pack_mode=reg.PackMode.B32_TO_B16)
    add_owner_rounded(parts, output, source_rank, width)
    for owner in range(WORLD_SIZE):
        if owner != source_rank:
            add_owner_rounded(parts, output, owner, width)
