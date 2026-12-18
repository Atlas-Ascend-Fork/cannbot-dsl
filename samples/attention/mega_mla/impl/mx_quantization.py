# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""UB and register MX quantization primitives shared by MLA stages."""

from dataclasses import dataclass
from cannbotdsl import RegLayout, dtypes
from cannbotdsl.lang.control_flow import range as dsl_range
from cannbotdsl.lang.jit import jit
from cannbotdsl.lang.vf import vf
from cannbotdsl.ops import reg
from cannbotdsl.types import RoundingMode

if __package__:
    from .squeeze_store import squeeze_begin, squeeze_store
else:
    from squeeze_store import squeeze_begin, squeeze_store


@dataclass(frozen=True)
class QuantBuffers:
    """Input, quantized output, scales and temporary vector storage."""

    source: object
    output: object
    scales: object
    reciprocal: object
    even: object
    odd: object


@jit
def _quant_row(buffers, num_col):
    """Quantize BF16 blocks into MXFP8 payload and one E8M0 scale per 32 values."""
    ch = num_col // 256
    with vf(mode="simd"):
        m16 = reg.create_mask("all", elem_bits=16)
        fm32 = reg.create_mask("all", elem_bits=32)
        vl16b = reg.create_mask("vl16", elem_bits=8)
        vl16u = reg.create_mask("vl16", elem_bits=16)
        _quant_scales(buffers, ch, m16, vl16b, vl16u)
        reg.vmem_bar(mode="vst_vld")
        _quant_values(buffers, ch, m16, fm32)
        reg.vmem_bar(mode="vst_vld")
        _quant_interleave(buffers, ch)


@jit
def _quant_scales(buffers, ch, m16, vl16b, vl16u):
    """Reduce BF16 exponents once to derive packed scales and reciprocal factors."""
    em = reg.vdups(32640, dtypes.uint16, mask=m16)
    c8 = reg.vdups(8, dtypes.uint16, mask=m16)
    c262 = reg.vdups(262, dtypes.uint16, mask=m16)
    idx = reg.varange(0, dtypes.uint8)
    one = reg.vdups(1, dtypes.uint8, mask=vl16b)
    even_mask = reg.veqs(reg.vbitwise_and(idx, one, mask=vl16b), 0, mask=vl16b)
    ureg_s = squeeze_begin(buffers.scales)
    for chunk in dsl_range(0, ch, 1):
        x0, x1 = reg.vload_deinterleave(buffers.source, chunk * 256)
        a0 = reg.vbitwise_and(reg.vreinterpret(x0, dtypes.uint16), em, mask=m16)
        a1 = reg.vbitwise_and(reg.vreinterpret(x1, dtypes.uint16), em, mask=m16)
        m = reg.vmax(a0, a1, mask=m16)
        gm = reg.vreduce_max_datablock(m, mask=m16)
        e = reg.vmaxs(reg.vshr(gm, 7, mask=m16), 8, mask=m16)
        sb = reg.vsub(e, c8, mask=m16)
        sb8 = reg.vcast(sb, dtypes.uint8, mask=m16, reg_layout=RegLayout.ZERO)
        squeeze_store(buffers.scales, 0, sb8, ureg_s, mask=even_mask)
        rev = reg.vshl(reg.vsub(c262, e, mask=m16), 7, mask=m16)
        rev = reg.vselect(
            reg.vdups(0, dtypes.uint16, mask=m16),
            rev,
            cond_mask=reg.veqs(e, 8, mask=m16),
        )
        dup, _ = reg.vinterleave(rev, rev)
        reg.vstore(buffers.reciprocal, chunk * 16, dup, vl16u)
    reg.vsqueeze_and_storeunalign_finalize(buffers.scales, 0, ureg_s)


@jit
def _quant_values(buffers, ch, m16, fm32):
    """Apply group reciprocals and saturating E4M3 casts while preserving lane order."""
    for chunk in dsl_range(0, ch, 1):
        for half in range(2):
            off = chunk * 256 + half * 128
            xv = reg.vload(buffers.source, off)
            rs = reg.vload_broadcast(
                buffers.reciprocal, chunk * 16 + half * 8, mode="datablock"
            )
            rbf = reg.vreinterpret(rs, dtypes.bfloat16)
            y = reg.vmul(xv, rbf, mask=m16)
            yz = reg.vcast(y, dtypes.float32, mask=m16, reg_layout=RegLayout.ZERO)
            yo = reg.vcast(y, dtypes.float32, mask=m16, reg_layout=RegLayout.ONE)
            qz = reg.vcast(
                yz,
                dtypes.float8_e4m3fn,
                mask=fm32,
                reg_layout=RegLayout.ZERO,
                saturate=True,
            )
            qo = reg.vcast(
                yo,
                dtypes.float8_e4m3fn,
                mask=fm32,
                reg_layout=RegLayout.ZERO,
                saturate=True,
            )
            reg.vstore_pack(
                buffers.even,
                chunk * 128 + half * 64,
                qz,
                fm32,
                pack_mode=reg.PackMode.B32_TO_B8,
            )
            reg.vstore_pack(
                buffers.odd,
                chunk * 128 + half * 64,
                qo,
                fm32,
                pack_mode=reg.PackMode.B32_TO_B8,
            )


@jit
def _quant_interleave(buffers, ch):
    """One pair of 256-byte registers interleaves two 256-element chunks."""
    # The unmasked store always writes 512 bytes. Callers pad the final pair
    # and copy only the active prefix to GM.
    for pair in dsl_range(0, (ch + 1) // 2, 1):
        qz8 = reg.vload(buffers.even, pair * 256)
        qo8 = reg.vload(buffers.odd, pair * 256)
        reg.vstore_interleave(buffers.output, pair * 512, qz8, qo8, width="b8")


@jit
def fp32_mx_scales(maxima, exponent_twice, mask):
    """Return scale bytes and reciprocals, preserving independent-row issue order."""
    scales = []
    reciprocals = []
    for maximum in maxima:
        scales.append(
            reg.vmaxs(
                reg.vadds(
                    reg.vreinterpret(
                        reg.vshr(
                            reg.vreinterpret(maximum, dtypes.uint32), 23, mask=mask
                        ),
                        dtypes.int32,
                    ),
                    -8,
                    mask=mask,
                ),
                0,
                mask=mask,
            )
        )
    for scale in scales:
        reciprocals.append(
            reg.vdup(
                reg.vreinterpret(
                    reg.vshl(reg.vsub(exponent_twice, scale, mask=mask), 23, mask=mask),
                    dtypes.float32,
                ),
                mask=mask,
            )
        )
    return scales, reciprocals


@jit
def store_bf16_rn(destination, offset, value, mask):
    """Store one FP32 register at an existing BF16 round-to-nearest boundary."""
    rounded = reg.vcast(
        value,
        dtypes.bfloat16,
        mask=mask,
        rounding=RoundingMode.RN,
        reg_layout=RegLayout.ZERO,
    )
    reg.vstore_pack(
        destination, offset, rounded, mask, pack_mode=reg.PackMode.B32_TO_B16
    )
