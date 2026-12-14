# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


# fmt: off

"""Window FP8 and compressed FP4 cache decoding with stored BF16 scales.

FP8 uses E4M3FN values; FP4 uses packed E2M1 values. Both gather FP32 scale
bit patterns through uint32 registers and return decoded BF16 records.
"""

import cannbotdsl as cbd
import cannbotdsl.reg as reg


class Fp8CacheDecoder:
    @cbd.jit
    def decode(self, data, dst, row, base):
        scale_data = cbd.from_tensor(data, cbd.dtypes.bfloat16, cbd.make_layout((data.shape[0], data.shape[1] // 2)))
        with cbd.vf(mode="simd"):
            m32 = reg.full_mask(elem_bits=32)
            m8 = reg.full_mask(elem_bits=8)
            groups = reg.vshr(reg.varange(0, cbd.dtypes.uint32), 5, mask=m32)
            sb = reg.vcast(reg.vload_unpack(scale_data, row * (data.shape[1] // 2) + (base + 512) // 2,
                           unpack_mode=reg.UnpackMode.B16_TO_B32), cbd.dtypes.float32, mask=m32)
            for c in range(0, 8, 2):
                b0 = reg.vload_unpack(data, row * data.shape[1] + base + c * 64, unpack_mode=reg.UnpackMode.B8_TO_B32)
                b1 = reg.vload_unpack(
                    data, row * data.shape[1] + base + (c + 1) * 64, unpack_mode=reg.UnpackMode.B8_TO_B32)
                s0 = reg.vreinterpret(
                    reg.vgather_reg(reg.vreinterpret(sb, cbd.dtypes.uint32), reg.vadds(groups, c * 2, mask=m32)),
                    cbd.dtypes.float32)
                s1 = reg.vreinterpret(
                    reg.vgather_reg(reg.vreinterpret(sb, cbd.dtypes.uint32), reg.vadds(groups, (c + 1) * 2, mask=m32)),
                    cbd.dtypes.float32)
                f0 = reg.vcast(reg.vreinterpret_lanes(b0, cbd.dtypes.float8_e4m3fn), cbd.dtypes.float32, mask=m8,
                               reg_layout=cbd.RegLayout.ZERO)
                f1 = reg.vcast(reg.vreinterpret_lanes(b1, cbd.dtypes.float8_e4m3fn), cbd.dtypes.float32, mask=m8,
                               reg_layout=cbd.RegLayout.ZERO)
                f0 = reg.vmul(f0, s0, mask=m32)
                f1 = reg.vmul(f1, s1, mask=m32)
                o0 = reg.vcast(f0, cbd.dtypes.bfloat16, mask=m32, reg_layout=cbd.RegLayout.ZERO)
                o1 = reg.vcast(f1, cbd.dtypes.bfloat16, mask=m32, reg_layout=cbd.RegLayout.ZERO)
                reg.vstore_pack(dst, row * 512 + c * 64, o0, m32, pack_mode=reg.PackMode.B32_TO_B16)
                reg.vstore_pack(dst, row * 512 + (c + 1) * 64, o1, m32, pack_mode=reg.PackMode.B32_TO_B16)
            reg.vmem_bar("vst_vld")


class Fp4CacheDecoder:
    def __init__(self, unroll=2, *, native_bf16_scales=False):
        if unroll not in (1, 2, 4):
            raise ValueError("unroll must be 1, 2 or 4")
        self.unroll = unroll
        self.native_bf16_scales = native_bf16_scales

    @cbd.jit
    def decode(self, data_ub, dst_ub, row):
        if self.unroll == 1:
            self.decode_unroll_1(data_ub, dst_ub, row)
        elif self.unroll == 2:
            self.decode_unroll_2(data_ub, dst_ub, row)
        else:
            self.decode_unroll_4(data_ub, dst_ub, row)

    @cbd.jit
    def _prepare_scales(self, data_ub, row):
        """Prepare shared scale registers inside the caller SIMD scope."""
        scale_data = cbd.from_tensor(
            data_ub, cbd.dtypes.bfloat16, cbd.make_layout((data_ub.shape[0], data_ub.shape[1] // 2)))
        m32 = reg.full_mask(elem_bits=32)
        if cbd.const_expr(self.native_bf16_scales):
            sb = reg.vcast(reg.vload_unpack(
                           scale_data, row * (data_ub.shape[1] // 2) + 128, unpack_mode=reg.UnpackMode.B16_TO_B32),
                           cbd.dtypes.float32, mask=m32)
        else:
            sb = reg.vload_unpack(data_ub, row * data_ub.shape[1] + 256, unpack_mode=reg.UnpackMode.B8_TO_B32)
            scale_idx = reg.vshl(
                reg.vbitwise_and(
                reg.varange(0, cbd.dtypes.uint32), reg.vdups(31, cbd.dtypes.uint32, mask=m32), mask=m32), 1, mask=m32)
            low = reg.vgather_reg(sb, scale_idx)
            high = reg.vgather_reg(sb, reg.vadds(scale_idx, 1, mask=m32))
            sb = reg.vreinterpret(reg.vbitwise_or(reg.vshl(low, 16, mask=m32), reg.vshl(high, 24, mask=m32), mask=m32),
                                  cbd.dtypes.float32)
        groups = reg.vshr(reg.varange(0, cbd.dtypes.uint32), 3, mask=m32)
        return sb, groups

    @cbd.jit
    def decode_unroll_1(self, data_ub, dst_ub, row):
        with cbd.vf(mode="simd"):
            m32 = reg.full_mask(elem_bits=32)
            m8 = reg.full_mask(elem_bits=8)
            m16 = reg.full_mask(elem_bits=16)
            sb, groups = self._prepare_scales(data_ub, row)
            for c in range(0, 4, 1):
                b0 = reg.vload_unpack(
                    data_ub, row * data_ub.shape[1] + (c + 0) * 64, unpack_mode=reg.UnpackMode.B8_TO_B32)
                s0 = reg.vreinterpret(
                    reg.vgather_reg(reg.vreinterpret(sb, cbd.dtypes.uint32), reg.vadds(groups, (c + 0) * 8, mask=m32)),
                    cbd.dtypes.float32)
                h0 = reg.vcast(reg.vreinterpret_lanes(b0, cbd.dtypes.fp4x2_e2m1), cbd.dtypes.bfloat16, mask=m8,
                               reg_layout=cbd.RegLayout.ZERO)
                e0 = reg.vcast(h0, cbd.dtypes.float32, mask=m16, reg_layout=cbd.RegLayout.ZERO)
                o0 = reg.vcast(h0, cbd.dtypes.float32, mask=m16, reg_layout=cbd.RegLayout.ONE)
                e0 = reg.vmul(e0, s0, mask=m32)
                o0 = reg.vmul(o0, s0, mask=m32)
                a0, z0 = reg.vinterleave(e0, o0)
                a0 = reg.vcast(a0, cbd.dtypes.bfloat16, mask=m32, reg_layout=cbd.RegLayout.ZERO)
                z0 = reg.vcast(z0, cbd.dtypes.bfloat16, mask=m32, reg_layout=cbd.RegLayout.ZERO)
                reg.vstore_pack(dst_ub, row * 512 + (c + 0) * 128, a0, m32, pack_mode=reg.PackMode.B32_TO_B16)
                reg.vstore_pack(dst_ub, row * 512 + (c + 0) * 128 + 64, z0, m32, pack_mode=reg.PackMode.B32_TO_B16)
            reg.vmem_bar("vst_vld")

    @cbd.jit
    def decode_unroll_2(self, data_ub, dst_ub, row):
        with cbd.vf(mode="simd"):
            m32 = reg.full_mask(elem_bits=32)
            m8 = reg.full_mask(elem_bits=8)
            m16 = reg.full_mask(elem_bits=16)
            sb, groups = self._prepare_scales(data_ub, row)
            for c in range(0, 4, 2):
                b0 = reg.vload_unpack(
                    data_ub, row * data_ub.shape[1] + (c + 0) * 64, unpack_mode=reg.UnpackMode.B8_TO_B32)
                b1 = reg.vload_unpack(
                    data_ub, row * data_ub.shape[1] + (c + 1) * 64, unpack_mode=reg.UnpackMode.B8_TO_B32)
                s0 = reg.vreinterpret(
                    reg.vgather_reg(reg.vreinterpret(sb, cbd.dtypes.uint32), reg.vadds(groups, (c + 0) * 8, mask=m32)),
                    cbd.dtypes.float32)
                s1 = reg.vreinterpret(
                    reg.vgather_reg(reg.vreinterpret(sb, cbd.dtypes.uint32), reg.vadds(groups, (c + 1) * 8, mask=m32)),
                    cbd.dtypes.float32)
                h0 = reg.vcast(reg.vreinterpret_lanes(b0, cbd.dtypes.fp4x2_e2m1), cbd.dtypes.bfloat16, mask=m8,
                               reg_layout=cbd.RegLayout.ZERO)
                h1 = reg.vcast(reg.vreinterpret_lanes(b1, cbd.dtypes.fp4x2_e2m1), cbd.dtypes.bfloat16, mask=m8,
                               reg_layout=cbd.RegLayout.ZERO)
                e0 = reg.vcast(h0, cbd.dtypes.float32, mask=m16, reg_layout=cbd.RegLayout.ZERO)
                e1 = reg.vcast(h1, cbd.dtypes.float32, mask=m16, reg_layout=cbd.RegLayout.ZERO)
                o0 = reg.vcast(h0, cbd.dtypes.float32, mask=m16, reg_layout=cbd.RegLayout.ONE)
                o1 = reg.vcast(h1, cbd.dtypes.float32, mask=m16, reg_layout=cbd.RegLayout.ONE)
                e0 = reg.vmul(e0, s0, mask=m32)
                e1 = reg.vmul(e1, s1, mask=m32)
                o0 = reg.vmul(o0, s0, mask=m32)
                o1 = reg.vmul(o1, s1, mask=m32)
                a0, z0 = reg.vinterleave(e0, o0)
                a1, z1 = reg.vinterleave(e1, o1)
                a0 = reg.vcast(a0, cbd.dtypes.bfloat16, mask=m32, reg_layout=cbd.RegLayout.ZERO)
                a1 = reg.vcast(a1, cbd.dtypes.bfloat16, mask=m32, reg_layout=cbd.RegLayout.ZERO)
                z0 = reg.vcast(z0, cbd.dtypes.bfloat16, mask=m32, reg_layout=cbd.RegLayout.ZERO)
                z1 = reg.vcast(z1, cbd.dtypes.bfloat16, mask=m32, reg_layout=cbd.RegLayout.ZERO)
                reg.vstore_pack(dst_ub, row * 512 + (c + 0) * 128, a0, m32, pack_mode=reg.PackMode.B32_TO_B16)
                reg.vstore_pack(dst_ub, row * 512 + (c + 0) * 128 + 64, z0, m32, pack_mode=reg.PackMode.B32_TO_B16)
                reg.vstore_pack(dst_ub, row * 512 + (c + 1) * 128, a1, m32, pack_mode=reg.PackMode.B32_TO_B16)
                reg.vstore_pack(dst_ub, row * 512 + (c + 1) * 128 + 64, z1, m32, pack_mode=reg.PackMode.B32_TO_B16)
            reg.vmem_bar("vst_vld")

    @cbd.jit
    def decode_unroll_4(self, data_ub, dst_ub, row):
        with cbd.vf(mode="simd"):
            m32 = reg.full_mask(elem_bits=32)
            m8 = reg.full_mask(elem_bits=8)
            m16 = reg.full_mask(elem_bits=16)
            sb, groups = self._prepare_scales(data_ub, row)
            for c in range(0, 4, 4):
                b0 = reg.vload_unpack(
                    data_ub, row * data_ub.shape[1] + (c + 0) * 64, unpack_mode=reg.UnpackMode.B8_TO_B32)
                b1 = reg.vload_unpack(
                    data_ub, row * data_ub.shape[1] + (c + 1) * 64, unpack_mode=reg.UnpackMode.B8_TO_B32)
                b2 = reg.vload_unpack(
                    data_ub, row * data_ub.shape[1] + (c + 2) * 64, unpack_mode=reg.UnpackMode.B8_TO_B32)
                b3 = reg.vload_unpack(
                    data_ub, row * data_ub.shape[1] + (c + 3) * 64, unpack_mode=reg.UnpackMode.B8_TO_B32)
                s0 = reg.vreinterpret(
                    reg.vgather_reg(reg.vreinterpret(sb, cbd.dtypes.uint32), reg.vadds(groups, (c + 0) * 8, mask=m32)),
                    cbd.dtypes.float32)
                s1 = reg.vreinterpret(
                    reg.vgather_reg(reg.vreinterpret(sb, cbd.dtypes.uint32), reg.vadds(groups, (c + 1) * 8, mask=m32)),
                    cbd.dtypes.float32)
                s2 = reg.vreinterpret(
                    reg.vgather_reg(reg.vreinterpret(sb, cbd.dtypes.uint32), reg.vadds(groups, (c + 2) * 8, mask=m32)),
                    cbd.dtypes.float32)
                s3 = reg.vreinterpret(
                    reg.vgather_reg(reg.vreinterpret(sb, cbd.dtypes.uint32), reg.vadds(groups, (c + 3) * 8, mask=m32)),
                    cbd.dtypes.float32)
                h0 = reg.vcast(reg.vreinterpret_lanes(b0, cbd.dtypes.fp4x2_e2m1), cbd.dtypes.bfloat16, mask=m8,
                               reg_layout=cbd.RegLayout.ZERO)
                h1 = reg.vcast(reg.vreinterpret_lanes(b1, cbd.dtypes.fp4x2_e2m1), cbd.dtypes.bfloat16, mask=m8,
                               reg_layout=cbd.RegLayout.ZERO)
                h2 = reg.vcast(reg.vreinterpret_lanes(b2, cbd.dtypes.fp4x2_e2m1), cbd.dtypes.bfloat16, mask=m8,
                               reg_layout=cbd.RegLayout.ZERO)
                h3 = reg.vcast(reg.vreinterpret_lanes(b3, cbd.dtypes.fp4x2_e2m1), cbd.dtypes.bfloat16, mask=m8,
                               reg_layout=cbd.RegLayout.ZERO)
                e0 = reg.vcast(h0, cbd.dtypes.float32, mask=m16, reg_layout=cbd.RegLayout.ZERO)
                e1 = reg.vcast(h1, cbd.dtypes.float32, mask=m16, reg_layout=cbd.RegLayout.ZERO)
                e2 = reg.vcast(h2, cbd.dtypes.float32, mask=m16, reg_layout=cbd.RegLayout.ZERO)
                e3 = reg.vcast(h3, cbd.dtypes.float32, mask=m16, reg_layout=cbd.RegLayout.ZERO)
                o0 = reg.vcast(h0, cbd.dtypes.float32, mask=m16, reg_layout=cbd.RegLayout.ONE)
                o1 = reg.vcast(h1, cbd.dtypes.float32, mask=m16, reg_layout=cbd.RegLayout.ONE)
                o2 = reg.vcast(h2, cbd.dtypes.float32, mask=m16, reg_layout=cbd.RegLayout.ONE)
                o3 = reg.vcast(h3, cbd.dtypes.float32, mask=m16, reg_layout=cbd.RegLayout.ONE)
                e0 = reg.vmul(e0, s0, mask=m32)
                e1 = reg.vmul(e1, s1, mask=m32)
                e2 = reg.vmul(e2, s2, mask=m32)
                e3 = reg.vmul(e3, s3, mask=m32)
                o0 = reg.vmul(o0, s0, mask=m32)
                o1 = reg.vmul(o1, s1, mask=m32)
                o2 = reg.vmul(o2, s2, mask=m32)
                o3 = reg.vmul(o3, s3, mask=m32)
                a0, z0 = reg.vinterleave(e0, o0)
                a1, z1 = reg.vinterleave(e1, o1)
                a2, z2 = reg.vinterleave(e2, o2)
                a3, z3 = reg.vinterleave(e3, o3)
                a0 = reg.vcast(a0, cbd.dtypes.bfloat16, mask=m32, reg_layout=cbd.RegLayout.ZERO)
                a1 = reg.vcast(a1, cbd.dtypes.bfloat16, mask=m32, reg_layout=cbd.RegLayout.ZERO)
                a2 = reg.vcast(a2, cbd.dtypes.bfloat16, mask=m32, reg_layout=cbd.RegLayout.ZERO)
                a3 = reg.vcast(a3, cbd.dtypes.bfloat16, mask=m32, reg_layout=cbd.RegLayout.ZERO)
                z0 = reg.vcast(z0, cbd.dtypes.bfloat16, mask=m32, reg_layout=cbd.RegLayout.ZERO)
                z1 = reg.vcast(z1, cbd.dtypes.bfloat16, mask=m32, reg_layout=cbd.RegLayout.ZERO)
                z2 = reg.vcast(z2, cbd.dtypes.bfloat16, mask=m32, reg_layout=cbd.RegLayout.ZERO)
                z3 = reg.vcast(z3, cbd.dtypes.bfloat16, mask=m32, reg_layout=cbd.RegLayout.ZERO)
                reg.vstore_pack(dst_ub, row * 512 + (c + 0) * 128, a0, m32, pack_mode=reg.PackMode.B32_TO_B16)
                reg.vstore_pack(dst_ub, row * 512 + (c + 0) * 128 + 64, z0, m32, pack_mode=reg.PackMode.B32_TO_B16)
                reg.vstore_pack(dst_ub, row * 512 + (c + 1) * 128, a1, m32, pack_mode=reg.PackMode.B32_TO_B16)
                reg.vstore_pack(dst_ub, row * 512 + (c + 1) * 128 + 64, z1, m32, pack_mode=reg.PackMode.B32_TO_B16)
                reg.vstore_pack(dst_ub, row * 512 + (c + 2) * 128, a2, m32, pack_mode=reg.PackMode.B32_TO_B16)
                reg.vstore_pack(dst_ub, row * 512 + (c + 2) * 128 + 64, z2, m32, pack_mode=reg.PackMode.B32_TO_B16)
                reg.vstore_pack(dst_ub, row * 512 + (c + 3) * 128, a3, m32, pack_mode=reg.PackMode.B32_TO_B16)
                reg.vstore_pack(dst_ub, row * 512 + (c + 3) * 128 + 64, z3, m32, pack_mode=reg.PackMode.B32_TO_B16)
            reg.vmem_bar("vst_vld")
