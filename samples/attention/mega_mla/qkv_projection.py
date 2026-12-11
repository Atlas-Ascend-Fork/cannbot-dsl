# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


# fmt: off

"""Variable-head Q/KV projection with split-K=2 FP32 atomic accumulation.

Standalone projection phases (mega reuses the same RMS math inside its UB
KV norm/RoPE/cache-quantization path; launch grid is selected by the caller):
  P0 AIV : device MX-quant of x                     -> x8, xs
  barrier
  P1 AIC : wq_a on blocks 0..19, wkv on blocks 20..27; M<=64,K=2560/core
  barrier
  P2 AIV : q_norm + MX-quant on qr -> qn8, qns;  kv_norm on kv -> kvn
  barrier / rewind
  P3 AIC : wq_b with baseN=256 and block-stride N scheduling -> qfull

GM fallback (D1) for every Cube->Vector and Vector->Cube handoff, with
``global_sync_all`` (AIC FIX / AIV MTE2 / MTE3 funnelled through the AIC) and
``onchip_rewind`` to reuse on-chip addresses across execution-disjoint phases.

Host ABI: callers prepare all three E4M3 FRACTAL_NZ weight roots once with
torch_npu.npu_format_cast(weight, torch_npu.Format.FRACTAL_NZ) before run();
scales are [M-or-N, K/64, 2]. A/B L1 use depth=4 (not full-K A loading),
scales depth=2, L0A/L0C depth=2. P1 L0B depth=2 (2*32 KiB); standalone P3
stays depth=1 (the enclosing mega-kernel already selects P3 depth=2).
QR/KV are distinct FP32 GM accumulators, cleared on Vector every launch.
Norm rounds the completed FP32 accumulator to BF16 in UB, then widens it to
FP32 for both reduction and normalization. KV norm output remains BF16.
"""

from __future__ import annotations

import cannbotdsl as cbd
import cannbotdsl.reg as reg


# Scalar dtype classes were replaced by canonical dtype objects in 0.5.x.
Float8E4M3FN = cbd.dtypes.float8_e4m3fn
Float8E8M0 = cbd.dtypes.float8_e8m0


if __package__:
    from .mxfp8_matmul import _as_zn_view
else:
    from mxfp8_matmul import _as_zn_view
if __package__:
    from .mxfp8_matmul import (  # noqa: E402
        L2_CACHE_DISABLE,
        Mxfp8MatmulKernel,
        get_scale_k_len)
else:
    from mxfp8_matmul import (  # noqa: E402
        L2_CACHE_DISABLE,
        Mxfp8MatmulKernel,
        get_scale_k_len)

if __package__:
    from .attention_geometry import HEAD_DIM, validate_query_heads
else:
    from attention_geometry import HEAD_DIM, validate_query_heads

HID = 5120
QLORA = 1280
KVD = 512
CUBES = 32
BN1, BK1, KL1_1, SKL1_1 = 128, 256, 512, 5120
# Legacy diagnostic fixtures import N2; variable-head kernels never use it.
N2 = 16 * HEAD_DIM
BN2, BK2, KL1_2, SKL1_2 = 256, 128, 256, 1280
GROUP = 32
VECTOR_CHUNK_ELEMENTS = 64  # Logical feature elements processed per SIMD chunk.
E4M3_ELE_EMAX = 8
E8M0_BIAS = 127
E4M3_MAX = 448.0


def _make_qa_kv_projection_matmul(n, k, m=16):
    bm = min(64, ((m + 15) // 16) * 16)
    return Mxfp8MatmulKernel(m, n, k, bm, BN1, BK1, KL1_1, HID // 2, l1_buffers=4, l0c_buffers=2, full_load=False,
                             transpose_a=False, transpose_b=True, scale_a_k_outer=False, scale_b_k_outer=False,
                             b_gm_nz=True, used_core_num=n // BN1)


def _make_query_expansion_matmul(m=16, heads=16):
    n = validate_query_heads(heads) * HEAD_DIM
    bm = min(16, m)
    return Mxfp8MatmulKernel(m, n, QLORA, bm, BN2, BK2, KL1_2, SKL1_2, l1_buffers=4, l0c_buffers=2, full_load=False,
                             transpose_a=False, transpose_b=True, scale_a_k_outer=False, scale_b_k_outer=False,
                             b_gm_nz=True, used_core_num=CUBES)


def _bind_projection_pipeline(k, c):
    for name in ("l1_a", "l1_b", "l1_scale_a", "l1_scale_b", "l0a", "l0b", "l0c"):
        setattr(k, name, c[name])


def _create_projection_pipeline(m, n, bk, kl1, skl1, l0b_depth=1):
    g = get_scale_k_len(skl1)
    return {"l1_a": cbd.RingBuffer(cbd.MemLoc.L1, Float8E4M3FN, cbd.make_layout((m, kl1)), depth=4, data_format="nz"),
            "l1_b": cbd.RingBuffer(cbd.MemLoc.L1, Float8E4M3FN, cbd.make_layout((n, kl1)), depth=4, data_format="nz"),
            "l1_scale_a": cbd.RingBuffer(cbd.MemLoc.L1, Float8E8M0, cbd.make_layout((g, m)), depth=2, data_format="nz"),
            "l1_scale_b": cbd.RingBuffer(cbd.MemLoc.L1, Float8E8M0, cbd.make_layout((g, n)), depth=2, data_format="nz"),
            "l0a": cbd.RingBuffer(cbd.MemLoc.L0A, Float8E4M3FN, cbd.make_layout((m, bk)), depth=2),
            "l0b": cbd.RingBuffer(cbd.MemLoc.L0B, Float8E4M3FN, cbd.make_layout((n, bk)), depth=l0b_depth),
            "l0c": cbd.RingBuffer(cbd.MemLoc.L0C, cbd.dtypes.float32, cbd.make_layout((m, n)), depth=2)}


class QkvProjectionKernel:
    def __init__(self, m=16, heads=16):
        self.heads = validate_query_heads(heads)
        self.q_width = self.heads * HEAD_DIM
        self.m = m
        self.m_tiles = (m + 15) // 16
        # T64 uses M64. Avoid over-wide static MX tails for short-token cases.
        self.p1_m = min(64, m)
        self.p1_m_tiles = (m + self.p1_m - 1) // self.p1_m
        self.k1 = _make_qa_kv_projection_matmul(QLORA, HID, m)
        self.k3 = _make_qa_kv_projection_matmul(KVD, HID, m)
        self.k2 = _make_query_expansion_matmul(m, self.heads)
        self.n1_blocks = QLORA // BN1
        self.n3_blocks = KVD // BN1
        self.n2_blocks = self.q_width // BN2

    # ---- P0: per-row MX quant of x (rows distributed over blocks) ----
    @cbd.jit
    def _quantize_mxfp8_rows(self, x_gm, y_gm, s_gm, block, nblk, rows, n):
        x_ub = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.bfloat16, cbd.make_layout((1, n)))
        y_ub = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.uint8, cbd.make_layout((1, n)))
        s_ub = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.uint8, cbd.make_layout((1, n // VECTOR_CHUNK_ELEMENTS, 2)))
        nc = n // VECTOR_CHUNK_ELEMENTS
        for r in range(block, rows, nblk):
            cbd.mem_copy(
                x_ub, cbd.tile_slice(x_gm, (1, n), (r, 0)), options=cbd.copy_options(l2_cache_ctl=L2_CACHE_DISABLE))
            cbd.vec_sync_all()
            with cbd.vf(mode="simd"):
                full = reg.full_mask()
                lane32 = reg.create_mask("vl32", elem_bits=32)
                high = reg.mask_not(lane32, exec_mask=full)
                zero = reg.vdups(0.0, cbd.dtypes.float32, mask=full)
                c254 = reg.vdups(2 * E8M0_BIAS, cbd.dtypes.int32, mask=full)
                for c in range(nc):
                    off = c * VECTOR_CHUNK_ELEMENTS
                    x = reg.vcast(reg.vload_unpack(x_ub, off, unpack_mode=reg.UnpackMode.B16_TO_B32),
                                  cbd.dtypes.float32, mask=full)
                    x_lo = reg.vselect(zero, x, cond_mask=high)
                    x_hi = reg.vselect(zero, x, cond_mask=lane32)
                    amax_lo = reg.vreduce_max(reg.vabs(x_lo, mask=full), mask=full)
                    amax_hi = reg.vreduce_max(reg.vabs(x_hi, mask=full), mask=full)
                    b_lo = reg.vmaxs(reg.vadds(reg.vreinterpret(
                                     reg.vshr(reg.vreinterpret(amax_lo, cbd.dtypes.uint32), 23, mask=full),
                                     cbd.dtypes.int32), -E4M3_ELE_EMAX, mask=full), 0, mask=full)
                    b_hi = reg.vmaxs(reg.vadds(reg.vreinterpret(
                                     reg.vshr(reg.vreinterpret(amax_hi, cbd.dtypes.uint32), 23, mask=full),
                                     cbd.dtypes.int32), -E4M3_ELE_EMAX, mask=full), 0, mask=full)
                    inv_lo = reg.vdup(reg.vreinterpret(
                                      reg.vshl(reg.vsub(c254, b_lo, mask=full), 23, mask=full), cbd.dtypes.float32),
                                      mask=full)
                    inv_hi = reg.vdup(reg.vreinterpret(
                                      reg.vshl(reg.vsub(c254, b_hi, mask=full), 23, mask=full), cbd.dtypes.float32),
                                      mask=full)
                    inv = reg.vselect(inv_hi, inv_lo, cond_mask=high)
                    y = reg.vmins(reg.vmaxs(reg.vmul(x, inv, mask=full), -E4M3_MAX, mask=full), E4M3_MAX, mask=full)
                    y = reg.vcast(y, cbd.dtypes.float8_e4m3fn, mask=full, reg_layout=cbd.RegLayout.ZERO)
                    reg.vstore_pack(y_ub, off, y, full, pack_mode=reg.PackMode.B32_TO_B8)
                    reg.vstore_first(s_ub, 2 * c, reg.vreinterpret_lanes(b_lo, cbd.dtypes.uint8))
                    reg.vstore_first(s_ub, 2 * c + 1, reg.vreinterpret_lanes(b_hi, cbd.dtypes.uint8))
                reg.vmem_bar("vst_vld")
            cbd.vec_sync_all()
            cbd.mem_copy(cbd.tile_slice(y_gm, (1, n), (r, 0)), y_ub)
            cbd.mem_copy(cbd.tile_slice(s_gm, (1, nc, 2), (r, 0, 0)), s_ub)
            cbd.vec_sync_all()

    # ---- P2a: RMSNorm + MX quant in one pass ----
    @cbd.jit
    def _rms_norm_quantize_query(self, h_gm, g_gm, y_gm, s_gm, block, nblk, rows, n):
        h_ub = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.float32, cbd.make_layout((1, n)))
        h_bf16_ub = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.bfloat16, cbd.make_layout((1, n)))
        g_ub = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.float32, cbd.make_layout((1, n)))
        xf_ub = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.float32, cbd.make_layout((1, n)))
        y_ub = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.uint8, cbd.make_layout((1, n)))
        s_ub = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.uint8, cbd.make_layout((1, n // VECTOR_CHUNK_ELEMENTS, 2)))
        nc = n // VECTOR_CHUNK_ELEMENTS
        cbd.mem_copy(g_ub, cbd.tile_slice(g_gm, (1, n), (0, 0)))
        for r in range(block, rows, nblk):
            cbd.mem_copy(
                h_ub, cbd.tile_slice(h_gm, (1, n), (r, 0)), options=cbd.copy_options(l2_cache_ctl=L2_CACHE_DISABLE))
            cbd.vec_sync_all()
            with cbd.vf(mode="simd"):
                full = reg.full_mask()
                lane32 = reg.create_mask("vl32", elem_bits=32)
                high = reg.mask_not(lane32, exec_mask=full)
                # r=FP32(BF16_RN(h))；平方和与归一化分子均使用 r。
                # pack/unpack 保持 64 个值连续，禁止把窄化寄存器当 FP32 重读。
                for c in range(nc):
                    rounded = reg.vcast(reg.vload(h_ub, c * VECTOR_CHUNK_ELEMENTS), cbd.dtypes.bfloat16, mask=full,
                                        rounding="rn", reg_layout=cbd.RegLayout.ZERO)
                    reg.vstore_pack(
                        h_bf16_ub, c * VECTOR_CHUNK_ELEMENTS, rounded, full, pack_mode=reg.PackMode.B32_TO_B16)
                reg.vmem_bar("vst_vld")
                acc = reg.vdups(0.0, cbd.dtypes.float32, mask=full)
                for c in range(nc):
                    xf = reg.vcast(reg.vload_unpack(
                                   h_bf16_ub, c * VECTOR_CHUNK_ELEMENTS, unpack_mode=reg.UnpackMode.B16_TO_B32),
                                   cbd.dtypes.float32, mask=full)
                    reg.vstore(xf_ub, c * VECTOR_CHUNK_ELEMENTS, xf, full)
                    acc = reg.vadd(acc, reg.vmul(xf, xf, mask=full), mask=full)
                reg.vmem_bar("vst_vld")
                mean = reg.vmuls(reg.vreduce_sum(acc, mask=full), 1.0 / n, mask=full)
                rstd = reg.vdup(reg.vdiv(reg.vdups(1.0, cbd.dtypes.float32, mask=full),
                                reg.vsqrt(reg.vadds(mean, 1.0e-20, mask=full), mask=full), mask=full), mask=full)
                zero = reg.vdups(0.0, cbd.dtypes.float32, mask=full)
                c254 = reg.vdups(2 * E8M0_BIAS, cbd.dtypes.int32, mask=full)
                for c in range(nc):
                    off = c * VECTOR_CHUNK_ELEMENTS
                    y = reg.vmul(reg.vmul(reg.vload(xf_ub, off), rstd, mask=full), reg.vload(g_ub, off), mask=full)
                    y_lo = reg.vselect(zero, y, cond_mask=high)
                    y_hi = reg.vselect(zero, y, cond_mask=lane32)
                    amax_lo = reg.vreduce_max(reg.vabs(y_lo, mask=full), mask=full)
                    amax_hi = reg.vreduce_max(reg.vabs(y_hi, mask=full), mask=full)
                    b_lo = reg.vmaxs(reg.vadds(reg.vreinterpret(
                                     reg.vshr(reg.vreinterpret(amax_lo, cbd.dtypes.uint32), 23, mask=full),
                                     cbd.dtypes.int32), -E4M3_ELE_EMAX, mask=full), 0, mask=full)
                    b_hi = reg.vmaxs(reg.vadds(reg.vreinterpret(
                                     reg.vshr(reg.vreinterpret(amax_hi, cbd.dtypes.uint32), 23, mask=full),
                                     cbd.dtypes.int32), -E4M3_ELE_EMAX, mask=full), 0, mask=full)
                    inv_lo = reg.vdup(reg.vreinterpret(
                                      reg.vshl(reg.vsub(c254, b_lo, mask=full), 23, mask=full), cbd.dtypes.float32),
                                      mask=full)
                    inv_hi = reg.vdup(reg.vreinterpret(
                                      reg.vshl(reg.vsub(c254, b_hi, mask=full), 23, mask=full), cbd.dtypes.float32),
                                      mask=full)
                    inv = reg.vselect(inv_hi, inv_lo, cond_mask=high)
                    yq = reg.vmins(reg.vmaxs(reg.vmul(y, inv, mask=full), -E4M3_MAX, mask=full), E4M3_MAX, mask=full)
                    yq = reg.vcast(yq, cbd.dtypes.float8_e4m3fn, mask=full, reg_layout=cbd.RegLayout.ZERO)
                    reg.vstore_pack(y_ub, off, yq, full, pack_mode=reg.PackMode.B32_TO_B8)
                    reg.vstore_first(s_ub, 2 * c, reg.vreinterpret_lanes(b_lo, cbd.dtypes.uint8))
                    reg.vstore_first(s_ub, 2 * c + 1, reg.vreinterpret_lanes(b_hi, cbd.dtypes.uint8))
                reg.vmem_bar("vst_vld")
            cbd.vec_sync_all()
            cbd.mem_copy(cbd.tile_slice(y_gm, (1, n), (r, 0)), y_ub)
            cbd.mem_copy(cbd.tile_slice(s_gm, (1, nc, 2), (r, 0, 0)), s_ub)
            cbd.vec_sync_all()

    # ---- P2b: plain RMSNorm (BF16 output in GM or caller-owned UB) ----
    @cbd.jit
    def _rms_norm_key_value_row_vf(self, h_ub, g_ub, o_ub, h_bf16_ub, xf_ub, n):
        """RMS arithmetic fragment; caller owns scratch and an active VF region."""
        nc = n // VECTOR_CHUNK_ELEMENTS
        full = reg.full_mask()
        # r=FP32(BF16_RN(h))；先舍入完整 atomic 累加结果，再计算 RMS。
        for c in range(nc):
            rounded = reg.vcast(reg.vload(h_ub, c * VECTOR_CHUNK_ELEMENTS), cbd.dtypes.bfloat16, mask=full,
                                rounding="rn", reg_layout=cbd.RegLayout.ZERO)
            reg.vstore_pack(h_bf16_ub, c * VECTOR_CHUNK_ELEMENTS, rounded, full, pack_mode=reg.PackMode.B32_TO_B16)
        reg.vmem_bar("vst_vld")
        acc = reg.vdups(0.0, cbd.dtypes.float32, mask=full)
        for c in range(nc):
            xf = reg.vcast(
                reg.vload_unpack(h_bf16_ub, c * VECTOR_CHUNK_ELEMENTS, unpack_mode=reg.UnpackMode.B16_TO_B32),
                cbd.dtypes.float32, mask=full)
            reg.vstore(xf_ub, c * VECTOR_CHUNK_ELEMENTS, xf, full)
            acc = reg.vadd(acc, reg.vmul(xf, xf, mask=full), mask=full)
        reg.vmem_bar("vst_vld")
        mean = reg.vmuls(reg.vreduce_sum(acc, mask=full), 1.0 / n, mask=full)
        rstd = reg.vdup(reg.vdiv(reg.vdups(1.0, cbd.dtypes.float32, mask=full),
                        reg.vsqrt(reg.vadds(mean, 1.0e-20, mask=full), mask=full), mask=full), mask=full)
        for c in range(nc):
            y = reg.vmul(reg.vmul(reg.vload(xf_ub, c * VECTOR_CHUNK_ELEMENTS), rstd, mask=full),
                         reg.vload(g_ub, c * VECTOR_CHUNK_ELEMENTS), mask=full)
            reg.vstore_pack(o_ub, c * VECTOR_CHUNK_ELEMENTS,
                            reg.vcast(y, cbd.dtypes.bfloat16, mask=full, reg_layout=cbd.RegLayout.ZERO), full,
                            pack_mode=reg.PackMode.B32_TO_B16)
        reg.vmem_bar("vst_vld")

    @cbd.jit
    def _rms_norm_key_value_row_ub(self, h_ub, g_ub, o_ub, n):
        """One row's original RMS math, with explicit BF16 rounding, entirely in UB."""
        h_bf16_ub = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.bfloat16, cbd.make_layout((1, n)))
        xf_ub = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.float32, cbd.make_layout((1, n)))
        _nc = n // VECTOR_CHUNK_ELEMENTS
        with cbd.vf(mode="simd"):
            self._rms_norm_key_value_row_vf(h_ub, g_ub, o_ub, h_bf16_ub, xf_ub, n)

    @cbd.jit
    def _rms_norm_key_value(self, h_gm, g_gm, out_tensor, block, nblk, rows, n):
        h_ub = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.float32, cbd.make_layout((1, n)))
        g_ub = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.float32, cbd.make_layout((1, n)))
        o_ub = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.bfloat16, cbd.make_layout((1, n)))
        cbd.mem_copy(g_ub, cbd.tile_slice(g_gm, (1, n), (0, 0)))
        for r in range(block, rows, nblk):
            cbd.mem_copy(
                h_ub, cbd.tile_slice(h_gm, (1, n), (r, 0)), options=cbd.copy_options(l2_cache_ctl=L2_CACHE_DISABLE))
            cbd.vec_sync_all()
            self._rms_norm_key_value_row_ub(h_ub, g_ub, o_ub, n)
            cbd.vec_sync_all()
            cbd.mem_copy(cbd.tile_slice(out_tensor, (1, n), (r, 0)), o_ub)
            cbd.vec_sync_all()

    @cbd.jit
    def _clear_fp32_rows(self, out_gm, block, nblk, rows, n):
        # Each AIV writes disjoint 128-wide tiles, including every tail row.
        z = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.float32, cbd.make_layout((1, 128)))
        for it in range(block * 2 + cbd.get_subblock_id(), rows * (n // 128), nblk * 2):
            with cbd.vf(mode="simd"):
                mask = reg.full_mask()
                zero = reg.vdups(0.0, cbd.dtypes.float32, mask=mask)
                reg.vstore(z, 0, zero, mask)
                reg.vstore(z, 64, zero, mask)
                reg.vmem_bar("vst_vld")
            cbd.mem_copy(cbd.tile_slice(out_gm, (1, 128), (it // (n // 128), it % (n // 128))), z)
        cbd.vec_sync_all()

    @cbd.jit
    def _compute_split_k_projection_tile(self, k, out_gm, a_gm, b_gm, sa_gm, sb_gm, mi, ni, split):
        valid_m = self.p1_m
        if cbd.const_expr(self.m % self.p1_m):
            valid_m = min(self.p1_m, self.m - mi * self.p1_m)
        # K=5120 -> two disjoint 2560 slices, each 5x512 / 10x256.
        # Keep root GM descriptors: offset tile coordinates, never reshape NZ.
        cbd.mem_copy(_as_zn_view(k.l1_scale_a.next_write())[:valid_m, : HID // 64],
                     (cbd.tile_slice(sa_gm, (self.p1_m, 40, 2), (mi, split, 0))).flatten(-2, -1),
                     options=cbd.copy_options(l2_cache_ctl=1))
        cbd.mem_copy(k.l1_scale_b.next_write(),
                     (cbd.tile_slice(sb_gm, (128, 40, 2), (ni, split, 0))).flatten(-2, -1).permute((1, 0)),
                     options=cbd.copy_options(l2_cache_ctl=1))
        scale_a_slot = _as_zn_view(k.l1_scale_a.next_read())
        scale_b_slot = k.l1_scale_b.next_read()
        l0c_slot = k.l0c.next_write()
        for ki in range(5):
            gki = split * 5 + ki
            cbd.mem_copy(k.l1_a.next_write()[:valid_m, :KL1_1], cbd.tile_slice(a_gm, (self.p1_m, 512), (mi, gki)),
                         options=cbd.copy_options(l2_cache_ctl=1))
            cbd.mem_copy(k.l1_b.next_write(), cbd.tile_slice(b_gm, (128, 512), (ni, gki)),
                         options=cbd.copy_options(l2_cache_ctl=1))
            a_slot = k.l1_a.next_read()
            b_slot = k.l1_b.next_read()
            for kk in range(2):
                si = ki * 2 + kk
                cbd.mem_copy(k.l0a.next_write(), cbd.tile_slice(a_slot, (self.p1_m, 256), (0, kk)),
                             options=cbd.copy_options(mx_scale=cbd.tile_slice(scale_a_slot, (self.p1_m, 8), (0, si))))
                cbd.mem_copy(k.l0b.next_write(), cbd.tile_slice(b_slot, (128, 256), (0, kk)),
                             options=cbd.copy_options(mx_scale=cbd.tile_slice(scale_b_slot, (8, 128), (si, 0))))
                cbd.matmul(l0c_slot, k.l0a.next_read(), k.l0b.next_read(), init=(si == 0),
                           unit_flag=3 if si == 9 else 2, mx_mode=True)
        cbd.mem_copy(cbd.tile_slice(out_gm, (self.p1_m, 128), (mi, ni)), k.l0c.next_read()[:valid_m, :BN1],
                     options=cbd.copy_options(l2_cache_ctl=1, atomic_add=True, unit_flag=3))

    @cbd.jit
    def _run_qa_kv_projection(self, qr, kv, x8, wa, wkv, sx, swa, swkv, block):
        # 仅 P1 的 FP8 L0B 双缓冲；N128×K256 每份 32 KiB。
        c1 = _create_projection_pipeline(self.p1_m, BN1, BK1, KL1_1, HID // 2, l0b_depth=2)
        _bind_projection_pipeline(self.k1, c1)
        _bind_projection_pipeline(self.k3, c1)
        # P1 alone uses 28 AIC; blocks 28..31 still join all phase barriers.
        # T64 has one M64 tile, not four M16 tiles.
        for mi in range(self.p1_m_tiles):
            if block < 20:
                self._compute_split_k_projection_tile(self.k1, qr, x8, wa, sx, swa, mi, block // 2, block % 2)
            elif block < 28:
                self._compute_split_k_projection_tile(self.k3, kv, x8, wkv, sx, swkv, mi, (block - 20) // 2, block % 2)

    @cbd.kernel
    def qkv_projection_kernel(self, qr_gm: cbd.Tensor, kv_gm: cbd.Tensor, qfull_gm: cbd.Tensor, x_gm: cbd.Tensor,
                              gfq_gm: cbd.Tensor, gfk_gm: cbd.Tensor, wa_gm: cbd.Tensor, wkv_gm: cbd.Tensor,
                              qn_gm: cbd.Tensor, wb_gm: cbd.Tensor, x8_gm: cbd.Tensor, sx_gm: cbd.Tensor,
                              qn8_gm: cbd.Tensor, sqn_gm: cbd.Tensor, swa_gm: cbd.Tensor, swkv_gm: cbd.Tensor,
                              swb_gm: cbd.Tensor, kvn_gm: cbd.Tensor):
        block, nblk = cbd.get_block_idx(), cbd.get_block_num()
        mt = self.m_tiles
        # Vector zero is included in the P0 completion barrier.
        self._clear_fp32_rows(qr_gm, block, nblk, self.m, QLORA)
        self._clear_fp32_rows(kv_gm, block, nblk, self.m, KVD)
        # P0
        self._quantize_mxfp8_rows(x_gm, x8_gm, sx_gm, block, nblk, self.m, HID)
        cbd.global_sync_all()
        self._run_qa_kv_projection(qr_gm, kv_gm, x8_gm, wa_gm, wkv_gm, sx_gm, swa_gm, swkv_gm, block)
        cbd.global_sync_all()
        # P2a: q_norm + MX quant (needed by wq_b)
        self._rms_norm_quantize_query(qr_gm, gfq_gm, qn8_gm, sqn_gm, block, nblk, self.m, QLORA)
        cbd.global_sync_all()
        # P3: wq_b (AIC) overlapped with kv_norm (AIV)
        cbd.vec_sync_all()
        cbd.onchip_rewind(reset_sync_id=True)
        self._rms_norm_key_value(kv_gm, gfk_gm, kvn_gm, block, nblk, self.m, KVD)
        c2 = _create_projection_pipeline(16, BN2, BK2, KL1_2, SKL1_2)
        _bind_projection_pipeline(self.k2, c2)
        for it in range(block, mt * self.n2_blocks, CUBES):
            self.k2._compute_output_tile(
                qfull_gm, qn8_gm, wb_gm, sqn_gm, swb_gm, it // self.n2_blocks, it % self.n2_blocks, None)


class QkvProjectionOp:
    def __init__(self, m=16):
        self.kernel = QkvProjectionKernel(m)

    @cbd.host
    def run(self, qr, kv, qfull, x, gfq, gfk, wa, wkv, qn, wb, x8, sx, qn8, sqn, swa, swkv, swb, kvn):
        self.kernel.qkv_projection_kernel[CUBES](
            qr, kv, qfull, x, gfq, gfk, wa, wkv, qn, wb, x8, sx, qn8, sqn, swa, swkv, swb, kvn)
