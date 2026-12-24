# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""调用期输入量化、尾行填充与临时缓冲初始化。"""

import cannbotdsl as cbd
import cannbotdsl.reg as reg

from .attn_prologue_kernel_common import AttnPrologueCommon, E8M0_BIAS
from .attn_prologue_tiling import AIV_PER_BLOCK, MX_GROUP, VL, ceil_div


class AttnPrologueInput(AttnPrologueCommon):
    def __init__(self, tiling, input_bf16):
        super().__init__(tiling)
        self.input_bf16 = input_bf16

    @cbd.jit
    def _prepare_input(
        self,
        x,
        dsx,
        sin,
        cos,
        padded_x,
        padded_dsx,
        padded_sin,
        padded_cos,
        qr,
        dqr,
        ub_qa,
        ub_kv,
    ):
        hidden, rank = self.tiling.hidden_size, self.tiling.rank_size
        groups = hidden // MX_GROUP
        x_dtype = cbd.dtypes.bfloat16 if self.input_bf16 else cbd.dtypes.int8
        # A2 在 A1 完成后才使用 QA/KV 两个单槽，此处借用以控制 twin 模板的 UB 峰值。
        source = cbd.from_tensor(
            ub_qa.next_write(), dtype=x_dtype, layout=cbd.make_layout((1, hidden + VL))
        )
        payload = cbd.from_tensor(
            ub_kv.next_write(),
            dtype=cbd.dtypes.int8,
            layout=cbd.make_layout((1, hidden)),
        )
        scales = cbd.Buffer(
            cbd.MemLoc.UB, cbd.dtypes.int8, cbd.make_layout((1, groups))
        )
        exponents = cbd.Buffer(
            cbd.MemLoc.UB,
            cbd.dtypes.int32,
            cbd.make_layout((ceil_div(groups, VL) * VL,)),
        )
        table = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.float32, cbd.make_layout((1, VL)))
        qr_zero = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.int8, cbd.make_layout((1, rank)))
        dqr_zero = cbd.Buffer(
            cbd.MemLoc.UB, cbd.dtypes.int8, cbd.make_layout((1, self.tiling.qr_groups))
        )
        # 小 M 时每个 MIX 组并行量化同一行。前 64 组的 AIV 兼搬 RoPE 表，另一个负责剩余 96 组。
        split = (
            self.input_bf16
            and self.tiling.head_count == 64
            and self.tiling.work_rows <= 32
        )
        first_groups = VL if cbd.const_expr(split) else groups
        if cbd.const_expr(split):
            if cbd.get_subblock_id() == 1:
                for row in cbd.range(
                    cbd.get_block_idx(), x.shape[0], cbd.get_block_num()
                ):
                    self._quantize_strip(
                        x,
                        padded_x,
                        padded_dsx,
                        row,
                        first_groups,
                        groups - first_groups,
                        source,
                        payload,
                        exponents,
                        scales,
                    )
            # 仅第一个 AIV 处理前半段和尾行，第二个 AIV 在循环外参加全局汇合。
            aiv = cbd.get_block_idx() + cbd.get_subblock_id() * padded_x.shape[0]
            stride = cbd.get_block_num()
        else:
            aiv = cbd.get_block_idx() * AIV_PER_BLOCK + cbd.get_subblock_id()
            stride = cbd.get_block_num() * AIV_PER_BLOCK
        for row in cbd.range(aiv, padded_x.shape[0], stride):
            if row < x.shape[0]:
                if cbd.const_expr(self.input_bf16):
                    self._quantize_strip(
                        x,
                        padded_x,
                        padded_dsx,
                        row,
                        0,
                        first_groups,
                        source,
                        payload,
                        exponents,
                        scales,
                    )
                else:
                    src = cbd.from_tensor(source, layout=cbd.make_layout((1, hidden)))
                    cbd.mem_copy(src, cbd.tile_slice(x, (1, hidden), (row, 0)))
                    cbd.mem_copy(cbd.tile_slice(padded_x, (1, hidden), (row, 0)), src)
                    cbd.mem_copy(scales, cbd.tile_slice(dsx, (1, groups), (row, 0)))
                    cbd.mem_copy(
                        cbd.tile_slice(padded_dsx, (1, groups), (row, 0)), scales
                    )
                cbd.mem_copy(table, cbd.tile_slice(sin, (1, VL), (row, 0)))
                cbd.mem_copy(cbd.tile_slice(padded_sin, (1, VL), (row, 0)), table)
                cbd.mem_copy(table, cbd.tile_slice(cos, (1, VL), (row, 0)))
                cbd.mem_copy(cbd.tile_slice(padded_cos, (1, VL), (row, 0)), table)
            else:
                self._zero_bytes(payload, hidden)
                self._zero_bytes(scales, groups)
                self._zero_bytes(qr_zero, rank)
                self._zero_bytes(dqr_zero, self.tiling.qr_groups)
                with cbd.vf(mode="simd"):
                    mask = reg.full_mask()
                    reg.vstore(
                        table, 0, reg.vdups(0.0, cbd.dtypes.float32, mask=mask), mask
                    )
                cbd.mem_copy(cbd.tile_slice(padded_x, (1, hidden), (row, 0)), payload)
                cbd.mem_copy(cbd.tile_slice(padded_dsx, (1, groups), (row, 0)), scales)
                cbd.mem_copy(cbd.tile_slice(padded_sin, (1, VL), (row, 0)), table)
                cbd.mem_copy(cbd.tile_slice(padded_cos, (1, VL), (row, 0)), table)
                cbd.mem_copy(cbd.tile_slice(qr, (1, rank), (row, 0)), qr_zero)
                cbd.mem_copy(
                    cbd.tile_slice(dqr, (1, self.tiling.qr_groups), (row, 0)), dqr_zero
                )

    @cbd.jit
    def _zero_bytes(self, output, width):
        with cbd.vf(mode="simd"):
            for offset in cbd.range(ceil_div(width, VL)):
                mask = reg.update_mask(min(VL, width - offset * VL), elem_bits=32)[0]
                reg.vstore_pack(
                    output,
                    offset * VL,
                    reg.vdups(0, cbd.dtypes.int32, mask=mask),
                    mask,
                    pack_mode=reg.PackMode.B32_TO_B8,
                )

    @cbd.jit
    def _quantize_strip(
        self,
        x,
        padded_x,
        padded_dsx,
        row,
        start,
        count,
        source,
        payload,
        exponents,
        scales,
    ):
        hidden = self.tiling.hidden_size
        width = count * MX_GROUP
        offset = start * MX_GROUP
        data_end = offset + width
        scale_end = start + count
        data = cbd.tile_slice(x, (1, hidden), (row, 0))
        out = cbd.tile_slice(padded_x, (1, hidden), (row, 0))
        out_scale = cbd.tile_slice(padded_dsx, (1, hidden // MX_GROUP), (row, 0))
        cbd.mem_copy(source[:1, :width], data[:1, offset:data_end])
        if cbd.const_expr(self.tiling.head_count == 64 and self.tiling.work_rows <= 32):
            self._quantize_pair(source, payload, exponents, count)
        else:
            self._quantize_x(source, payload, exponents, count)
        with cbd.vf(mode="simd"):
            for offset_idx in cbd.range(ceil_div(count, VL)):
                mask = reg.update_mask(min(VL, count - offset_idx * VL), elem_bits=32)[
                    0
                ]
                reg.vstore_pack(
                    scales,
                    offset_idx * VL,
                    reg.vload(exponents, offset_idx * VL),
                    mask,
                    pack_mode=reg.PackMode.B32_TO_B8,
                )
        cbd.mem_copy(out[:1, offset:data_end], payload[:1, :width])
        cbd.mem_copy(out_scale[:1, start:scale_end], scales[:1, :count])

    @cbd.jit
    def _quantize_x(self, source, payload, exponents, count):
        with cbd.vf(mode="simd"):
            mask = reg.update_mask(MX_GROUP, elem_bits=32)[0]
            for group in cbd.range(count):
                value = reg.vcast(
                    reg.vload_unpack(
                        source, group * MX_GROUP, unpack_mode=reg.UnpackMode.B16_TO_B32
                    ),
                    cbd.dtypes.float32,
                    mask=mask,
                )
                amax = reg.vdup(
                    reg.vreduce_max(reg.vabs(value, mask=mask), mask=mask), mask=mask
                )
                exponent = self._shared_exponent(amax, mask)
                quantized = self._to_e4m3(
                    reg.vmul(value, self._reciprocal(exponent, mask), mask=mask), mask
                )
                reg.vstore_pack(
                    payload,
                    group * MX_GROUP,
                    quantized,
                    mask,
                    pack_mode=reg.PackMode.B32_TO_B8,
                )
                reg.vstore_first(
                    exponents, group, reg.vadds(exponent, E8M0_BIAS, mask=mask)
                )

    @cbd.jit
    def _quantize_pair(self, source, payload, exponents, count):
        """每个 64 元素向量并行处理两个独立的 MX 组，保留各自的 amax 和 E8M0 编码。"""
        with cbd.vf(mode="simd"):
            full = reg.full_mask()
            lo = reg.update_mask(MX_GROUP, elem_bits=32)[0]
            hi = reg.mask_not(lo, exec_mask=full)
            for pair in cbd.range(count // 2):
                value = reg.vcast(
                    reg.vload_unpack(
                        source, pair * VL, unpack_mode=reg.UnpackMode.B16_TO_B32
                    ),
                    cbd.dtypes.float32,
                    mask=full,
                )
                magnitude = reg.vabs(value, mask=full)
                max_lo = reg.vdup(reg.vreduce_max(magnitude, mask=lo), mask=lo)
                amax = reg.vdup(
                    reg.vreduce_max(magnitude, mask=hi),
                    mask=hi,
                    mode="merging",
                    merge=max_lo,
                )
                exponent = self._shared_exponent(amax, full)
                quantized = self._to_e4m3(
                    reg.vmul(value, self._reciprocal(exponent, full), mask=full), full
                )
                reg.vstore_pack(
                    payload,
                    pair * VL,
                    quantized,
                    full,
                    pack_mode=reg.PackMode.B32_TO_B8,
                )
                biased = reg.vadds(exponent, E8M0_BIAS, mask=full)
                reg.vstore_first(exponents, pair * 2, biased)
                reg.vstore_first(
                    exponents,
                    pair * 2 + 1,
                    reg.vdup(biased, mask=full, position="highest"),
                )
