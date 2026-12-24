# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


# fmt: off

"""按静态 tiling 选择 AttnPrologue 的设备流水，并提供 host 启动入口。"""

__all__ = ["run"]
from dataclasses import dataclass
from functools import cached_property

import cannbotdsl as cbd

from .attn_prologue_kernel_l1_reuse import FunctionalL1ReuseAttnPrologueKernel, L1ReuseAttnPrologueKernel
from .attn_prologue_kernel_non_l1_reuse import (BranchBResidentAttnPrologueKernel, BranchBStreamingAttnPrologueKernel,
                                                GenericBResidentAttnPrologueKernel,
                                                GenericBStreamingAttnPrologueKernel)
from .attn_prologue_tiling import (AttnPrologueKernelTiling, NZ_C0_1B, NZ_M_FRAC, PANEL_OUTPUT_WIDTH,
                                   PANEL_REDUCTION_WIDTH, VL, make_tiling)


def _select_kernel(tiling):
    if tiling.l1_reuse:
        return L1ReuseAttnPrologueKernel
    if tiling.use_branch_pipeline:
        return BranchBResidentAttnPrologueKernel if tiling.b_resident else BranchBStreamingAttnPrologueKernel
    return GenericBResidentAttnPrologueKernel if tiling.b_resident else GenericBStreamingAttnPrologueKernel


@dataclass(frozen=True)
class _KernelBinding:
    _tiling: AttnPrologueKernelTiling
    table_width = VL

    def make_launch(self):
        tiling = self._tiling
        kernel = _select_kernel(tiling)

        @cbd.host
        def launch(gm_x, gm_dsx, gm_wqa, gm_dswqa, gm_wqb, gm_dswqb, gm_wkv, gm_dswkv, gm_gamma_qr, gm_gamma_kv, gm_sin,
                   gm_cos, gm_index, gm_cache, gm_q, gm_qr, gm_dqr2d, gm_dqr3d, gm_ws_qa, gm_ws_kv,
                   norm_eps: cbd.dtypes.float32, gm_qr_bf16, launch_blocks: int):
            """按本次 stream 配额启动已选定的 kernel。"""
            kernel(tiling)[launch_blocks](gm_x, gm_dsx, gm_wqa, gm_dswqa, gm_wqb, gm_dswqb, gm_wkv, gm_dswkv,
                   gm_gamma_qr, gm_gamma_kv, gm_sin, gm_cos, gm_index, gm_cache, gm_q, gm_qr, gm_dqr2d, gm_dqr3d,
                   gm_ws_qa, gm_ws_kv, norm_eps, gm_qr_bf16)

        return launch

    def make_functional_launch(self, input_bf16):
        tiling = self._tiling

        @cbd.host
        def launch(gm_x, gm_dsx, gm_wqa, gm_dswqa, gm_wqb, gm_dswqb, gm_wkv, gm_dswkv, gm_gamma_qr, gm_gamma_kv, gm_sin,
                   gm_cos, gm_index, gm_cache, gm_q, gm_qr, gm_dqr2d, gm_dqr3d, gm_ws_qa, gm_ws_kv,
                   norm_eps: cbd.dtypes.float32, gm_qr_bf16, x, dsx, sin, cos, launch_blocks: int):
            op = FunctionalL1ReuseAttnPrologueKernel(tiling, input_bf16)
            op[launch_blocks](gm_x, gm_dsx, gm_wqa, gm_dswqa, gm_wqb, gm_dswqb, gm_wkv, gm_dswkv, gm_gamma_qr,
                              gm_gamma_kv, gm_sin, gm_cos, gm_index, gm_cache, gm_q, gm_qr, gm_dqr2d, gm_dqr3d,
                              gm_ws_qa, gm_ws_kv, norm_eps, gm_qr_bf16, x, dsx, sin, cos)
        return launch

    @cached_property
    def plan(self):
        return self._tiling.diagnostic_plan()

    def qb_panel_views(self, rows, cols):
        """给出完整 NZ 权重的分解形状及此 kernel 读取的 panel 形状。"""
        windows, panels = cols // PANEL_REDUCTION_WIDTH, rows // PANEL_OUTPUT_WIDTH
        nz = (windows, PANEL_REDUCTION_WIDTH // NZ_C0_1B, panels, PANEL_OUTPUT_WIDTH // NZ_M_FRAC, NZ_M_FRAC, NZ_C0_1B,)
        return nz, (panels * windows, PANEL_OUTPUT_WIDTH * PANEL_REDUCTION_WIDTH)


def run(spec):
    """将逻辑规格绑定到同一份物理准备、编译规格和 kernel 启动入口。"""
    geometry, whole_qb_storage, token_upper = spec
    tiling = make_tiling(*geometry, whole_qb_storage=whole_qb_storage, token_upper=token_upper)
    return _KernelBinding(tiling)
