# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Sparse Flash MLA 反向与调度表共用的 Host 参数约束。"""

# fmt: off

from operator import index

from ._constants import MASK_BAND, MASK_CAUSAL, METADATA_CORE_MAX_NUM, METADATA_FIELDS, QUERY_TILE


def _integer(name, value):
    """仅接受整数语义，避免分组和核数在传给 AICPU 时被截断。"""
    if isinstance(value, bool):
        raise TypeError(f"{name} must be an integer")
    try:
        return index(value)
    except TypeError as exc:
        raise TypeError(f"{name} must be an integer") from exc


def _validate_modes(layout_q, layout_kv, ori_mask, cmp_mask, left, right, ratio):
    """两个公共入口共用布局、掩码、滑窗和压缩率约束。"""
    if layout_q not in ("BSND", "TND") or layout_kv != layout_q:
        raise ValueError("layout_q/layout_kv must be equal BSND or TND")
    if ori_mask not in (0, MASK_CAUSAL, MASK_BAND) or cmp_mask not in (0, MASK_CAUSAL):
        raise ValueError("unsupported ori_mask_mode or cmp_mask_mode")
    if left < -1 or right < -1:
        raise ValueError("ori_win_left and ori_win_right must be >= -1")
    if not 1 <= ratio <= 128:
        raise ValueError("cmp_ratio must be in [1, 128]")


def _validate_schedule(slots, tokens, heads):
    """逐组检查调度槽完整且不重叠，允许生成时与启动时的核数不同。"""
    groups = (heads + QUERY_TILE - 1) // QUERY_TILE
    for group in range(2):
        end = 0
        for core in range(METADATA_CORE_MAX_NUM):
            offset = (group * METADATA_CORE_MAX_NUM + core) * METADATA_FIELDS
            enabled, begin, stop, total, _, _, count = slots[offset:offset + METADATA_FIELDS]
            if not enabled:
                continue
            if (enabled != 1 or group >= groups or total != tokens or count != groups
                    or begin != end or not begin < stop <= tokens):
                raise ValueError("metadata does not match the query token count or head groups")
            end = stop
        if group < groups and end != tokens:
            raise ValueError("metadata must cover every query token in each head group")
