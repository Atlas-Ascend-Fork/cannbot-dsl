# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


# fmt: off

"""AttnPrologue 的公共运行计划、主机调度规划和数据布局契约。"""

from __future__ import annotations

import dataclasses
import math

import cannbotdsl as cbd


# MXFP8 编码常量，与独立 golden 保持一致。
MX_GROUP = 32  # 每个 E8M0 scale 对应的元素数。
MX_PAIR = 2  # 公开布局中相邻 scale 组的配对数。
# KV cache 每 32 个 payload 元素后跟一个小端 BF16 scale。
KV_SCALE_BYTES = 2

VL = 64  # 每个向量寄存器的 FP32 lane 数。
FIXPIPE_DUAL_DST = 2  # FixPipe 双目的地沿行/列的对半切分数。
# NZ 权重网格：每个 fractal 包含 16 个输出行，归约方向占 32 字节。
NZ_M_FRAC = 16
NZ_C0_1B = 32
MX_PAIR_WIDTH = MX_GROUP * MX_PAIR
FP32_BYTES = 4

# 驻留 QB panel 包含四个 N64 分块和一个 K320 窗口。
PANEL_OUTPUT_TILES = 4
PANEL_TILE_OUTPUT_WIDTH = 64
PANEL_OUTPUT_WIDTH = PANEL_OUTPUT_TILES * PANEL_TILE_OUTPUT_WIDTH
PANEL_REDUCTION_WIDTH = 320
PANEL_REDUCTION_WINDOWS = 4
PANEL_RANK_WIDTH = PANEL_REDUCTION_WIDTH * PANEL_REDUCTION_WINDOWS
PANEL_N_FRACTALS = PANEL_OUTPUT_WIDTH // NZ_M_FRAC
PANEL_K_FRACTALS = PANEL_REDUCTION_WIDTH // NZ_C0_1B
PANEL_BYTES = PANEL_OUTPUT_WIDTH * PANEL_REDUCTION_WIDTH

DECODE_TOKEN_LIMIT = 256  # decode（split_k）与 prefill（split_t）模板的 token 分界。

# 驻留特化几何：(hidden_size, rank_size, head_count×head_size, head_size, rope_width)。
RESIDENT_GEOMETRIES = ((5120, PANEL_RANK_WIDTH, 32768, 512, 64), (5120, PANEL_RANK_WIDTH, 8192, 512, 64))


def ceil_div(value: int, divisor: int) -> int:
    return -(-value // divisor)


def kv_row_bytes(head_size: int) -> int:
    """KV cache 单行字节数：payload 后紧跟每组的 BF16 scale。"""
    return head_size + (head_size // MX_GROUP) * KV_SCALE_BYTES


@dataclasses.dataclass(frozen=True)
class AttnProloguePlan:
    """Prepared 对象保留的兼容诊断视图。"""

    token_count: int
    hidden_size: int
    rank_size: int
    head_count: int
    head_size: int
    rope_width: int
    l1_reuse: bool
    l1_reuse_eligible: bool
    dynamic_tokens: bool
    work_rows: int
    pad_rows: int
    workspace_rows: int

    @property
    def qr_groups(self) -> int:
        """每行 rank 特征的量化组数，也是公开 scale 的每行字节数。"""
        return self.rank_size // MX_GROUP

    @property
    def workspace_bytes(self) -> int:
        return self.workspace_rows * (self.rank_size + self.head_size) * FP32_BYTES


# 调度器使用字典搜索候选，最终只构造一次 tiling。
UB_ALIGN = 32
FRACTAL_N = 32
L0_DEPTH = 2
W_BUF = 2
BF16_BYTES = 2
L0C_RESERVED_BYTES = 16 * 1024
L1_ALIGN_RESERVE_BYTES = 4 * 1024
AIV_PER_BLOCK = 2
HEAD_SLICES = AIV_PER_BLOCK * FIXPIPE_DUAL_DST
ZN_FRACTAL_BYTES = NZ_M_FRAC * MX_PAIR

TOKEN_TILE_ALIGN = NZ_M_FRAC
K_L1_MAX = 512
BK_MAX = 128
BM_A1_MAX = 128
BM_SPLIT_T_MAX = 96
DECODE_SPLIT_K_TOKENS = 128
SPLIT_K_DECODE = 4
LONG_TOKEN_LIMIT = 4096
RESIDENT_BN = 64
K_WINDOW_RESIDENT = 320
RESIDENT_K_WINDOWS = PANEL_RANK_WIDTH // K_WINDOW_RESIDENT
BN_B_FULL_HEAD = 512
BM_A2_PREFILL = 4
A2_BUF_DEPTH_PREFILL = 1
A2_BUF_DEPTH_DECODE = 2


def _align(value: int, alignment: int) -> int:
    return ceil_div(value, alignment) * alignment


def _largest_divisor(value: int, cap: int, step: int) -> int:
    """返回不超过 cap、且为 step 整数倍的最大因子。"""
    best = 0
    candidate = step
    while candidate <= cap:
        if value % candidate == 0:
            best = candidate
        candidate += step
    if best == 0:
        raise ValueError(f"No divisor of {value} is at most {cap} and divisible by {step}")
    return best


def _resident_groups(owners, n_count, cores, weight_bytes, activation_bytes):
    """最小化最繁忙核的搬运量，不直接预测设备执行耗时。"""
    old = min(n_count, ceil_div(cores, owners))
    candidates = {old} | {g for g in range(1, n_count + 1) if n_count % g == 0}

    def critical_path(groups):
        costs = [0] * cores
        for job in range(owners * groups):
            tiles = ceil_div(n_count - job % groups, groups)
            costs[job % cores] += tiles * weight_bytes + activation_bytes
        return max(costs)

    return min(candidates, key=lambda g: (critical_path(g), g))


def _resident_group_ranges(owners, columns, weight_bytes, activation_bytes):
    """按实际启动块数选调度分组。相邻相同结果合并，全部任务可并行后使用 columns。"""
    ranges = []
    for blocks in range(1, owners * columns + 1):
        groups = _resident_groups(owners, columns, blocks, weight_bytes, activation_bytes)
        if not ranges or groups != ranges[-1][1]:
            ranges.append((blocks, groups))
    return tuple(ranges)


def _replace(candidate, **updates):
    updated = candidate.copy()
    updated.update(updates)
    return updated


def _m_tiles_a1(candidate):
    return ceil_div(candidate["token_count"], candidate["bm_a1"])


def _owners_b(candidate):
    return ceil_div(candidate["token_count"], candidate["bm_b"])


def _exp_stride(candidate):
    groups = candidate["rank_size"] // MX_GROUP
    return ceil_div(groups, UB_ALIGN // 4) * (UB_ALIGN // 4)


def _scale_stride(candidate):
    groups = candidate["rank_size"] // MX_GROUP
    return ceil_div(groups, UB_ALIGN) * UB_ALIGN


def _b_cols(candidate):
    if candidate["b_resident"]:
        return candidate["bn_b"] // FIXPIPE_DUAL_DST
    return candidate["head_size"] - candidate["head_size"] // FIXPIPE_DUAL_DST


def _resident_tiles(candidate):
    return max(candidate["hidden_size"] // candidate["split_k"], candidate["rank_size"]) // candidate["bk_a1"]


def _scale_k_tiles(candidate):
    qa_reduction_tiles = candidate["hidden_size"] // candidate["split_k"] // candidate["bk_a1"]
    qb_reduction_tiles = candidate["rank_size"] // candidate["bk_b"]
    return 4 if qa_reduction_tiles % 4 == 0 and qb_reduction_tiles % 4 == 0 else W_BUF


def _resident_scale_tiles(candidate):
    return _resident_tiles(candidate) // _scale_k_tiles(candidate)


def _twin_ub_extra(candidate):
    if _owners_b(candidate) != 2:
        return 0
    half = candidate["bm_b"] // FIXPIPE_DUAL_DST
    return 2 * half * VL * FP32_BYTES


def _check_nz_grid(candidate):
    for name, reduction, window, block in (
        ("A1", candidate["hidden_size"] // candidate["split_k"], candidate["k_l1_a1"], candidate["bk_a1"]),
        ("B", candidate["rank_size"], candidate["k_l1_b"], candidate["bk_b"]),):
        if reduction % window or window % block:
            raise ValueError(f"Invalid {name} tiling: K={reduction}, L1={window}, L0={block} must divide exactly")
    for name, extent, align in (("bn_a1 (QA/KV NZ output rows)", candidate["bn_a1"], NZ_M_FRAC),
                                ("k_l1_a1 (QA/KV NZ reduction columns)", candidate["k_l1_a1"], NZ_C0_1B),
                                ("bn_b (QB NZ output rows)", candidate["bn_b"], NZ_M_FRAC),
                                ("k_l1_b (QB NZ reduction columns)", candidate["k_l1_b"], NZ_C0_1B),
                                ("rank_size (QA output width)", candidate["rank_size"], NZ_M_FRAC),
                                ("head_size (KV output width)", candidate["head_size"], NZ_M_FRAC),):
        if extent % align:
            raise NotImplementedError(f"NZ weights require {name} divisible by {align}, got {extent}")


def _check_capacity(candidate, l1_cap, ub_cap, l0c_budget, l0b_cap):
    rank_width, head_width = candidate["rank_size"], candidate["head_size"]
    if candidate["l1_reuse"]:
        token_tile_rows = candidate["bm_a1"]
        output_tile_cols = candidate["bn_a1"]
        reduction_tile_cols = candidate["bk_a1"]
        ub_a2 = ((candidate["split_k"] + 1) * (rank_width + head_width) * FP32_BYTES
                 + (rank_width + head_width) * FP32_BYTES + 2 * VL * FP32_BYTES + 2 * rank_width
                 + 2 * max(_exp_stride(candidate), VL) * FP32_BYTES + 2 * _scale_stride(candidate)
                 + 2 * kv_row_bytes(head_width) + 2 * VL * FP32_BYTES
                 + A2_BUF_DEPTH_DECODE * rank_width * BF16_BYTES + VL * FP32_BYTES)
        # 函数式模板与预绑定模板共用分块。输入 source/payload 复用 A2 的 QA/KV 单槽；
        # 另计 scales、exponents、RoPE 表、QR 和 descale 的尾行清零空间。
        hidden = candidate["hidden_size"]
        groups = hidden // MX_GROUP
        ub_input = (_align(groups, UB_ALIGN) + _align(groups, VL) * FP32_BYTES
                    + VL * FP32_BYTES + rank_width + _scale_stride(candidate))
        ub_b = (2 * (token_tile_rows // FIXPIPE_DUAL_DST) * (head_width // FIXPIPE_DUAL_DST) * 6
                + 2 * (token_tile_rows // FIXPIPE_DUAL_DST) * VL * FP32_BYTES + VL * FP32_BYTES)
        twin_blocks = 2 if _owners_b(candidate) == 2 else 1
        resident_slots = _resident_tiles(candidate) * twin_blocks
        prefetch_windows = 2 if twin_blocks == 2 else RESIDENT_K_WINDOWS
        scale_slot_bytes = (ceil_div(token_tile_rows, NZ_M_FRAC)
                            * ceil_div(_scale_k_tiles(candidate) * reduction_tile_cols // MX_GROUP, MX_PAIR)
                            * ZN_FRACTAL_BYTES)
        l1_used = (resident_slots * token_tile_rows * reduction_tile_cols
                   + twin_blocks * _resident_scale_tiles(candidate) * scale_slot_bytes
                   + W_BUF * output_tile_cols * reduction_tile_cols
                   + (reduction_tile_cols // MX_GROUP) * output_tile_cols * W_BUF
                   + RESIDENT_K_WINDOWS * (reduction_tile_cols // MX_GROUP) * head_width
                   + prefetch_windows * (PANEL_OUTPUT_TILES * output_tile_cols) * reduction_tile_cols
                   + L1_ALIGN_RESERVE_BYTES)
        checks = [
            ("shared L1", l1_used, l1_cap),
            ("shared L0A", L0_DEPTH * token_tile_rows * reduction_tile_cols, cbd.get_mem_size("l0a")),
            ("shared L0B", L0_DEPTH * output_tile_cols * reduction_tile_cols, l0b_cap * L0_DEPTH),
            ("L0C", (twin_blocks * token_tile_rows * (PANEL_OUTPUT_TILES * output_tile_cols)
                     + twin_blocks * token_tile_rows * output_tile_cols
                     if twin_blocks == 2 else token_tile_rows * (output_tile_cols + head_width)) * FP32_BYTES,
             l0c_budget),
            ("UB input source", (hidden + VL) * BF16_BYTES, candidate["split_k"] * rank_width * FP32_BYTES),
            ("UB input payload", hidden, candidate["split_k"] * head_width * FP32_BYTES),
            ("UB", ub_input + ub_a2 + ub_b + _twin_ub_extra(candidate), ub_cap),
            ("Cube channel IDs",
             resident_slots + twin_blocks * _resident_scale_tiles(candidate) + 2 * W_BUF + 2 * L0_DEPTH + 4 + 8, 32),
        ]
        for name, used, cap in checks:
            if used > cap:
                raise ValueError(f"Buffer {name}: {used} exceeds {cap}")
        return

    def l1_buffer_bytes(token_tile_rows, output_tile_cols, k_a, k_l1, weight_buffers=W_BUF):
        return L0_DEPTH * (token_tile_rows * k_a + token_tile_rows * (k_a // MX_GROUP)) + weight_buffers * (
                           output_tile_cols * k_l1 + (k_l1 // MX_GROUP) * output_tile_cols)

    k_l1_x_a1 = candidate["k_l1_a1"] if candidate["a1_window"] else candidate["bk_a1"]
    checks = [("L1 (stage A1 + B)",
              l1_buffer_bytes(candidate["bm_a1"], candidate["bn_a1"], k_l1_x_a1, candidate["k_l1_a1"]) + (
              candidate["bm_b"] * (rank_width + rank_width // MX_GROUP) + 2
              * (candidate["bn_b"] * candidate["k_l1_b"] + (candidate["k_l1_b"] // MX_GROUP) * candidate["bn_b"])
              if candidate["b_resident"]
              else l1_buffer_bytes(candidate["bm_b"], candidate["bn_b"], candidate["bk_b"], candidate["k_l1_b"])),
              l1_cap,), ("L0B (stage A1 + B)", candidate["bn_a1"] * candidate["bk_a1"] * L0_DEPTH
              + candidate["bn_b"] * candidate["bk_b"] * (1 if candidate["bn_b"] == BN_B_FULL_HEAD else L0_DEPTH),
              l0b_cap * L0_DEPTH,), ("L0A (stage A1 + B)",
              (candidate["bm_a1"] * candidate["bk_a1"] + candidate["bm_b"] * candidate["bk_b"]) * L0_DEPTH,
              l0b_cap * L0_DEPTH,), ("L0C (stage A1 + B)", candidate["bm_a1"] * candidate["bn_a1"] * FP32_BYTES
              + candidate["bm_b"] * (candidate["bn_b"] if candidate["b_resident"] else head_width) * FP32_BYTES,
              l0c_budget,)]
    m2 = candidate["bm_a2"]
    a2_depth = A2_BUF_DEPTH_PREFILL if candidate["template"] == "split_t" else A2_BUF_DEPTH_DECODE
    ub_a2 = (a2_depth * m2 * rank_width * FP32_BYTES + a2_depth * m2 * head_width * FP32_BYTES + rank_width * FP32_BYTES
             + head_width * FP32_BYTES + 2 * (m2 * VL) * FP32_BYTES + a2_depth * m2 * rank_width
             + (m2 + 1) * max(_exp_stride(candidate), VL) * FP32_BYTES + a2_depth * m2 * _scale_stride(candidate)
             + 2 * kv_row_bytes(head_width) + 2 * VL * FP32_BYTES + a2_depth * m2 * rank_width * BF16_BYTES
             + VL * FP32_BYTES)
    if candidate["split_k"] > 1:
        ub_a2 += m2 * (2 * rank_width + head_width) * FP32_BYTES
    ub_b = (candidate["bm_b"] * _b_cols(candidate) * FP32_BYTES + candidate["bm_b"] * _b_cols(candidate) * 2
            + 2 * candidate["bm_b"] * VL * FP32_BYTES + VL * FP32_BYTES)
    checks.append(("UB (stage A2 + B)", ub_a2 + ub_b, ub_cap))
    for name, used, cap in checks:
        if used > cap:
            raise ValueError(f"Buffer {name} requires {used} bytes, exceeding {cap}; reduce its token/output tile")


def _select_transfer_tiling(candidate, l1_cap, ub_cap, l0c_budget, l0b_cap):
    def fits(value):
        try:
            _check_capacity(value, l1_cap, ub_cap, l0c_budget, l0b_cap)
            _check_nz_grid(value)
            return True
        except (ValueError, NotImplementedError):
            return False

    base = candidate
    if (candidate["template"] == "split_k" and candidate["token_count"] <= DECODE_SPLIT_K_TOKENS
        and candidate["hidden_size"] % (SPLIT_K_DECODE * MX_PAIR_WIDTH) == 0):
        k_a = _largest_divisor(candidate["hidden_size"] // SPLIT_K_DECODE,
                               min(K_L1_MAX, candidate["hidden_size"] // SPLIT_K_DECODE), MX_PAIR_WIDTH)
        base = _replace(base, split_k=SPLIT_K_DECODE, k_l1_a1=k_a, bk_a1=MX_PAIR_WIDTH,
                        bm_a2=2 if candidate["token_count"] > 32 else 1)
    if (candidate["template"] == "split_t" and candidate["token_count"] >= LONG_TOKEN_LIMIT
        and candidate["hidden_size"] % MX_PAIR_WIDTH == 0):
        k_a = _largest_divisor(candidate["hidden_size"], min(K_L1_MAX, candidate["hidden_size"]), MX_PAIR_WIDTH)
        base = _replace(base, split_k=1, k_l1_a1=k_a,
                        bk_a1=_largest_divisor(k_a, min(BK_MAX, k_a, l0b_cap // 2 // base["bn_a1"]), MX_PAIR_WIDTH),
                        bm_a2=BM_A2_PREFILL)
    if (candidate["head_size"] % (HEAD_SLICES * VL) == 0
        and candidate["head_size"] // HEAD_SLICES >= candidate["rope_width"]):
        k_window = _largest_divisor(
            candidate["rank_size"], min(K_WINDOW_RESIDENT, candidate["rank_size"]), MX_PAIR_WIDTH)
        tried = set()
        for bm_limit in range(
            min(128, _align(candidate["token_count"], TOKEN_TILE_ALIGN)), TOKEN_TILE_ALIGN - 1, -TOKEN_TILE_ALIGN):
            owners = ceil_div(candidate["token_count"], bm_limit)
            token_tile_rows = _align(ceil_div(candidate["token_count"], owners), TOKEN_TILE_ALIGN)
            if token_tile_rows in tried:
                continue
            tried.add(token_tile_rows)
            for a_window in (True, False):
                value = _replace(base, b_resident=True, a1_window=a_window,
                                 bn_b=candidate["head_size"] // FIXPIPE_DUAL_DST, bk_b=MX_PAIR_WIDTH, k_l1_b=k_window,
                                 bm_b=token_tile_rows)
                if fits(value):
                    return value
    value = _replace(base, a1_window=True)
    if fits(value):
        return value
    return base if fits(base) else candidate


def _plan_candidate(token_count, hidden_size, rank_size, head_count, head_size, rope_width, l1_reuse_eligible=False):
    """搜索满足设备容量和布局约束的内部候选。"""
    if l1_reuse_eligible:
        for limit in range(min(96, _align(token_count, TOKEN_TILE_ALIGN)), TOKEN_TILE_ALIGN - 1, -TOKEN_TILE_ALIGN):
            owners = ceil_div(token_count, limit)
            token_tile_rows = _align(ceil_div(token_count, owners), TOKEN_TILE_ALIGN)
            candidate = dict(token_count=token_count, hidden_size=hidden_size, rank_size=rank_size,
                             head_count=head_count, head_size=head_size, rope_width=rope_width, split_k=4,
                             bm_a1=token_tile_rows, bm_b=token_tile_rows, l1_reuse=True,
                             l1_reuse_eligible=l1_reuse_eligible, template="split_k", bn_a1=RESIDENT_BN,
                             bk_a1=K_WINDOW_RESIDENT, k_l1_a1=K_WINDOW_RESIDENT, bm_a2=1, bn_b=RESIDENT_BN,
                             bk_b=K_WINDOW_RESIDENT, k_l1_b=K_WINDOW_RESIDENT, a1_window=False, b_resident=False)
            try:
                _check_capacity(candidate, cbd.get_mem_size("l1"), cbd.get_mem_size("ub"),
                                cbd.get_mem_size("l0c") - L0C_RESERVED_BYTES, cbd.get_mem_size("l0b") // L0_DEPTH)
                _check_nz_grid(candidate)
                return candidate
            except ValueError:
                pass

    l0b_cap = cbd.get_mem_size("l0b") // L0_DEPTH
    l0c_cap = cbd.get_mem_size("l0c")
    l1_cap = cbd.get_mem_size("l1")
    ub_cap = cbd.get_mem_size("ub")
    l0c_budget = l0c_cap - L0C_RESERVED_BYTES

    def pick_k(reduction, output_tile_cols):
        k_l1 = _largest_divisor(reduction, min(K_L1_MAX, reduction), MX_PAIR_WIDTH)
        reduction_tile_cols = _largest_divisor(k_l1, min(BK_MAX, k_l1, l0b_cap // 2 // output_tile_cols), MX_PAIR_WIDTH)
        return k_l1, reduction_tile_cols

    template = "split_k" if token_count <= DECODE_TOKEN_LIMIT else "split_t"
    split_k = 20 if template == "split_t" and token_count >= LONG_TOKEN_LIMIT else 1
    if template == "split_k":
        if token_count > DECODE_SPLIT_K_TOKENS:
            split_k = SPLIT_K_DECODE
        else:
            for value in (2, 4, 8):
                if hidden_size % (value * MX_PAIR_WIDTH) == 0:
                    split_k = value
                    if hidden_size // value <= 640:
                        break

    bn_a1 = _largest_divisor(math.gcd(rank_size, head_size), 64 if template == "split_k" else 128, FRACTAL_N)
    k_l1_a1, bk_a1 = pick_k(hidden_size // split_k, bn_a1)
    bm_a2 = 1 if token_count <= DECODE_TOKEN_LIMIT or split_k > 1 else BM_A2_PREFILL
    if template == "split_t" and head_size % BN_B_FULL_HEAD == 0:
        bn_b, k_l1_b, bk_b = BN_B_FULL_HEAD, K_WINDOW_RESIDENT, MX_PAIR_WIDTH
    elif template == "split_k" and (token_count == 1 or 8 <= token_count <= 96) and head_size % BN_B_FULL_HEAD == 0:
        bn_b, k_l1_b, bk_b = BN_B_FULL_HEAD, 256, MX_PAIR_WIDTH
    else:
        bn_b = _largest_divisor(head_size, 256, FRACTAL_N)
        k_l1_b, bk_b = pick_k(rank_size, bn_b)

    rounded_tokens = max(TOKEN_TILE_ALIGN, _align(token_count, TOKEN_TILE_ALIGN))
    bm_a1 = min(BM_SPLIT_T_MAX if template == "split_t" else BM_A1_MAX, rounded_tokens)
    bm_b = min(BM_SPLIT_T_MAX if template == "split_t" else BM_A1_MAX, rounded_tokens)
    while True:
        candidate = dict(token_count=token_count, hidden_size=hidden_size, rank_size=rank_size, head_count=head_count,
                         head_size=head_size, rope_width=rope_width, template=template, split_k=split_k, l1_reuse=False,
                         l1_reuse_eligible=l1_reuse_eligible, bm_a1=bm_a1, bn_a1=bn_a1, bk_a1=bk_a1, k_l1_a1=k_l1_a1,
                         bm_a2=bm_a2, bm_b=bm_b, bn_b=bn_b, bk_b=bk_b, k_l1_b=k_l1_b, a1_window=False,
                         b_resident=False)
        try:
            _check_capacity(candidate, l1_cap, ub_cap, l0c_budget, l0b_cap)
        except ValueError:
            if bm_b > 16:
                bm_b = max(16, (bm_b // 2 // TOKEN_TILE_ALIGN) * TOKEN_TILE_ALIGN)
                continue
            if bm_a1 == 16:
                raise
            bm_a1 = max(16, (bm_a1 // 2 // TOKEN_TILE_ALIGN) * TOKEN_TILE_ALIGN)
            continue
        break

    if template == "split_k":
        for candidate_bn in range(math.gcd(rank_size, head_size), FRACTAL_N - 1, -FRACTAL_N):
            if rank_size % candidate_bn or head_size % candidate_bn:
                continue
            try:
                candidate_k_l1, candidate_bk = pick_k(hidden_size // split_k, candidate_bn)
                value = _replace(candidate, bn_a1=candidate_bn, bk_a1=candidate_bk, k_l1_a1=candidate_k_l1)
                _check_capacity(value, l1_cap, ub_cap, l0c_budget, l0b_cap)
                _check_nz_grid(value)
            except (ValueError, NotImplementedError):
                continue
            candidate = value
            break

    if template == "split_k" and token_count > DECODE_SPLIT_K_TOKENS:
        candidate_k_l1 = _largest_divisor(hidden_size // split_k, min(K_L1_MAX, hidden_size // split_k), MX_PAIR_WIDTH)
        candidate = _replace(candidate, bm_a1=112, bn_a1=256, bk_a1=MX_PAIR_WIDTH, k_l1_a1=candidate_k_l1)
        _check_capacity(candidate, l1_cap, ub_cap, l0c_budget, l0b_cap)
        _check_nz_grid(candidate)

    candidate = _select_transfer_tiling(candidate, l1_cap, ub_cap, l0c_budget, l0b_cap)
    _check_nz_grid(candidate)
    return candidate


def is_l1_reuse_geometry(token_count, hidden_size, rank_size, head_count, head_size, rope_width):
    """判断输入几何是否支持 L1 驻留；权重存储约束由 host 补充检查。"""
    return (1 <= token_count <= DECODE_TOKEN_LIMIT
            and (hidden_size, rank_size, head_count * head_size, head_size, rope_width) in RESIDENT_GEOMETRIES)


def _make_tiling(
    token_count, hidden_size, rank_size, head_count, head_size, rope_width, l1_reuse_eligible, dynamic_tokens):
    candidate = _plan_candidate(
        token_count, hidden_size, rank_size, head_count, head_size, rope_width, l1_reuse_eligible=l1_reuse_eligible)
    work_rows = _m_tiles_a1(candidate) * candidate["bm_a1"]
    return AttnPrologueKernelTiling(**candidate, work_rows=work_rows, pad_rows=_owners_b(candidate) * candidate["bm_b"],
                                    workspace_rows=work_rows * candidate["split_k"], dynamic_tokens=dynamic_tokens)


def make_tiling(
    token_count, hidden_size, rank_size, head_count, head_size, rope_width, *, whole_qb_storage, token_upper):
    """按运行时几何选择分块，动态模板失败时用实际 T 规划通用路径。"""
    geometry = (hidden_size, rank_size, head_count, head_size, rope_width)
    eligible = whole_qb_storage and is_l1_reuse_geometry(token_count, *geometry)
    if eligible and token_upper is not None:
        tiling = _make_tiling(token_upper, *geometry, l1_reuse_eligible=True, dynamic_tokens=True)
        if tiling.l1_reuse:
            return tiling
        eligible = False
    return _make_tiling(token_count, *geometry, l1_reuse_eligible=eligible, dynamic_tokens=False)


FLOAT8_E4M3FN = cbd.dtypes.float8_e4m3fn
FLOAT8_E8M0 = cbd.dtypes.float8_e8m0
FIXPIPE_ACCUMULATE = 2
FIXPIPE_FINAL = 3
RESIDENT_HEAD_PANELS = 2


@dataclasses.dataclass(frozen=True)
class AttnPrologueKernelTiling:
    """选定的私有分块及其设备布局参数。"""

    token_count: int
    hidden_size: int
    rank_size: int
    head_count: int
    head_size: int
    rope_width: int
    l1_reuse: bool
    l1_reuse_eligible: bool
    dynamic_tokens: bool
    work_rows: int
    pad_rows: int
    workspace_rows: int

    split_k: int
    bm_a1: int
    bm_b: int
    template: str
    bn_a1: int
    bk_a1: int
    k_l1_a1: int
    bm_a2: int
    bn_b: int
    bk_b: int
    k_l1_b: int
    a1_window: bool = False
    b_resident: bool = False

    @property
    def m_tiles_a1(self) -> int:
        """投影阶段沿 token 轴的分块数量。"""
        return ceil_div(self.token_count, self.bm_a1)

    @property
    def owners_b(self) -> int:
        return ceil_div(self.token_count, self.bm_b)

    @property
    def k_l1_x_a1(self) -> int:
        if self.a1_window:
            return self.k_l1_a1
        return self.bk_a1

    @property
    def exp_stride(self) -> int:
        return ceil_div(self.qr_groups, UB_ALIGN // 4) * (UB_ALIGN // 4)

    @property
    def scale_stride(self) -> int:
        return ceil_div(self.qr_groups, UB_ALIGN) * UB_ALIGN

    @property
    def n_tiles_qa(self) -> int:
        return self.rank_size // self.bn_a1

    @property
    def n_tiles_kv(self) -> int:
        return self.head_size // self.bn_a1

    @property
    def tiles_a1_qa(self) -> int:
        return self.m_tiles_a1 * self.n_tiles_qa * self.split_k

    @property
    def tiles_a1_kv(self) -> int:
        return self.m_tiles_a1 * self.n_tiles_kv * self.split_k

    @property
    def use_branch_pipeline(self) -> bool:
        """通用流水中，KV 投影和 QR 后处理均有多个任务时提前发布 QA。"""
        return self.tiles_a1_kv > 1 and self.token_count > self.bm_a2

    @property
    def b_cols(self) -> int:
        if self.b_resident:
            return self.bn_b // FIXPIPE_DUAL_DST
        return self.head_size - self.head_size // FIXPIPE_DUAL_DST

    @property
    def tiles_b(self) -> int:
        if self.b_resident:
            return self.owners_b * self.head_count * (self.head_size // self.bn_b)
        return self.owners_b * self.head_count

    @property
    def resident_tiles(self):
        return max(self.hidden_size // self.split_k, self.rank_size) // self.bk_a1

    @property
    def scale_k_tiles(self):
        qa_reduction_tiles = self.hidden_size // self.split_k // self.bk_a1
        qb_reduction_tiles = self.rank_size // self.bk_b
        return 4 if qa_reduction_tiles % 4 == 0 and qb_reduction_tiles % 4 == 0 else W_BUF

    @property
    def resident_scale_tiles(self):
        return self.resident_tiles // self.scale_k_tiles

    @property
    def a_group_ranges(self):
        k = self.hidden_size // self.split_k
        return _resident_group_ranges(
            self.m_tiles_a1 * self.split_k, self.n_tiles_qa + self.n_tiles_kv, self.bn_a1 * k, self.bm_a1 * k)

    @property
    def b_group_ranges(self):
        return _resident_group_ranges(
            self.owners_b, self.head_count, self.head_size * self.rank_size, self.bm_b * self.rank_size)

    @property
    def qr_groups(self) -> int:
        """每行 rank 特征的量化组数，也是公开 scale 的每行字节数。"""
        return self.rank_size // MX_GROUP

    @property
    def workspace_bytes(self) -> int:
        return self.workspace_rows * (self.rank_size + self.head_size) * FP32_BYTES

    def diagnostic_plan(self):
        return AttnProloguePlan(
            **{field.name: getattr(self, field.name) for field in dataclasses.fields(AttnProloguePlan)})
