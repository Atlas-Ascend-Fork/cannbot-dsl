# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


# fmt: off

"""Fused QSLI MXFP4 with metadata-selected LD/no-LD scheduling.

Both AIVs gather 256 tokens each for a 512-token Cube tile.
Packed K and E8M0 scales pass through a private GM ring because this DSL
cannot lower the E8M0 BDN transform directly from UB to L1. Two BF16 FIXP
copies feed the AIVs through ping-pong buffers. Each AIV reduces all heads
for its token half; their scores are joined before AIV0 runs local TopK.
LD partials are merged in the same kernel after the cross-core barrier.
No-LD records write directly to public outputs.
"""

from __future__ import annotations


__all__ = ["quant_sparse_lightning_indexer"]

import os
import threading
from typing import NamedTuple, Optional

import cannbotdsl as cbd
import cannbotdsl.reg as reg
import torch


TILE_M = 32
TILE_N = 512
LOGICAL_D = 128
PACKED_D = LOGICAL_D // 2
N1 = 32
N2 = 1
CANDIDATE_BLOCK_SIZE = 8
CANDIDATE_CAPACITY = 2048
BF16_NEG_INF_BITS = 0xFF80
CANDIDATE_BLOCKS_PER_TILE = TILE_N // CANDIDATE_BLOCK_SIZE
CANDIDATE_BLOCKS_PER_AIV = CANDIDATE_BLOCKS_PER_TILE // 2
STAGING_DEPTH = 4
# Cross-core sync ids 0..4 are reserved by the runtime/Channel lowering.
# Keep the explicit GM staging handshakes in the validated user range.
VECTOR0_READY_ID = 6
AIV1_SYNC_ID_OFFSET = 16
TOPK_TRUNK_LEN = 16384
MAX_CUBE_WORKERS = 36

# 每个 8-token 候选块：K 为 8×64B，E8M0 scale 为 8×4B。
SCALE_GROUP_SIZE = 32
SCALE_BYTES_PER_TOKEN = LOGICAL_D // SCALE_GROUP_SIZE
KEY_BLOCK_BYTES = CANDIDATE_BLOCK_SIZE * PACKED_D
SCALE_BLOCK_BYTES = CANDIDATE_BLOCK_SIZE * SCALE_BYTES_PER_TOKEN
PACKED_BLOCK_BYTES = KEY_BLOCK_BYTES + SCALE_BLOCK_BYTES
# 成对 DMA 的源行间隔字段为 39 bit，数值单位为字节。
MAX_COPY_SOURCE_GAP_BYTES = (1 << 39) - 1
# 32 位地址向量路径使用有符号字节偏移，超过范围改用 64 位地址。
MAX_PACKED_ADDRESS32_BYTES = 1 << 31
V0_BUFFER_COUNT = 2
PA_TABLE_CACHE_ENTRIES = 2048  # 页表 UB 缓存项数；更大页表沿用逐项读取路径。
PA_BLOCK_ALIGNMENT = 16
MAX_PA_BLOCK_SIZE = 1024
MAX_MERGE_PARTS = 8  # 单次 TopK 归并可容纳的分片数，不限制实际 LD 分片数。
# metadata 固定 ABI：前 36 行保留给 LI，FD/LD 记录从第 36 行开始。
METADATA_ELEMENTS = 1024
METADATA_FIELDS = 8
METADATA_ROWS = METADATA_ELEMENTS // METADATA_FIELDS
LD_RECORD_START = 36


class _LdMergeStageCallBuffers(NamedTuple):
    partial_indices: object
    partial_bits: object
    indices: object
    bits: object
    metadata: object


class _LdMergeStageCallRows(NamedTuple):
    rows: object
    workers: object
    cu_seqlens_q: object
    query_tile_rows: object


class _LdMergeStageCallOptions(NamedTuple):
    has_cu: object
    output_offset_address: object


class _QsliVector0GatherHalfSource(NamedTuple):
    half: object
    key: object
    candidate_block_indices: object
    candidate_block_length: object
    block_table: object


class _QsliVector0GatherHalfTask(NamedTuple):
    task_query_row: object
    batch_idx: object
    candidate_tile: object


class _QsliVector0GatherHalfStaging(NamedTuple):
    staging_key: object
    staging_scale: object
    task_idx: object
    has_block_table: object
    packed_ub: object
    slot: object


class _QsliVector0GatherSource(NamedTuple):
    key: object
    candidate_block_indices: object
    candidate_block_length: object
    block_table: object


class _QsliVector0GatherStaging(NamedTuple):
    staging_key: object
    staging_scale: object
    task_idx: object
    has_block_table: object


class _QsliFusedKernelCallInputs(NamedTuple):
    query: object
    key: object
    key_storage: object
    weights: object
    query_scale: object
    candidate_block_indices: object
    candidate_block_length: object


class _QsliFusedKernelCallSequences(NamedTuple):
    cu_seqlens_q: object
    seqused_q: object
    block_table: object
    seqused_k: object
    cmp_residual_k: object
    output_idx_offset: object


class _QsliFusedKernelCallWorkspace(NamedTuple):
    staging_key: object
    staging_key_fp4: object
    staging_scale: object
    staging_scale_e8m0: object
    key_workspace: object
    key_workspace_address: object
    selected_position_workspace: object


class _QsliFusedKernelCallOutputs(NamedTuple):
    sparse_indices: object
    sparse_value_bits: object


class _QsliFusedKernelCallSchedule(NamedTuple):
    worker_count: object
    query_rows: object
    batch_count: object
    logical_k_capacity: object
    metadata: object
    return_values: object
    partial_idx_address: object
    partial_bits_address: object
    final_indices: object
    final_bits: object
    batch_consistency: object


class _ValidatePaSequencesSequences(NamedTuple):
    cu_seqlens_q: object
    seqused_q: object
    seqused_k: object
    cmp_residual_k: object
    block_table: object
    output_idx_offset: object


class _ValidatePaSequencesGeometry(NamedTuple):
    query_rows: object
    pa_block_size: object


class _ValidatePaSequencesOptions(NamedTuple):
    mask_mode: object
    cmp_ratio: object


class _QsliTndGatherGatherHalfTndSource(NamedTuple):
    key: object
    key_scale: object
    candidates: object
    candidate_length: object
    cu_k: object


class _QsliTndGatherGatherHalfTndTask(NamedTuple):
    query_row: object
    batch_idx: object
    tile: object


class _QsliTndGatherGatherHalfTndStaging(NamedTuple):
    staging_key: object
    staging_scale: object
    worker: object
    packed_ub: object
    slot: object


class _QsliTndGatherGatherSource(NamedTuple):
    key: object
    key_scale: object
    candidate_block_indices: object
    candidate_block_length: object
    cu_seqlens_k: object


class _QsliTndGatherGatherStaging(NamedTuple):
    staging_key: object
    staging_scale: object
    task_idx: object
    has_cu_k: object


class _QsliTndFusedKernelCallInputs(NamedTuple):
    query: object
    key: object
    key_scale: object
    weights: object
    query_scale: object
    candidate_block_indices: object
    candidate_block_length: object


class _QsliTndFusedKernelCallSequences(NamedTuple):
    cu_seqlens_q: object
    seqused_q: object
    cu_seqlens_k: object
    seqused_k: object
    cmp_residual_k: object
    output_idx_offset: object


class _QsliTndFusedKernelCallSchedule(NamedTuple):
    worker_count: object
    query_rows: object
    batch_count: object
    logical_k_capacity: object
    metadata: object
    return_values: object
    partial_idx_address: object
    partial_bits_address: object
    final_indices: object
    final_bits: object


class _RunTndInputs(NamedTuple):
    q: object
    k: object
    w: object
    descale_q: object
    candidate_block_indices: object
    candidate_block_length: object
    cu_seqlens_q: object


class _RunTndSequences(NamedTuple):
    cu_seqlens_k: object
    seqused_q: object
    seqused_k: object
    cmp_residual_k: object
    block_table: object
    output_idx_offset: object
    metadata: object
    descale_k: object


class _RunTndOptions(NamedTuple):
    topk: object
    candidate_block_size: object
    quant_mode: object
    max_seqlen_q: object
    mask_mode: object
    cmp_ratio: object
    layout_q: object
    layout_k: object
    return_value: object


@cbd.jit
def _copy_pa_row(packed_ub, block_idx, key, key_storage, address):
    destination = cbd.tile_slice(packed_ub, (1, PACKED_BLOCK_BYTES), (block_idx, 0))
    source = key_storage[address:address + PACKED_BLOCK_BYTES,].view(1, PACKED_BLOCK_BYTES)
    cbd.mem_copy(destination, source)


@cbd.jit
def _copy_pa_pair(packed_ub, pair, key, key_storage, first, second):
    gap = second - first
    pair_ok = ((1 if gap - PACKED_BLOCK_BYTES <= MAX_COPY_SOURCE_GAP_BYTES else 0) if gap >= PACKED_BLOCK_BYTES else 0)
    if pair_ok != 0:
        source = key_storage[first : first + gap + PACKED_BLOCK_BYTES,]
        first_source = source[0:PACKED_BLOCK_BYTES,].view(1, PACKED_BLOCK_BYTES)
        second_source = source[gap:gap + PACKED_BLOCK_BYTES,].view(1, PACKED_BLOCK_BYTES)
        cbd.mem_copy(cbd.tile_slice(packed_ub, (2, PACKED_BLOCK_BYTES), (pair, 0)), (first_source, second_source))
    else:
        _copy_pa_row(packed_ub, pair * 2, key, key_storage, first)
        _copy_pa_row(packed_ub, pair * 2 + 1, key, key_storage, second)


@cbd.jit
def _publish_packed_k(packed_ub, staging_key, staging_scale, staging_row):
    key_target = staging_key[staging_row : staging_row + TILE_N // 2, 0:PACKED_D].view(
                             CANDIDATE_BLOCKS_PER_AIV, KEY_BLOCK_BYTES)
    scale_target = staging_scale[staging_row:staging_row + TILE_N // 2, 0:4].view(CANDIDATE_BLOCKS_PER_AIV, 32)
    cbd.mem_copy(key_target, packed_ub[None, 0:KEY_BLOCK_BYTES])
    cbd.mem_copy(scale_target, packed_ub[None, KEY_BLOCK_BYTES:PACKED_BLOCK_BYTES])


def ceil_div(value: int, divisor: int) -> int:
    return (int(value) + int(divisor) - 1) // int(divisor)


def _validate_pa_dim0_stride(tensor: torch.Tensor, name: str) -> int:
    """校验 PA 内部轴连续，并返回允许带 padding 的第 0 轴 stride。"""
    strides = tuple(int(value) for value in tensor.stride())
    expected = [1]
    for dimension in reversed(tuple(int(value) for value in tensor.shape[1:])):
        expected.append(expected[-1] * dimension)
    expected_inner = tuple(reversed(expected[:-1]))
    if strides[1:] != expected_inner:
        raise ValueError(f"{name} only supports non-contiguous storage on axis 0; "
                         f"expected inner strides {expected_inner}, got {strides[1:]}")
    if strides[0] < expected[-1]:
        raise ValueError(f"{name} axis-0 stride must be positive and non-overlapping")
    return strides[0]


class QsliMergeTopKWorkspace:
    """UB scratch shared by sequential Sparse and Candidate TopK stages."""

    def __init__(self, max_trunk_len: int, max_topk: int):
        self.max_trunk_len = int(max_trunk_len)
        self.max_topk = int(max_topk)
        self.topk_pad = ceil_div(self.max_topk, 256) * 256
        self.merge_len_pad = ceil_div(self.topk_pad + self.max_trunk_len, 128) * 128
        self.merge_key = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.uint16, cbd.make_layout((1, self.merge_len_pad)))
        self.tmp_idx = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.uint16, cbd.make_layout((self.merge_len_pad,)))
        self.histogram = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.uint16, cbd.make_layout((256,)))
        self.high_target_carrier = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.int32, cbd.make_layout((64,)))


class QsliRawTopKSelector:
    """QSLI-local uint16 radix selector used by local TopK and LD merge."""

    def __init__(self, rank, topk_capacity: int, workspace: QsliMergeTopKWorkspace):
        self.topk = rank
        if topk_capacity <= 0:
            raise ValueError("ASC raw TopK requires positive topk")
        # The ASC VF works in fixed 16K trunks.  The number of complete trunks
        # and the final tail length are runtime values so one compiled kernel
        # can serve every supported S2.
        self.trunk_len = TOPK_TRUNK_LEN
        # ASC reserves history in 256-element units before the next trunk.
        self.topk_pad = ceil_div(topk_capacity, 256) * 256
        self.merge_len_pad = ceil_div(self.topk_pad + TOPK_TRUNK_LEN, 128) * 128
        self.workspace = workspace
        if (TOPK_TRUNK_LEN > workspace.max_trunk_len or topk_capacity > workspace.max_topk
            or self.merge_len_pad > workspace.merge_len_pad):
            raise ValueError("TopK selector exceeds the shared UB workspace")
        # Final V->MTE3 stages are selector-owned so Sparse and Candidate can
        # share computational scratch without racing each other's GM writes.
        self.output_idx_stage = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.int32, cbd.make_layout((1, topk_capacity)))
        self.output_value_bits_stage = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.uint16, cbd.make_layout((1, topk_capacity)))

    @cbd.jit
    def _find_indices(self, sort_key, valid_len, tmp_idx, histogram, high_target_carrier):
        with cbd.vf(mode="simd"):
            full16 = reg.update_mask(128, elem_bits=16)[0]
            histogram_low_reg = reg.vdups(0, cbd.dtypes.uint16, mask=full16)
            histogram_high_reg = reg.vdups(0, cbd.dtypes.uint16, mask=full16)
            for chunk in cbd.range((valid_len + 255) // 256, unroll=1):
                valid_count = valid_len - chunk * 256
                mask8 = reg.update_mask(valid_count, elem_bits=8)[0]
                _, high = reg.vload_deinterleave(sort_key, chunk * 256, width="b8")
                histogram_low_reg = reg.vhistogram_accumulate(histogram_low_reg, high, mask=mask8, bin=0)
                histogram_high_reg = reg.vhistogram_accumulate(histogram_high_reg, high, mask=mask8, bin=1)
            reg.vstore(histogram, 0, histogram_low_reg, full16)
            reg.vstore(histogram, 128, histogram_high_reg, full16)
            reg.vmem_bar("vst_vld")

            full16 = reg.update_mask(128, elem_bits=16)[0]
            lane0 = reg.update_mask(1, elem_bits=16)[0]
            bottom_k = valid_len - self.topk + 1
            all_ones = reg.vdups(0xFFFF, cbd.dtypes.uint16, mask=full16)
            hist0 = reg.vload(histogram, 0)
            hist1 = reg.vload(histogram, 128)
            candidate0 = reg.vselect(
                reg.varange(0, cbd.dtypes.uint16), all_ones, cond_mask=reg.vges(hist0, bottom_k, mask=full16))
            candidate1 = reg.vselect(
                reg.varange(128, cbd.dtypes.uint16), all_ones, cond_mask=reg.vges(hist1, bottom_k, mask=full16))
            high_target = reg.vmin(
                reg.vreduce_min(candidate0, mask=full16), reg.vreduce_min(candidate1, mask=full16), mask=lane0)
            reg.vstore(high_target_carrier, 0,
                       reg.vreinterpret(reg.vunpack(high_target, cbd.dtypes.uint32, part="lower"), cbd.dtypes.int32),
                       reg.update_mask(1, elem_bits=32)[0])
            reg.vmem_bar("vst_vld")

        with cbd.vf(mode="simd"):
            full16 = reg.update_mask(128, elem_bits=16)[0]
            lane0 = reg.update_mask(1, elem_bits=16)[0]
            zero16 = reg.vdups(0, cbd.dtypes.uint16, mask=full16)
            one16 = reg.vdups(1, cbd.dtypes.uint16, mask=full16)
            bottom_k = valid_len - self.topk + 1
            high_target = reg.vreinterpret_lanes(
                reg.vload_broadcast(high_target_carrier, 0, width="b16"), cbd.dtypes.uint16)
            high_target8 = reg.vreinterpret_lanes(
                reg.vload_broadcast(high_target_carrier, 0, width="b8"), cbd.dtypes.uint8)
            prev = reg.vsub(high_target, one16, mask=full16)
            is_zero = reg.veqs(high_target, 0, mask=full16)
            prev = reg.vselect(zero16, prev, cond_mask=is_zero)
            prev_count = zero16
            for base in cbd.range_constexpr(0, 256, 128):
                hv = reg.vload(histogram, base)
                idx = reg.varange(base, cbd.dtypes.uint16)
                at_prev = reg.veq(idx, prev, mask=full16)
                picked = reg.vselect(hv, zero16, cond_mask=at_prev)
                prev_count = reg.vadd(prev_count, reg.vreduce_max(picked, mask=full16), mask=full16)
            prev_count = reg.vselect(zero16, prev_count, cond_mask=is_zero)
            next_k = reg.vsub(reg.vdups(bottom_k, cbd.dtypes.uint16, mask=full16), prev_count, mask=full16)
            reg.vstore(tmp_idx, 0, next_k, lane0)

            l0 = reg.vdups(0, cbd.dtypes.uint16, mask=full16)
            l1 = reg.vdups(0, cbd.dtypes.uint16, mask=full16)
            for chunk in cbd.range((valid_len + 255) // 256, unroll=1):
                valid_count = valid_len - chunk * 256
                mask8 = reg.update_mask(valid_count, elem_bits=8)[0]
                low, high = reg.vload_deinterleave(sort_key, chunk * 256, width="b8")
                eq_high = reg.veq(high, high_target8, mask=mask8)
                l0 = reg.vhistogram_accumulate(l0, low, mask=eq_high, bin=0)
                l1 = reg.vhistogram_accumulate(l1, low, mask=eq_high, bin=1)
            reg.vstore(histogram, 0, l0, full16)
            reg.vstore(histogram, 128, l1, full16)
            reg.vmem_bar("vst_vld")

        with cbd.vf(mode="simd"):
            full16 = reg.update_mask(128, elem_bits=16)[0]
            lane0 = reg.update_mask(1, elem_bits=16)[0]
            next_k = reg.vload_broadcast(tmp_idx, 0)
            all_ones = reg.vdups(0xFFFF, cbd.dtypes.uint16, mask=full16)
            hist0 = reg.vload(histogram, 0)
            hist1 = reg.vload(histogram, 128)
            candidate0 = reg.vselect(
                reg.varange(0, cbd.dtypes.uint16), all_ones, cond_mask=reg.vge(hist0, next_k, mask=full16))
            candidate1 = reg.vselect(
                reg.varange(128, cbd.dtypes.uint16), all_ones, cond_mask=reg.vge(hist1, next_k, mask=full16))
            low_target = reg.vmin(
                reg.vreduce_min(candidate0, mask=full16), reg.vreduce_min(candidate1, mask=full16), mask=lane0)
            reg.vstore(tmp_idx, 0, low_target, lane0)
            reg.vmem_bar("vst_vld")

            full16 = reg.update_mask(128, elem_bits=16)[0]
            high_target = reg.vreinterpret_lanes(
                reg.vload_broadcast(high_target_carrier, 0, width="b16"), cbd.dtypes.uint16)
            low_target = reg.vload_broadcast(tmp_idx, 0)
            kth = reg.vbitwise_or(reg.vshl(high_target, 8, mask=full16), low_target, mask=full16)
            ureg = reg.vsqueeze_and_storeunalign_init(tmp_idx)
            valid_chunk_count = (valid_len + 127) // 128
            for chunk in cbd.range(valid_chunk_count, unroll=1):
                valid_count = valid_len - chunk * 128
                mask16 = reg.update_mask(valid_count, elem_bits=16)[0]
                keys = reg.vload(sort_key, chunk * 128)
                idx = reg.varange(chunk * 128, cbd.dtypes.uint16)
                reg.vsqueeze_and_storeunalign(tmp_idx, 0, idx, ureg, mask=reg.vgt(keys, kth, mask=mask16))
            for chunk in cbd.range(valid_chunk_count, unroll=1):
                valid_count = valid_len - chunk * 128
                mask16 = reg.update_mask(valid_count, elem_bits=16)[0]
                keys = reg.vload(sort_key, chunk * 128)
                idx = reg.varange(chunk * 128, cbd.dtypes.uint16)
                reg.vsqueeze_and_storeunalign(tmp_idx, 0, idx, ureg, mask=reg.veq(keys, kth, mask=mask16))
            reg.vsqueeze_and_storeunalign_finalize(tmp_idx, 0, ureg)
            reg.vmem_bar("vst_vld")


class LdTopKSelector(QsliRawTopKSelector):
    def __init__(self, rank, topk_capacity, workspace):
        super().__init__(rank, topk_capacity, workspace)
        self.ld_length = min(TOPK_TRUNK_LEN, MAX_MERGE_PARTS * topk_capacity)
        storage_length = ceil_div(self.ld_length, 128) * 128
        self.ld_indices = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.int32, cbd.make_layout((1, storage_length)))
        self.ld_bits = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.uint16, cbd.make_layout((1, storage_length)))

    @cbd.jit
    def merge_ld(self, partial_indices, partial_bits, gm_sparse_indices, gm_selected_value_bits, valid_length,
                 output_offset=0, preloaded=False, write_output=True):
        if not preloaded:
            cbd.mem_copy(cbd.from_tensor(self.ld_indices, layout=cbd.make_layout((1, valid_length))),
                         partial_indices[0:1, 0:valid_length])
            cbd.mem_copy(cbd.from_tensor(self.ld_bits, layout=cbd.make_layout((1, valid_length))),
                         partial_bits[0:1, 0:valid_length])
        current_trunk = self.workspace.merge_key
        with cbd.vf(mode="simd"):
            mask16 = reg.update_mask(64, elem_bits=16)[0]
            mask32 = reg.update_mask(64, elem_bits=32)[0]
            # Preserve the final partial vector when TopK is smaller than 64.
            for chunk in cbd.range((valid_length + 63) // 64, unroll=1):
                count = min(64, valid_length - chunk * 64)
                mask16 = reg.update_mask(count, elem_bits=16)[0]
                mask32 = reg.update_mask(count, elem_bits=32)[0]
                bits = reg.vload(self.ld_bits, chunk * 64)
                indices = reg.vload(self.ld_indices, chunk * 64)
                positive_key = reg.vbitwise_xor(bits, reg.vdups(0x8000, cbd.dtypes.uint16, mask=mask16), mask=mask16)
                negative_key = reg.vbitwise_xor(bits, reg.vdups(0xFFFF, cbd.dtypes.uint16, mask=mask16), mask=mask16)
                negative = reg.veqs(
                    reg.vbitwise_and(bits, reg.vdups(0x8000, cbd.dtypes.uint16, mask=mask16), mask=mask16), 0x8000,
                    mask=mask16)
                keys = reg.vselect(negative_key, positive_key, cond_mask=negative)
                valid32 = reg.vselect(reg.vdups(1, cbd.dtypes.int32, mask=mask32),
                                      reg.vdups(0, cbd.dtypes.int32, mask=mask32),
                                      cond_mask=reg.vges(indices, 0, mask=mask32))
                valid16 = reg.vpack(reg.vreinterpret(valid32, cbd.dtypes.uint32), cbd.dtypes.uint16, part="lower")
                keys = reg.vselect(
                    keys, reg.vdups(0, cbd.dtypes.uint16, mask=mask16), cond_mask=reg.veqs(valid16, 1, mask=mask16))
                reg.vstore(current_trunk, chunk * 64, keys, mask16)
            reg.vmem_bar("vst_vld")
        self._find_indices(current_trunk, valid_length, self.workspace.tmp_idx, self.workspace.histogram,
                           self.workspace.high_target_carrier)
        output_idx_stage = self.output_idx_stage
        out_value_bits = self.output_value_bits_stage
        output_valid_count = cbd.dtypes.int32(self.topk)
        with cbd.vf(mode="simd"):
            for chunk in cbd.range((self.topk + 63) // 64, unroll=1):
                count = self.topk - chunk * 64
                mask32 = reg.update_mask(count, elem_bits=32)[0]
                mask16 = reg.mask_and(reg.update_mask(count, elem_bits=16)[0], reg.update_mask(64, elem_bits=16)[0],
                                      exec_mask=reg.update_mask(64, elem_bits=16)[0])
                positions = reg.vunpack(reg.vload(self.workspace.tmp_idx, chunk * 64), cbd.dtypes.uint32, part="lower")
                indices = reg.vgather(self.ld_indices, reg.vreinterpret(positions, cbd.dtypes.uint32), mask=mask32)
                positions16 = reg.vload(self.workspace.tmp_idx, chunk * 64)
                keys = reg.vgather(current_trunk, positions16, mask=mask16)
                value_bits = reg.vgather(self.ld_bits, positions16, mask=mask16)
                _valid_rank32 = reg.vlts(reg.varange(chunk * 64, cbd.dtypes.uint32), output_valid_count, mask=mask32)
                _valid_rank16 = reg.vlts(reg.varange(chunk * 64, cbd.dtypes.uint16), output_valid_count, mask=mask16)
                key_valid16 = reg.vselect(reg.vdups(1, cbd.dtypes.uint16, mask=mask16),
                                          reg.vdups(0, cbd.dtypes.uint16, mask=mask16),
                                          cond_mask=reg.vges(keys, 1, mask=mask16))
                key_valid32 = reg.vunpack(key_valid16, cbd.dtypes.uint32, part="lower")
                indices = reg.vselect(indices, reg.vdups(-1, cbd.dtypes.int32, mask=mask32),
                                      cond_mask=reg.veqs(key_valid32, 1, mask=mask32))
                valid_flags32 = reg.vselect(reg.vdups(1, cbd.dtypes.int32, mask=mask32),
                                            reg.vdups(0, cbd.dtypes.int32, mask=mask32),
                                            cond_mask=reg.vges(indices, 0, mask=mask32))
                valid_flags16 = reg.vpack(
                    reg.vreinterpret(valid_flags32, cbd.dtypes.uint32), cbd.dtypes.uint16, part="lower")
                indices = reg.vselect(indices, reg.vdups(-1, cbd.dtypes.int32, mask=mask32),
                                      cond_mask=reg.vges(indices, 0, mask=mask32))
                value_bits = reg.vselect(value_bits, reg.vdups(BF16_NEG_INF_BITS, cbd.dtypes.uint16, mask=mask16),
                                         cond_mask=reg.veqs(valid_flags16, 1, mask=mask16))
                indices = reg.vselect(reg.vadds(indices, output_offset, mask=mask32),
                                      reg.vdups(-1, cbd.dtypes.int32, mask=mask32),
                                      cond_mask=reg.veqs(valid_flags32, 1, mask=mask32))
                reg.vstore(output_idx_stage, chunk * 64, indices, mask32)
                reg.vstore(out_value_bits, chunk * 64, value_bits, mask16)
            reg.vmem_bar("vst_vld")
        if write_output:
            cbd.mem_copy(gm_sparse_indices, output_idx_stage[0:1, 0:self.topk])
            cbd.mem_copy(gm_selected_value_bits, out_value_bits[0:1, 0:self.topk])


class LdMergeStage:
    def __init__(self, rank, topk_capacity):
        self.topk = rank
        self.workspace = QsliMergeTopKWorkspace(TOPK_TRUNK_LEN, topk_capacity)
        self.selector = LdTopKSelector(rank, topk_capacity, self.workspace)

    @cbd.jit
    def __call__(self, buffers, rows, options):
        partial_indices, partial_bits, indices, bits, metadata = buffers
        rows, workers, cu_seqlens_q, query_tile_rows = rows
        has_cu, output_offset_address = options
        ld_record_idx = cbd.dtypes.int64(LD_RECORD_START + cbd.get_block_idx() * 2 + cbd.get_subblock_id())
        if metadata[ld_record_idx, 0] != 0:
            batch_idx = cbd.dtypes.int64(metadata[ld_record_idx, 1])
            query_begin = cbd.dtypes.int64(0)
            if has_cu:
                query_begin = cbd.dtypes.int64(cu_seqlens_q[batch_idx])
            row_base = query_begin + cbd.dtypes.int64(metadata[ld_record_idx, 2]) * query_tile_rows
            workspace_begin = cbd.dtypes.int64(metadata[ld_record_idx, 3])
            part_count = cbd.dtypes.int64(metadata[ld_record_idx, 4])
            m_begin = cbd.dtypes.int64(metadata[ld_record_idx, 5])
            m_end = m_begin + cbd.dtypes.int64(metadata[ld_record_idx, 6])
            for m in cbd.range(m_begin, m_end, unroll=1):
                row = row_base + m
                output_offset = cbd.dtypes.int32(0)
                if output_offset_address != 0:
                    offsets = cbd.make_tensor(cbd.tensor.make_pointer(
                                              cbd.dtypes.int32, cbd.dtypes.int64(output_offset_address), cbd.MemLoc.GM),
                                              cbd.make_layout((rows, 1), stride=(1, 1)))
                    output_offset = offsets[row, 0]
                round_parts = min(MAX_MERGE_PARTS, TOPK_TRUNK_LEN // self.topk) - 1
                aligned = self.topk % 16 == 0
                for first in cbd.range(0, part_count, round_parts, unroll=1):
                    count = min(part_count - first, round_parts)
                    carry = cbd.dtypes.int64((1 if first > 0 else 0))
                    cbd.ops.sync.vec_sync_notify(cbd.PIPE.V, cbd.PIPE.MTE2, 5)
                    cbd.ops.sync.vec_sync_wait(cbd.PIPE.V, cbd.PIPE.MTE2, 5)
                    if first > 0:
                        if not aligned:
                            # Carry remains in UB until the final merge round.
                            cbd.mem_copy(
                                cbd.from_tensor(self.selector.ld_indices, layout=cbd.make_layout((1, self.topk))),
                                self.selector.output_idx_stage[0:1, 0:self.topk])
                            cbd.mem_copy(cbd.from_tensor(self.selector.ld_bits, layout=cbd.make_layout((1, self.topk))),
                                         self.selector.output_value_bits_stage[0:1, 0:self.topk])
                        else:
                            cbd.mem_copy(
                                cbd.from_tensor(self.selector.ld_indices, layout=cbd.make_layout((1, self.topk))),
                                indices[row:row + 1, 0:self.topk])
                            cbd.mem_copy(cbd.from_tensor(self.selector.ld_bits, layout=cbd.make_layout((1, self.topk))),
                                         bits[row:row + 1, 0:self.topk])
                    for part in cbd.range(0, count, unroll=1):
                        source_row = (workspace_begin + first + part) * query_tile_rows + m
                        if not aligned:
                            # Packed row offsets are not DMA aligned; keep these copies on the scalar unit.
                            for element in cbd.range(self.topk, unroll=1):
                                destination = (part + carry) * self.topk + element
                                self.selector.ld_indices[0, destination] = partial_indices[source_row, element]
                                self.selector.ld_bits[0, destination] = partial_bits[source_row, element]
                        else:
                            cbd.mem_copy(self.selector.ld_indices[0:1,
                                         (part + carry) * self.topk:(part + carry + 1) * self.topk],
                                         partial_indices[source_row:source_row + 1, 0:self.topk])
                            cbd.mem_copy(
                                self.selector.ld_bits[0:1, (part + carry) * self.topk:(part + carry + 1) * self.topk],
                                partial_bits[source_row:source_row + 1, 0:self.topk])
                    cbd.ops.sync.vec_sync_notify(cbd.PIPE.MTE2, cbd.PIPE.V, 5)
                    cbd.ops.sync.vec_sync_wait(cbd.PIPE.MTE2, cbd.PIPE.V, 5)
                    offset = cbd.dtypes.int32((output_offset if first + count == part_count else 0))
                    self.selector.merge_ld(partial_indices, partial_bits, indices[row:row + 1, 0:self.topk],
                                           bits[row:row + 1, 0:self.topk], (count + carry) * self.topk, offset,
                                           True, first + count == part_count if not aligned else True)
                    cbd.ops.sync.vec_sync_notify(cbd.PIPE.MTE3, cbd.PIPE.MTE2, 5)
                    cbd.ops.sync.vec_sync_wait(cbd.PIPE.MTE3, cbd.PIPE.MTE2, 5)


class QsliLocalTopKWorkspace:
    """Only radix scratch is needed for QSLI's single candidate trunk."""

    def __init__(self, max_trunk_len, max_topk):
        self.max_trunk_len = int(max_trunk_len)
        self.max_topk = int(max_topk)
        self.merge_len_pad = ceil_div(ceil_div(self.max_topk, 256) * 256 + self.max_trunk_len, 128) * 128
        self.tmp_idx = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.uint16, cbd.make_layout((self.merge_len_pad,)))
        self.histogram = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.uint16, cbd.make_layout((256,)))
        self.high_target_carrier = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.int32, cbd.make_layout((64,)))


class QsliLocalTopKSelector(QsliRawTopKSelector):
    """QSLI scores fit one 16K trunk; select directly from the producer UB."""

    @cbd.jit
    def select_local(self, keys, total_tokens, output_valid_count, gm_indices, gm_bits, need_values):
        with cbd.vf(mode="simd"):
            full16 = reg.update_mask(128, elem_bits=16)[0]
            zero = reg.vdups(0, cbd.dtypes.uint16, mask=full16)
            for chunk in cbd.range(total_tokens // 128, (self.topk + 127) // 128, unroll=1):
                reg.vstore(keys, chunk * 128, zero, full16)
            reg.vmem_bar("vst_vld")
        self._find_indices(keys, max(total_tokens, self.topk), self.workspace.tmp_idx, self.workspace.histogram,
                           self.workspace.high_target_carrier)
        with cbd.vf(mode="simd"):
            for chunk in cbd.range((self.topk + 63) // 64, unroll=1):
                mask = reg.update_mask(self.topk - chunk * 64, elem_bits=32)[0]
                positions = reg.vunpack(reg.vload(self.workspace.tmp_idx, chunk * 64), cbd.dtypes.uint32, part="lower")
                valid = reg.vlts(reg.varange(chunk * 64, cbd.dtypes.uint32), output_valid_count, mask=mask)
                reg.vstore(self.output_idx_stage, chunk * 64, reg.vselect(reg.vreinterpret(positions, cbd.dtypes.int32),
                           reg.vdups(-1, cbd.dtypes.int32, mask=mask), cond_mask=valid), mask)
            reg.vmem_bar("vst_vld")
        if need_values != 0:
            with cbd.vf(mode="simd"):
                for chunk in cbd.range((self.topk + 127) // 128, unroll=1):
                    mask = reg.update_mask(self.topk - chunk * 128, elem_bits=16)[0]
                    pos = reg.vload(self.workspace.tmp_idx, chunk * 128)
                    selected = reg.vgather(keys, pos, mask=mask)
                    sign = reg.vdups(0x8000, cbd.dtypes.uint16, mask=mask)
                    positive = reg.veq(reg.vbitwise_and(selected, sign, mask=mask), sign, mask=mask)
                    bits = reg.vselect(
                        reg.vbitwise_xor(selected, sign, mask=mask),
                        reg.vbitwise_xor(selected, reg.vdups(0xFFFF, cbd.dtypes.uint16, mask=mask), mask=mask),
                        cond_mask=positive)
                    valid = reg.vlts(reg.varange(chunk * 128, cbd.dtypes.uint16), output_valid_count, mask=mask)
                    reg.vstore(self.output_value_bits_stage, chunk * 128, reg.vselect(
                               bits, reg.vdups(BF16_NEG_INF_BITS, cbd.dtypes.uint16, mask=mask), cond_mask=valid),
                               mask)
                reg.vmem_bar("vst_vld")
            cbd.mem_copy(gm_bits, self.output_value_bits_stage[0:1, 0:self.topk])


class QsliCube:
    """AIC-owned native MXFP4 QK resources."""

    def __init__(self):
        self.tile_m = N1
        self.q_l1 = cbd.RingBuffer(cbd.MemLoc.L1, cbd.dtypes.fp4x2_e2m1, cbd.make_layout((self.tile_m, LOGICAL_D)),
                                   depth=1, data_format="nz")
        self.k_l1 = cbd.RingBuffer(
            cbd.MemLoc.L1, cbd.dtypes.fp4x2_e2m1, cbd.make_layout((TILE_N, LOGICAL_D)), depth=2, data_format="nz")
        self.q_scale_l1 = cbd.Buffer(cbd.MemLoc.L1, cbd.dtypes.float8_e8m0, cbd.make_layout((4, self.tile_m)),
                                     data_format="nz")
        self.k_scale_l1 = cbd.RingBuffer(
            cbd.MemLoc.L1, cbd.dtypes.float8_e8m0, cbd.make_layout((4, TILE_N)), depth=2, data_format="nz")
        self.l0a = cbd.RingBuffer(cbd.MemLoc.L0A, cbd.dtypes.fp4x2_e2m1, cbd.make_layout((self.tile_m, LOGICAL_D)),
                                  depth=1)
        self.l0b = cbd.RingBuffer(
            cbd.MemLoc.L0B, cbd.dtypes.fp4x2_e2m1, cbd.make_layout((TILE_N, LOGICAL_D)), depth=2, data_format="nz")
        # 单槽 32 * 512 * 4 = 65536 字节；两槽交替供 MAC 与 FIXP 使用。
        self.l0c = cbd.RingBuffer(cbd.MemLoc.L0C, cbd.dtypes.float32, cbd.make_layout((self.tile_m, TILE_N)), depth=2)
        self.scale_a = None
        self.scale_b = None

    def load_query(self, query, query_scale):
        cbd.mem_copy(cbd.from_tensor(self.q_l1.next_write(), dtype=cbd.dtypes.uint8,
                     layout=cbd.make_layout((self.tile_m, PACKED_D)), data_format="nz"), query)
        cbd.mem_copy(self.q_scale_l1.permute(1, 0), query_scale, options=self.scale_a)
        cbd.mem_copy(self.l0a.next_write(), self.q_l1.next_read(),
                     options=cbd.copy_options(mx_scale=self.q_scale_l1.permute(1, 0)))

    def compute_qk(self, key_tile, key_scale_tile, qk_handoff, slot):
        cbd.mem_copy(self.k_l1.next_write(), key_tile)
        cbd.mem_copy(self.k_scale_l1.next_write(), key_scale_tile.flatten(1, 2).permute(1, 0), options=self.scale_b)
        cbd.mem_copy(self.l0b.next_write(), self.k_l1.next_read(),
                     options=cbd.copy_options(mx_scale=self.k_scale_l1.next_read()))
        l0c = self.l0c.next_write()
        cbd.matmul(l0c, self.l0a.next_read(), self.l0b.next_read(), init=True, mx_mode=True, unit_flag=0)
        l0c_read = self.l0c.next_read()
        cbd.cube_sync_intra_wait(cbd.PIPE.FIXPIPE, 4 + slot)
        cbd.cube_sync_intra_wait(cbd.PIPE.FIXPIPE, 20 + slot)
        destination = cbd.tile_slice(qk_handoff, (self.tile_m, TILE_N // 2), (slot, 0))
        cbd.mem_copy(destination, cbd.tile_slice(l0c_read, (self.tile_m, TILE_N // 2), (0, 0)),
                     options=cbd.copy_options(dst_subblock=0, unit_flag=0))
        cbd.mem_copy(destination, cbd.tile_slice(l0c_read, (self.tile_m, TILE_N // 2), (0, 1)),
                     options=cbd.copy_options(dst_subblock=1, unit_flag=0))
        cbd.cube_sync_intra_arrive(cbd.PIPE.FIXPIPE, 14 + slot)
        cbd.cube_sync_intra_arrive(cbd.PIPE.FIXPIPE, 30 + slot)


def _split_page(value, reciprocal, divisor, mask):
    _, page = reg.vmull(value, reciprocal, cbd.dtypes.uint32, mask=mask)
    product = reg.vmul(page, divisor, mask=mask)
    page = reg.vselect(reg.vsub(page, reg.vdups(1, cbd.dtypes.uint32, mask=mask), mask=mask), page,
                       cond_mask=reg.vgt(product, value, mask=mask))
    return page, reg.vsub(value, reg.vmul(page, divisor, mask=mask), mask=mask)


class QsliVector0:
    """Each AIV gathers packed K/scales through two UB buffers into the GM ring."""

    def __init__(self, subblock_idx, blocks_per_page=None, page_reciprocal=None):
        self.subblock_idx = subblock_idx
        self.blocks_per_page = blocks_per_page
        self.page_reciprocal = page_reciprocal
        self._allocate_buffers()

    def _allocate_buffers(self):
        # 每个 AIV 每槽接收 32 个候选块：32 * 544 = 17408 字节。
        # 两槽交替承担 MTE2 搬入和 MTE3 搬出，生命周期仍沿用原有同步。
        self.packed_buffers = [
            cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.uint8, cbd.make_layout((CANDIDATE_BLOCKS_PER_AIV, PACKED_BLOCK_BYTES)))
            for _ in range(V0_BUFFER_COUNT)]
        self.candidate_ub = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.int32, cbd.make_layout((1, CANDIDATE_CAPACITY)))
        self.pair_swaps = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.uint32, cbd.make_layout((1, CANDIDATE_CAPACITY // 2)))
        self.physical_blocks = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.uint32,
                                          cbd.make_layout((1, CANDIDATE_CAPACITY * 2)))
        self.pa_table_capacity = PA_TABLE_CACHE_ENTRIES  # UB cache capacity; larger tables use the scalar path.
        self.page_table_ub = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.int32, cbd.make_layout((1, self.pa_table_capacity)))

    @cbd.jit
    def preload_table(self, table, batch, has_block_table):
        if has_block_table and table.shape[1] <= self.pa_table_capacity:
            cbd.mem_copy(self.page_table_ub[0:1, 0:table.shape[1]], table[batch:batch + 1, 0:table.shape[1]])
            # Complete the page-table DMA before issuing address generation for this batch.
            cbd.ops.sync.vec_sync_notify(cbd.PIPE.MTE2, cbd.PIPE.S, 7)
            cbd.ops.sync.vec_sync_wait(cbd.PIPE.MTE2, cbd.PIPE.S, 7)

    @cbd.jit
    def prepare_addresses(self, candidates, row, valid_blocks, key_stride, candidate_begin, candidate_end,
                          key_extent_bytes, table_length, has_block_table):
        if has_block_table and table_length <= self.pa_table_capacity:
            if key_extent_bytes <= MAX_PACKED_ADDRESS32_BYTES:
                self._prepare_addresses32(candidates, row, valid_blocks, key_stride, candidate_begin, candidate_end)
            else:
                self._prepare_addresses64(candidates, row, valid_blocks, key_stride, candidate_begin, candidate_end)
        else:
            # The scalar fallback preserves candidate order.
            with cbd.vf(mode="simd"):
                mask = reg.full_mask()
                zero = reg.vdups(0, cbd.dtypes.uint32, mask=mask)
                for chunk in cbd.range(CANDIDATE_CAPACITY // 128, unroll=1):
                    reg.vstore(self.pair_swaps, chunk * 64, zero, mask)

    @cbd.jit
    def _prepare_addresses32(self, candidates, row, valid_blocks, key_stride, candidate_begin, candidate_end):
        cbd.mem_copy(self.candidate_ub,
                     cbd.tile_slice(candidates, (1, 1, CANDIDATE_CAPACITY), (row, 0, 0)).view(1, CANDIDATE_CAPACITY))
        cbd.ops.sync.vec_sync_notify(cbd.PIPE.MTE2, cbd.PIPE.V, 0)
        cbd.ops.sync.vec_sync_wait(cbd.PIPE.MTE2, cbd.PIPE.V, 0)
        with cbd.vf(mode="simd"):
            mask = reg.full_mask()
            all_lanes = mask
            lane_position = reg.varange(0, cbd.dtypes.uint32)
            lane = lane_position
            in_half = reg.vbitwise_and(lane_position, reg.vdups(31, cbd.dtypes.uint32, mask=mask), mask=mask)
            next_tile = reg.vmuls(reg.vshr(lane_position, 5, mask=mask), 64, mask=mask)
            position_offsets = reg.vadd(in_half, next_tile, mask=mask)
            reciprocal = reg.vdups(self.page_reciprocal, cbd.dtypes.uint32, mask=mask)
            divisor = reg.vdups(self.blocks_per_page, cbd.dtypes.uint32, mask=mask)
            stride_low = reg.vdups(cbd.dtypes.uint32(key_stride % 4294967296), cbd.dtypes.uint32, mask=mask)
            even_lane = reg.vbitwise_and(lane, reg.vdups(0xFFFFFFFE, cbd.dtypes.uint32, mask=mask), mask=mask)
            odd_lane = reg.vadd(even_lane, reg.vdups(1, cbd.dtypes.uint32, mask=mask), mask=mask)
            one = reg.vdups(1, cbd.dtypes.uint32, mask=mask)
            zero = reg.vdups(0, cbd.dtypes.uint32, mask=mask)
            for chunk in cbd.range(candidate_begin // 64, candidate_end // 64, 2, unroll=1):
                logical_position = reg.vadds(
                    position_offsets, cbd.dtypes.uint32(chunk * 64 + self.subblock_idx * 32), mask=mask)
                safe_position = reg.vmins(logical_position, cbd.dtypes.uint32(valid_blocks - 1), mask=mask)
                candidate = reg.vmaxs(reg.vgather(self.candidate_ub, safe_position, mask=mask), 0, mask=mask)
                unsigned_candidate = reg.vreinterpret(candidate, cbd.dtypes.uint32)
                page, offset = _split_page(unsigned_candidate, reciprocal, divisor, mask)
                physical = reg.vgather(self.page_table_ub, reg.vreinterpret(page, cbd.dtypes.uint32), mask=mask)
                physical = reg.vreinterpret(physical, cbd.dtypes.uint32)
                low = reg.vmul(physical, stride_low, mask=mask)
                offset_bytes = reg.vreinterpret(reg.vmuls(offset, PACKED_BLOCK_BYTES, mask=mask), cbd.dtypes.uint32)
                low = reg.vadd(low, offset_bytes, mask=mask)
                even_low = reg.vgather_reg(low, even_lane)
                odd_low = reg.vgather_reg(low, odd_lane)
                low_gt = reg.vselect(one, zero, cond_mask=reg.vgt(even_low, odd_low, mask=all_lanes))
                swap = low_gt
                permutation = reg.vbitwise_xor(lane, swap, mask=all_lanes)
                low = reg.vgather_reg(low, permutation)
                reg.vstore(self.pair_swaps, chunk * 32, reg.vmuls(swap, 4, mask=all_lanes),
                           reg.update_mask((candidate_end // 64 - chunk) * 32, elem_bits=32)[0])
                reg.vstore(self.physical_blocks, chunk * 32, low,
                           reg.update_mask((candidate_end // 64 - chunk) * 32, elem_bits=32)[0])
        cbd.ops.sync.vec_sync_notify(cbd.PIPE.V, cbd.PIPE.S, 6)
        cbd.ops.sync.vec_sync_wait(cbd.PIPE.V, cbd.PIPE.S, 6)

    @cbd.jit
    def _prepare_addresses64(self, candidates, row, valid_blocks, key_stride, candidate_begin, candidate_end):
        cbd.mem_copy(self.candidate_ub,
                     cbd.tile_slice(candidates, (1, 1, CANDIDATE_CAPACITY), (row, 0, 0)).view(1, CANDIDATE_CAPACITY))
        cbd.ops.sync.vec_sync_notify(cbd.PIPE.MTE2, cbd.PIPE.V, 0)
        cbd.ops.sync.vec_sync_wait(cbd.PIPE.MTE2, cbd.PIPE.V, 0)
        with cbd.vf(mode="simd"):
            mask = reg.full_mask()
            all_lanes = mask
            lane_position = reg.varange(0, cbd.dtypes.uint32)
            lane = lane_position
            in_half = reg.vbitwise_and(lane_position, reg.vdups(31, cbd.dtypes.uint32, mask=mask), mask=mask)
            next_tile = reg.vmuls(reg.vshr(lane_position, 5, mask=mask), 64, mask=mask)
            position_offsets = reg.vadd(in_half, next_tile, mask=mask)
            reciprocal = reg.vdups(self.page_reciprocal, cbd.dtypes.uint32, mask=mask)
            divisor = reg.vdups(self.blocks_per_page, cbd.dtypes.uint32, mask=mask)
            stride_low = reg.vdups(cbd.dtypes.uint32(key_stride % 4294967296), cbd.dtypes.uint32, mask=mask)
            stride_high = reg.vdups(cbd.dtypes.uint32(key_stride // 4294967296), cbd.dtypes.uint32, mask=mask)
            even_lane = reg.vbitwise_and(lane, reg.vdups(0xFFFFFFFE, cbd.dtypes.uint32, mask=mask), mask=mask)
            odd_lane = reg.vadd(even_lane, reg.vdups(1, cbd.dtypes.uint32, mask=mask), mask=mask)
            one = reg.vdups(1, cbd.dtypes.uint32, mask=mask)
            zero = reg.vdups(0, cbd.dtypes.uint32, mask=mask)
            for chunk in cbd.range(candidate_begin // 64, candidate_end // 64, 2, unroll=1):
                logical_position = reg.vadds(
                    position_offsets, cbd.dtypes.uint32(chunk * 64 + self.subblock_idx * 32), mask=mask)
                safe_position = reg.vmins(logical_position, cbd.dtypes.uint32(valid_blocks - 1), mask=mask)
                candidate = reg.vmaxs(reg.vgather(self.candidate_ub, safe_position, mask=mask), 0, mask=mask)
                unsigned_candidate = reg.vreinterpret(candidate, cbd.dtypes.uint32)
                page, offset = _split_page(unsigned_candidate, reciprocal, divisor, mask)
                physical = reg.vgather(self.page_table_ub, reg.vreinterpret(page, cbd.dtypes.uint32), mask=mask)
                physical = reg.vreinterpret(physical, cbd.dtypes.uint32)
                low, high = reg.vmull(physical, stride_low, cbd.dtypes.uint32, mask=mask)
                offset_bytes = reg.vreinterpret(reg.vmuls(offset, PACKED_BLOCK_BYTES, mask=mask), cbd.dtypes.uint32)
                carry, low = reg.vaddco(low, offset_bytes, mask=mask)
                carry_out, high = reg.vaddc(high, reg.vmul(physical, stride_high, mask=mask), carry, mask=mask)
                even_low = reg.vgather_reg(low, even_lane)
                odd_low = reg.vgather_reg(low, odd_lane)
                even_high = reg.vgather_reg(high, even_lane)
                odd_high = reg.vgather_reg(high, odd_lane)
                low_gt = reg.vselect(one, zero, cond_mask=reg.vgt(even_low, odd_low, mask=all_lanes))
                high_gt = reg.vselect(one, zero, cond_mask=reg.vgt(even_high, odd_high, mask=all_lanes))
                swap = reg.vselect(low_gt, high_gt, cond_mask=reg.veq(even_high, odd_high, mask=all_lanes))
                permutation = reg.vbitwise_xor(lane, swap, mask=all_lanes)
                low = reg.vgather_reg(low, permutation)
                high = reg.vgather_reg(high, permutation)
                reg.vstore(self.pair_swaps, chunk * 32, reg.vmuls(swap, 4, mask=all_lanes),
                           reg.update_mask((candidate_end // 64 - chunk) * 32, elem_bits=32)[0])
                interleaved0, interleaved1 = reg.vinterleave(low, high)
                store_mask = reg.full_mask()
                reg.vstore(self.physical_blocks, chunk * 64, interleaved0, store_mask)
                reg.vstore(self.physical_blocks, chunk * 64 + 64, interleaved1,
                           reg.update_mask((candidate_end // 64 - chunk - 1) * 64, elem_bits=32)[0])
        cbd.ops.sync.vec_sync_notify(cbd.PIPE.V, cbd.PIPE.S, 6)
        cbd.ops.sync.vec_sync_wait(cbd.PIPE.V, cbd.PIPE.S, 6)

    @cbd.jit
    def _gather_half(self, source, task, staging):
        half, key, candidate_block_indices, candidate_block_length, block_table = source
        task_query_row, batch_idx, candidate_tile = task
        staging_key, staging_scale, task_idx, has_block_table, packed_ub, slot = staging
        if not has_block_table or block_table.shape[1] > self.pa_table_capacity:
            self._gather_half_scalar(
                _QsliVector0GatherHalfSource(half=half, key=key, candidate_block_indices=candidate_block_indices,
                candidate_block_length=candidate_block_length, block_table=block_table), _QsliVector0GatherHalfTask(
                task_query_row=task_query_row, batch_idx=batch_idx, candidate_tile=candidate_tile),
                _QsliVector0GatherHalfStaging(staging_key=staging_key, staging_scale=staging_scale, task_idx=task_idx,
                has_block_table=has_block_table, packed_ub=packed_ub, slot=slot))
        elif cbd.dtypes.int64(key.shape[0]) * cbd.dtypes.int64(key.stride[0]) <= 2147483648:
            self._gather_half32(
                _QsliVector0GatherHalfSource(half=half, key=key, candidate_block_indices=candidate_block_indices,
                candidate_block_length=candidate_block_length, block_table=block_table), _QsliVector0GatherHalfTask(
                task_query_row=task_query_row, batch_idx=batch_idx, candidate_tile=candidate_tile),
                _QsliVector0GatherHalfStaging(staging_key=staging_key, staging_scale=staging_scale, task_idx=task_idx,
                has_block_table=has_block_table, packed_ub=packed_ub, slot=slot))
        else:
            self._gather_half64(
                _QsliVector0GatherHalfSource(half=half, key=key, candidate_block_indices=candidate_block_indices,
                candidate_block_length=candidate_block_length, block_table=block_table), _QsliVector0GatherHalfTask(
                task_query_row=task_query_row, batch_idx=batch_idx, candidate_tile=candidate_tile),
                _QsliVector0GatherHalfStaging(staging_key=staging_key, staging_scale=staging_scale, task_idx=task_idx,
                has_block_table=has_block_table, packed_ub=packed_ub, slot=slot))

    @cbd.jit
    def _gather_half_scalar(self, source, task, staging):
        half, key, candidate_block_indices, candidate_block_length, block_table = source
        task_query_row, batch_idx, candidate_tile = task
        staging_key, staging_scale, task_idx, has_block_table, packed_ub, slot = staging
        staging_row = (cbd.dtypes.int64(task_idx) * STAGING_DEPTH + cbd.dtypes.int64(candidate_tile) % STAGING_DEPTH
                       ) * TILE_N + cbd.dtypes.int64(half) * (TILE_N // 2)
        first_candidate = (cbd.dtypes.int64(candidate_tile) * CANDIDATE_BLOCKS_PER_TILE
                           + cbd.dtypes.int64(half) * CANDIDATE_BLOCKS_PER_AIV)
        valid_blocks = cbd.dtypes.int64(candidate_block_length)
        if slot == 0:
            cbd.ops.sync.vec_sync_wait(cbd.PIPE.MTE3, cbd.PIPE.MTE2, 2)
        else:
            cbd.ops.sync.vec_sync_wait(cbd.PIPE.MTE3, cbd.PIPE.MTE2, 3)
        if self.batch_consistency != 0:
            for block_idx in range(CANDIDATE_BLOCKS_PER_AIV):
                pos = first_candidate + block_idx
                safe_pos = cbd.dtypes.int64((pos if pos < valid_blocks else valid_blocks - 1))
                block = cbd.dtypes.int64(candidate_block_indices[task_query_row, 0, safe_pos])
                page = block // self.blocks_per_page
                within_page = block % self.blocks_per_page
                physical = page
                if has_block_table:
                    physical = cbd.dtypes.int64(block_table[batch_idx, page])
                address = physical * key.stride[0] + within_page * PACKED_BLOCK_BYTES
                _copy_pa_row(packed_ub, block_idx, key, self.key_storage, address)
        else:
            for pair in range(CANDIDATE_BLOCKS_PER_AIV // 2):
                addresses = []
                for item in cbd.range_constexpr(2):
                    block_idx = pair * 2 + item
                    pos = first_candidate + block_idx
                    safe_pos = cbd.dtypes.int64((pos if pos < valid_blocks else valid_blocks - 1))
                    block = cbd.dtypes.int64(candidate_block_indices[task_query_row, 0, safe_pos])
                    page = block // self.blocks_per_page
                    within_page = block % self.blocks_per_page
                    physical = page
                    if has_block_table:
                        physical = cbd.dtypes.int64(block_table[batch_idx, page])
                    address = physical * key.stride[0] + within_page * PACKED_BLOCK_BYTES
                    addresses.append(address)
                _copy_pa_pair(packed_ub, pair, key, self.key_storage, addresses[0], addresses[1])
        cbd.ops.sync.vec_sync_notify(cbd.PIPE.MTE2, cbd.PIPE.MTE3, 2)
        cbd.ops.sync.vec_sync_wait(cbd.PIPE.MTE2, cbd.PIPE.MTE3, 2)
        _publish_packed_k(packed_ub, staging_key, staging_scale, staging_row)
        if slot == 0:
            cbd.ops.sync.vec_sync_notify(cbd.PIPE.MTE3, cbd.PIPE.MTE2, 2)
        else:
            cbd.ops.sync.vec_sync_notify(cbd.PIPE.MTE3, cbd.PIPE.MTE2, 3)

    @cbd.jit
    def _gather_half32(self, source, task, staging):
        half, key, candidate_block_indices, candidate_block_length, block_table = source
        task_query_row, batch_idx, candidate_tile = task
        staging_key, staging_scale, task_idx, has_block_table, packed_ub, slot = staging
        staging_row = (cbd.dtypes.int64(task_idx) * STAGING_DEPTH + cbd.dtypes.int64(candidate_tile) % STAGING_DEPTH
                       ) * TILE_N + cbd.dtypes.int64(half) * (TILE_N // 2)
        first_candidate = cbd.dtypes.int64(candidate_tile) * CANDIDATE_BLOCKS_PER_AIV
        _valid_blocks = cbd.dtypes.int64(candidate_block_length)
        if slot == 0:
            cbd.ops.sync.vec_sync_wait(cbd.PIPE.MTE3, cbd.PIPE.MTE2, 2)
        else:
            cbd.ops.sync.vec_sync_wait(cbd.PIPE.MTE3, cbd.PIPE.MTE2, 3)
        if self.batch_consistency != 0:
            for block_idx in range(CANDIDATE_BLOCKS_PER_AIV):
                pos = first_candidate + block_idx
                address = cbd.dtypes.int64(self.physical_blocks[0, pos])
                _copy_pa_row(packed_ub, block_idx, key, self.key_storage, address)
        else:
            for pair in range(CANDIDATE_BLOCKS_PER_AIV // 2):
                packed_pair = cbd.from_tensor(
                    self.physical_blocks, cbd.dtypes.uint64, cbd.make_layout((1, CANDIDATE_CAPACITY // 2))
                    )[0, first_candidate // 2 + pair]
                first = cbd.dtypes.int64(cbd.dtypes.uint32(packed_pair))
                second = cbd.dtypes.int64(packed_pair // 4294967296)
                _copy_pa_pair(packed_ub, pair, key, self.key_storage, first, second)
        cbd.ops.sync.vec_sync_notify(cbd.PIPE.MTE2, cbd.PIPE.MTE3, 2)
        cbd.ops.sync.vec_sync_wait(cbd.PIPE.MTE2, cbd.PIPE.MTE3, 2)
        _publish_packed_k(packed_ub, staging_key, staging_scale, staging_row)
        if slot == 0:
            cbd.ops.sync.vec_sync_notify(cbd.PIPE.MTE3, cbd.PIPE.MTE2, 2)
        else:
            cbd.ops.sync.vec_sync_notify(cbd.PIPE.MTE3, cbd.PIPE.MTE2, 3)

    @cbd.jit
    def _gather_half64(self, source, task, staging):
        half, key, candidate_block_indices, candidate_block_length, block_table = source
        task_query_row, batch_idx, candidate_tile = task
        staging_key, staging_scale, task_idx, has_block_table, packed_ub, slot = staging
        staging_row = (cbd.dtypes.int64(task_idx) * STAGING_DEPTH + cbd.dtypes.int64(candidate_tile) % STAGING_DEPTH
                       ) * TILE_N + cbd.dtypes.int64(half) * (TILE_N // 2)
        first_candidate = cbd.dtypes.int64(candidate_tile) * CANDIDATE_BLOCKS_PER_AIV
        _valid_blocks = cbd.dtypes.int64(candidate_block_length)
        if slot == 0:
            cbd.ops.sync.vec_sync_wait(cbd.PIPE.MTE3, cbd.PIPE.MTE2, 2)
        else:
            cbd.ops.sync.vec_sync_wait(cbd.PIPE.MTE3, cbd.PIPE.MTE2, 3)
        if self.batch_consistency != 0:
            for block_idx in range(CANDIDATE_BLOCKS_PER_AIV):
                pos = first_candidate + block_idx
                address = cbd.from_tensor(self.physical_blocks, cbd.dtypes.int64,
                                          cbd.make_layout((1, CANDIDATE_CAPACITY)))[0, pos]
                _copy_pa_row(packed_ub, block_idx, key, self.key_storage, address)
        else:
            for pair in range(CANDIDATE_BLOCKS_PER_AIV // 2):
                first = cbd.from_tensor(self.physical_blocks, cbd.dtypes.int64,
                                        cbd.make_layout((1, CANDIDATE_CAPACITY)))[0, first_candidate + pair * 2]
                second = cbd.from_tensor(self.physical_blocks, cbd.dtypes.int64,
                                         cbd.make_layout((1, CANDIDATE_CAPACITY)))[0, first_candidate + pair * 2 + 1]
                _copy_pa_pair(packed_ub, pair, key, self.key_storage, first, second)
        cbd.ops.sync.vec_sync_notify(cbd.PIPE.MTE2, cbd.PIPE.MTE3, 2)
        cbd.ops.sync.vec_sync_wait(cbd.PIPE.MTE2, cbd.PIPE.MTE3, 2)
        _publish_packed_k(packed_ub, staging_key, staging_scale, staging_row)
        if slot == 0:
            cbd.ops.sync.vec_sync_notify(cbd.PIPE.MTE3, cbd.PIPE.MTE2, 2)
        else:
            cbd.ops.sync.vec_sync_notify(cbd.PIPE.MTE3, cbd.PIPE.MTE2, 3)

    @cbd.jit
    def gather(self, source, task, staging):
        key, candidate_block_indices, candidate_block_length, block_table = source
        task_query_row, batch_idx, candidate_tile = task
        staging_key, staging_scale, task_idx, has_block_table = staging
        for slot in cbd.range_constexpr(2):
            if candidate_tile % 2 == slot:
                self._gather_half(
                    _QsliVector0GatherHalfSource(half=self.subblock_idx, key=key,
                    candidate_block_indices=candidate_block_indices, candidate_block_length=candidate_block_length,
                    block_table=block_table), _QsliVector0GatherHalfTask(task_query_row=task_query_row,
                    batch_idx=batch_idx, candidate_tile=candidate_tile),
                    _QsliVector0GatherHalfStaging(staging_key=staging_key, staging_scale=staging_scale,
                    task_idx=task_idx, has_block_table=has_block_table, packed_ub=self.packed_buffers[slot], slot=slot))
        cbd.vec_sync_intra_arrive(cbd.PIPE.MTE3, VECTOR0_READY_ID + candidate_tile % STAGING_DEPTH)

    @cbd.jit
    def begin_buffers(self):
        for slot in cbd.range_constexpr(2):
            cbd.ops.sync.vec_sync_notify(cbd.PIPE.MTE3, cbd.PIPE.MTE2, 2 + slot)

    @cbd.jit
    def drain_buffers(self):
        for slot in cbd.range_constexpr(2):
            cbd.ops.sync.vec_sync_wait(cbd.PIPE.MTE3, cbd.PIPE.MTE2, 2 + slot)

    @cbd.jit
    def wait_ready(self, tile):
        slot = tile % STAGING_DEPTH
        cbd.cube_sync_intra_wait(cbd.PIPE.MTE2, VECTOR0_READY_ID + slot)
        cbd.cube_sync_intra_wait(cbd.PIPE.MTE2, VECTOR0_READY_ID + slot + 16)

    @cbd.jit
    def await_slot(self, tile):
        cbd.vec_sync_intra_wait(cbd.PIPE.MTE2, 10 + tile % STAGING_DEPTH)

    @cbd.jit
    def signal_consumed(self, tile):
        slot = tile % STAGING_DEPTH
        cbd.cube_sync_intra_arrive(cbd.PIPE.MTE2, 10 + slot)
        cbd.cube_sync_intra_arrive(cbd.PIPE.MTE2, 26 + slot)


class QsliVector1:
    """Compute the one-query QSLI score row and its logical token payload."""

    def __init__(self, tokens, n1):
        self.n1 = n1
        self.tokens = int(tokens)
        self.weight_ub = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.float32, cbd.make_layout((1, N1)))
        self.weight_bf16 = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.bfloat16, cbd.make_layout((N1,)))
        self.key_ub = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.uint16, cbd.make_layout((1, TOPK_TRUNK_LEN)))
        self.valid_counts = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.int32, cbd.make_layout((CANDIDATE_CAPACITY,)))
        self.valid_ub = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.uint16, cbd.make_layout((TILE_N,)))

    @cbd.jit
    def load_weights(self, weights, task_query_row):
        cbd.mem_copy(self.weight_ub[0:1, 0:self.n1], weights[task_query_row:task_query_row + 1, 0:self.n1])
        with cbd.vf(mode="simd"):
            mask = reg.update_mask(self.n1, elem_bits=32)[0]
            value = reg.vcast(
                reg.vload(self.weight_ub, 0), cbd.dtypes.bfloat16, mask=mask, reg_layout=reg.RegLayout.ZERO)
            packed = reg.vpack(reg.vreinterpret_lanes(value, cbd.dtypes.uint32), cbd.dtypes.uint16, part="lower")
            reg.vstore(self.weight_bf16, 0, reg.vreinterpret(packed, cbd.dtypes.bfloat16),
                       reg.update_mask(self.n1, elem_bits=16)[0])
            reg.vmem_bar("vst_vld")

    @cbd.jit
    def compute(self, qk_handoff, candidate_tile, subblock_idx, workspace_tile, pair_swaps):
        group_count = cbd.dtypes.int32(self.n1)
        half_count = cbd.dtypes.int32(4)
        with cbd.vf(mode="simd"):
            full32 = reg.full_mask()
            mask16 = reg.update_mask(128, elem_bits=16)[0]
            half16 = reg.update_mask(64, elem_bits=16)[0]
            one32 = reg.vdups(1, cbd.dtypes.uint32, mask=full32)
            zero32 = reg.vdups(0, cbd.dtypes.uint32, mask=full32)
            for half in cbd.range(half_count, unroll=1):
                lane = reg.varange(half * 64, cbd.dtypes.uint32)
                offset = reg.vbitwise_and(lane, reg.vdups(7, cbd.dtypes.uint32, mask=full32), mask=full32)
                counts = reg.vload_broadcast(self.valid_counts, candidate_tile * CANDIDATE_BLOCKS_PER_TILE
                                             + subblock_idx * CANDIDATE_BLOCKS_PER_AIV + cbd.dtypes.int64(half) * 8,
                                             mode="datablock")
                valid = reg.vselect(one32, zero32, cond_mask=reg.vlt(offset, counts, mask=full32))
                reg.vstore(self.valid_ub, half * 64, reg.vpack(valid, cbd.dtypes.uint16, part="lower"), half16)
            reg.vmem_bar("vst_vld")
            s2_score_acc_reg0 = reg.vdups(0.0, cbd.dtypes.bfloat16, mask=mask16)
            s2_score_acc_reg1 = reg.vdups(0.0, cbd.dtypes.bfloat16, mask=mask16)
            for group_block in cbd.range(group_count // 4, unroll=1):
                w0 = reg.vload_broadcast(self.weight_bf16, group_block * 4 + 0)
                q0_0 = reg.vmaxs(reg.vload(qk_handoff, (group_block * 4 + 0) * (TILE_N // 2) + 0), 0.0, mask=mask16)
                q0_1 = reg.vmaxs(reg.vload(qk_handoff, (group_block * 4 + 0) * (TILE_N // 2) + 128), 0.0, mask=mask16)
                w1 = reg.vload_broadcast(self.weight_bf16, group_block * 4 + 1)
                q1_0 = reg.vmaxs(reg.vload(qk_handoff, (group_block * 4 + 1) * (TILE_N // 2) + 0), 0.0, mask=mask16)
                q1_1 = reg.vmaxs(reg.vload(qk_handoff, (group_block * 4 + 1) * (TILE_N // 2) + 128), 0.0, mask=mask16)
                w2 = reg.vload_broadcast(self.weight_bf16, group_block * 4 + 2)
                q2_0 = reg.vmaxs(reg.vload(qk_handoff, (group_block * 4 + 2) * (TILE_N // 2) + 0), 0.0, mask=mask16)
                q2_1 = reg.vmaxs(reg.vload(qk_handoff, (group_block * 4 + 2) * (TILE_N // 2) + 128), 0.0, mask=mask16)
                w3 = reg.vload_broadcast(self.weight_bf16, group_block * 4 + 3)
                q3_0 = reg.vmaxs(reg.vload(qk_handoff, (group_block * 4 + 3) * (TILE_N // 2) + 0), 0.0, mask=mask16)
                q3_1 = reg.vmaxs(reg.vload(qk_handoff, (group_block * 4 + 3) * (TILE_N // 2) + 128), 0.0, mask=mask16)
                s2_score_acc_reg0 = reg.vmadd(q0_0, w0, s2_score_acc_reg0, mask=mask16)
                s2_score_acc_reg1 = reg.vmadd(q0_1, w0, s2_score_acc_reg1, mask=mask16)
                s2_score_acc_reg0 = reg.vmadd(q1_0, w1, s2_score_acc_reg0, mask=mask16)
                s2_score_acc_reg1 = reg.vmadd(q1_1, w1, s2_score_acc_reg1, mask=mask16)
                s2_score_acc_reg0 = reg.vmadd(q2_0, w2, s2_score_acc_reg0, mask=mask16)
                s2_score_acc_reg1 = reg.vmadd(q2_1, w2, s2_score_acc_reg1, mask=mask16)
                s2_score_acc_reg0 = reg.vmadd(q3_0, w3, s2_score_acc_reg0, mask=mask16)
                s2_score_acc_reg1 = reg.vmadd(q3_1, w3, s2_score_acc_reg1, mask=mask16)
            for group in cbd.range((group_count // 4) * 4, group_count, unroll=1):
                weight = reg.vload_broadcast(self.weight_bf16, group)
                qk0 = reg.vmaxs(reg.vload(qk_handoff, group * (TILE_N // 2)), 0.0, mask=mask16)
                qk1 = reg.vmaxs(reg.vload(qk_handoff, group * (TILE_N // 2) + 128), 0.0, mask=mask16)
                s2_score_acc_reg0 = reg.vmadd(qk0, weight, s2_score_acc_reg0, mask=mask16)
                s2_score_acc_reg1 = reg.vmadd(qk1, weight, s2_score_acc_reg1, mask=mask16)
            word_lane = reg.varange(0, cbd.dtypes.uint32)
            local_block = reg.vshr(word_lane, 2, mask=full32)
            block0 = reg.vadds(local_block, cbd.dtypes.uint32(candidate_tile * CANDIDATE_BLOCKS_PER_AIV), mask=full32)
            block1 = reg.vadds(block0, 16, mask=full32)
            perm0 = reg.vbitwise_xor(word_lane, reg.vgather(pair_swaps, block0, mask=full32), mask=full32)
            perm1 = reg.vbitwise_xor(word_lane, reg.vgather(pair_swaps, block1, mask=full32), mask=full32)
            s2_score_acc_reg0 = reg.vreinterpret_lanes(
                reg.vgather_reg(reg.vreinterpret_lanes(s2_score_acc_reg0, cbd.dtypes.uint32), perm0),
                cbd.dtypes.bfloat16)
            s2_score_acc_reg1 = reg.vreinterpret_lanes(
                reg.vgather_reg(reg.vreinterpret_lanes(s2_score_acc_reg1, cbd.dtypes.uint32), perm1),
                cbd.dtypes.bfloat16)
            value0 = reg.vadd(s2_score_acc_reg0, reg.vdups(0.0, cbd.dtypes.bfloat16, mask=mask16), mask=mask16)
            bits0 = reg.vreinterpret(value0, cbd.dtypes.uint16)
            sign0 = reg.vbitwise_and(bits0, reg.vdups(0x8000, cbd.dtypes.uint16, mask=mask16), mask=mask16)
            negative0 = reg.veqs(sign0, 0x8000, mask=mask16)
            positive_key0 = reg.vbitwise_xor(bits0, reg.vdups(0x8000, cbd.dtypes.uint16, mask=mask16), mask=mask16)
            negative_key0 = reg.vbitwise_xor(bits0, reg.vdups(0xFFFF, cbd.dtypes.uint16, mask=mask16), mask=mask16)
            keys0 = reg.vselect(negative_key0, positive_key0, cond_mask=negative0)
            keys0 = reg.vselect(keys0, reg.vdups(0, cbd.dtypes.uint16, mask=mask16),
                                cond_mask=reg.veqs(reg.vload(self.valid_ub, 0), 1, mask=mask16))
            reg.vstore(self.key_ub, workspace_tile * (TILE_N // 2) + 0, keys0, mask16)
            value1 = reg.vadd(s2_score_acc_reg1, reg.vdups(0.0, cbd.dtypes.bfloat16, mask=mask16), mask=mask16)
            bits1 = reg.vreinterpret(value1, cbd.dtypes.uint16)
            sign1 = reg.vbitwise_and(bits1, reg.vdups(0x8000, cbd.dtypes.uint16, mask=mask16), mask=mask16)
            negative1 = reg.veqs(sign1, 0x8000, mask=mask16)
            positive_key1 = reg.vbitwise_xor(bits1, reg.vdups(0x8000, cbd.dtypes.uint16, mask=mask16), mask=mask16)
            negative_key1 = reg.vbitwise_xor(bits1, reg.vdups(0xFFFF, cbd.dtypes.uint16, mask=mask16), mask=mask16)
            keys1 = reg.vselect(negative_key1, positive_key1, cond_mask=negative1)
            keys1 = reg.vselect(keys1, reg.vdups(0, cbd.dtypes.uint16, mask=mask16),
                                cond_mask=reg.veqs(reg.vload(self.valid_ub, 128), 1, mask=mask16))
            reg.vstore(self.key_ub, workspace_tile * (TILE_N // 2) + 128, keys1, mask16)
            reg.vmem_bar("vst_vld")

    @cbd.jit
    def join_scores(self, key_workspace, worker_idx, tiles, subblock_idx):
        cbd.ops.sync.vec_sync_notify(cbd.PIPE.V, cbd.PIPE.MTE3, 0)
        cbd.ops.sync.vec_sync_wait(cbd.PIPE.V, cbd.PIPE.MTE3, 0)
        for tile in cbd.range(tiles, unroll=1):
            s2_begin = subblock_idx * (TILE_N // 2) + tile * TILE_N
            cbd.mem_copy(key_workspace[worker_idx:worker_idx + 1, s2_begin:s2_begin + TILE_N // 2],
                         self.key_ub[0:1, tile * (TILE_N // 2):(tile + 1) * (TILE_N // 2)])
        cbd.vec_sync_intra_arrive(cbd.PIPE.MTE3, 6)
        cbd.cube_sync_intra_wait(cbd.PIPE.MTE2, 6)
        cbd.cube_sync_intra_wait(cbd.PIPE.MTE2, 22)
        cbd.cube_sync_intra_arrive(cbd.PIPE.MTE2, 7)
        cbd.cube_sync_intra_arrive(cbd.PIPE.MTE2, 23)
        cbd.vec_sync_intra_wait(cbd.PIPE.MTE2, 7)
        if subblock_idx == cbd.dtypes.int64(0):
            cbd.mem_copy(cbd.from_tensor(self.key_ub, layout=cbd.make_layout((1, self.tokens))),
                         cbd.tile_slice(key_workspace, (1, self.tokens), (worker_idx, 0)))
            cbd.ops.sync.vec_sync_notify(cbd.PIPE.MTE2, cbd.PIPE.V, 0)
            cbd.ops.sync.vec_sync_wait(cbd.PIPE.MTE2, cbd.PIPE.V, 0)


class QsliPositionMapper:
    """Map compact TopK positions back to sparse logical token indices."""

    def __init__(self, topk, candidate_capacity, output_ub):
        self.topk = topk
        self.candidate_capacity = int(candidate_capacity)
        self.count_ub = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.int32, cbd.make_layout((8,)))
        # Half-vector loads may fetch a full register. Reserve private padding
        # so the final AIV1 load does not read an adjacent UB allocation.
        self.candidate_ub = cbd.Buffer(
            cbd.MemLoc.UB, cbd.dtypes.int32, cbd.make_layout((self.candidate_capacity,)),
            physical_layout=cbd.make_layout((ceil_div(self.candidate_capacity, 64) * 64 + 64,)))
        # Map selected positions in place after each chunk has been loaded.
        self.output_ub = output_ub

    @cbd.jit
    def count_visible(self, candidate_block_indices, query_row, candidate_length, valid_s2, candidate_begin,
                      candidate_end, valid_counts):
        cbd.mem_copy(self.candidate_ub,
                     cbd.tile_slice(candidate_block_indices[query_row:, 0:, 0:], (self.candidate_capacity,), (0,)))
        with cbd.vf(mode="simd"):
            mask = reg.update_mask(64, elem_bits=32)[0]
            total = reg.vdups(0, cbd.dtypes.int32, mask=mask)
            for chunk in cbd.range(candidate_begin // 64, (candidate_end + 63) // 64, unroll=1):
                ids = reg.vload(self.candidate_ub, chunk * 64)
                count = reg.vsub(reg.vdups(valid_s2, cbd.dtypes.int32, mask=mask),
                                 reg.vmuls(ids, CANDIDATE_BLOCK_SIZE, mask=mask), mask=mask)
                count = reg.vmins(reg.vmaxs(count, 0, mask=mask), CANDIDATE_BLOCK_SIZE, mask=mask)
                count = reg.vselect(count, reg.vdups(0, cbd.dtypes.int32, mask=mask), cond_mask=reg.mask_and(
                                    reg.vlts(reg.varange(chunk * 64, cbd.dtypes.int32), candidate_length, mask=mask),
                                    reg.mask_and(
                                    reg.vges(reg.varange(chunk * 64, cbd.dtypes.int32), candidate_begin, mask=mask),
                                    reg.vlts(reg.varange(chunk * 64, cbd.dtypes.int32), candidate_end, mask=mask),
                                    exec_mask=mask), exec_mask=mask))
                reg.vstore(valid_counts, chunk * 64, count, mask)
                total = reg.vadd(total, count, mask=mask)
            reg.vstore(self.count_ub, 0, reg.vreduce_sum(total, mask=mask), reg.update_mask(1, elem_bits=32)[0])
            reg.vmem_bar("vst_vld")
        # Publish now; consume only when local TopK needs the scalar count.
        cbd.ops.sync.vec_sync_notify(cbd.PIPE.V, cbd.PIPE.S, 0)

    @cbd.jit
    def read_count(self):
        cbd.ops.sync.vec_sync_wait(cbd.PIPE.V, cbd.PIPE.S, 0)
        return cbd.dtypes.int32(self.count_ub[0])

    @cbd.jit
    def load_own_counts(self, candidate_block_indices, query_row, candidate_length, valid_s2, candidate_begin,
                        candidate_end, valid_counts):
        cbd.mem_copy(self.candidate_ub,
                     cbd.tile_slice(candidate_block_indices[query_row:, 0:, 0:], (self.candidate_capacity,), (0,)))
        with cbd.vf(mode="simd"):
            mask = reg.update_mask(32, elem_bits=32)[0]
            for chunk in cbd.range(candidate_begin // 64, (candidate_end + 63) // 64, unroll=1):
                ids = reg.vload(self.candidate_ub, chunk * 64 + 32)
                count = reg.vsub(reg.vdups(valid_s2, cbd.dtypes.int32, mask=mask),
                                 reg.vmuls(ids, CANDIDATE_BLOCK_SIZE, mask=mask), mask=mask)
                count = reg.vmins(reg.vmaxs(count, 0, mask=mask), CANDIDATE_BLOCK_SIZE, mask=mask)
                count = reg.vselect(
                    count, reg.vdups(0, cbd.dtypes.int32, mask=mask), cond_mask=reg.mask_and(
                    reg.vlts(reg.varange(chunk * 64 + 32, cbd.dtypes.int32), candidate_length, mask=mask), reg.mask_and(
                    reg.vges(reg.varange(chunk * 64 + 32, cbd.dtypes.int32), candidate_begin, mask=mask),
                    reg.vlts(reg.varange(chunk * 64 + 32, cbd.dtypes.int32), candidate_end, mask=mask),
                    exec_mask=mask), exec_mask=mask))
                reg.vstore(valid_counts, chunk * 64 + 32, count, mask)
            reg.vmem_bar("vst_vld")

    @cbd.jit
    def apply(self, selected_positions, candidate_block_indices, output_indices, query_row, valid_count,
              output_idx_offset, position_base):
        cbd.mem_copy(self.candidate_ub,
                     cbd.tile_slice(candidate_block_indices[query_row:, 0:, 0:], (self.candidate_capacity,), (0,)))
        with cbd.vf(mode="simd"):
            for chunk in cbd.range((self.topk + 63) // 64, unroll=1):
                count = self.topk - chunk * 64
                mask = reg.update_mask(count, elem_bits=32)[0]
                position = reg.vreinterpret(reg.vload(selected_positions, chunk * 64), cbd.dtypes.uint32)
                valid = reg.vlts(reg.varange(chunk * 64, cbd.dtypes.uint32), valid_count, mask=mask)
                # Raw TopK emits -1 positions after valid_count.  Sanitize
                # those lanes before vgather; masking only the final store is
                # too late because uint32(-1) would address beyond candidate_ub.
                position = reg.vselect(reg.vadds(position, position_base, mask=mask),
                                       reg.vdups(0, cbd.dtypes.uint32, mask=mask), cond_mask=valid)
                block_position = reg.vshr(position, 3, mask=mask)
                block_id = reg.vgather(self.candidate_ub, block_position, mask=mask)
                logical_index = reg.vadd(
                    reg.vmuls(block_id, CANDIDATE_BLOCK_SIZE, mask=mask), reg.vreinterpret(reg.vbitwise_and(
                    position, reg.vdups(CANDIDATE_BLOCK_SIZE - 1, cbd.dtypes.uint32, mask=mask), mask=mask),
                    cbd.dtypes.int32), mask=mask)
                logical_index = reg.vadds(logical_index, output_idx_offset, mask=mask)
                reg.vstore(self.output_ub, chunk * 64,
                           reg.vselect(logical_index, reg.vdups(-1, cbd.dtypes.int32, mask=mask), cond_mask=valid),
                           mask)
            reg.vmem_bar("vst_vld")

        cbd.mem_copy(output_indices, self.output_ub[0:1, 0:self.topk])


class QsliOutputWriter:
    """Initialize public rows inside the fused kernel."""

    def __init__(self, public_topk, index_ub, value_ub):
        self.public_topk = public_topk
        self.index_ub = index_ub
        self.value_ub = value_ub

    @cbd.jit
    def initialize(self, sparse_indices, sparse_value_bits, query_row):
        with cbd.vf(mode="simd"):
            for chunk in cbd.range((self.public_topk + 63) // 64, unroll=1):
                count = self.public_topk - chunk * 64
                mask32 = reg.update_mask(count, elem_bits=32)[0]
                mask16 = reg.mask_and(reg.update_mask(count, elem_bits=16)[0], reg.update_mask(64, elem_bits=16)[0],
                                      exec_mask=reg.update_mask(64, elem_bits=16)[0])
                reg.vstore(self.index_ub, chunk * 64, reg.vdups(-1, cbd.dtypes.int32, mask=mask32), mask32)
                reg.vstore(
                    self.value_ub, chunk * 64, reg.vdups(BF16_NEG_INF_BITS, cbd.dtypes.uint16, mask=mask16), mask16)
            reg.vmem_bar("vst_vld")

        cbd.mem_copy(sparse_indices[query_row:query_row + 1, 0:self.public_topk],
                     self.index_ub[0:1, 0:self.public_topk])
        cbd.mem_copy(sparse_value_bits[query_row:query_row + 1, 0:self.public_topk],
                     self.value_ub[0:1, 0:self.public_topk])


class QsliFusedKernel:
    def __init__(self, tokens, topk, topk_capacity, candidate_capacity, mask_mode, cmp_ratio, has_cu, has_seqused_q,
                 has_seqused_k, has_block_table, blocks_per_page, page_reciprocal, n1):
        self.n1 = n1
        self.tile_m = N1
        self.tokens = int(tokens)
        self.token_tiles = self.tokens // TILE_N
        self.topk_count = topk
        self.mask_mode = mask_mode
        self.cmp_ratio = cmp_ratio
        self.has_cu = has_cu
        self.has_seqused_q = has_seqused_q
        self.has_seqused_k = has_seqused_k
        self.has_block_table = has_block_table
        # Explicit per-slot credits protect both BF16 destinations. The current
        # Channel split-N path does not support FP32-to-BF16 narrowing.
        self.qk_handoff = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.bfloat16,
                                     cbd.make_layout((self.tile_m * 2, TILE_N // 2)))
        self.cube = QsliCube()
        self.vector0 = QsliVector0(cbd.get_subblock_id(), blocks_per_page, page_reciprocal)
        self.vector1 = QsliVector1(tokens, n1)
        self.topk_workspace = QsliLocalTopKWorkspace(TOPK_TRUNK_LEN, topk_capacity)
        self.topk = QsliLocalTopKSelector(topk, topk_capacity, self.topk_workspace)
        self.output_writer = QsliOutputWriter(
            self.topk_count, self.topk.output_idx_stage, self.topk.output_value_bits_stage)
        self.position_mapper = QsliPositionMapper(self.topk_count, candidate_capacity, self.topk.output_idx_stage)

    @cbd.jit
    def __call__(self, inputs, sequences, workspace, outputs, schedule):
        (query, key, key_storage, weights, query_scale, candidate_block_indices, candidate_block_length) = inputs
        (cu_seqlens_q, seqused_q, block_table, seqused_k, cmp_residual_k, output_idx_offset) = sequences
        (staging_key, staging_key_fp4, staging_scale, staging_scale_e8m0, key_workspace, key_workspace_address,
         selected_position_workspace) = workspace
        sparse_indices, sparse_value_bits = outputs
        (worker_count, query_rows, batch_count, logical_k_capacity, metadata, return_values, partial_idx_address,
         partial_bits_address, final_indices, final_bits, batch_consistency) = schedule
        self.vector0.batch_consistency = batch_consistency
        self.vector0.key_storage = key_storage
        self.vector1.key_workspace_address = key_workspace_address
        partial_indices, partial_bits = sparse_indices, sparse_value_bits
        worker_idx = cbd.dtypes.int64(cbd.get_block_idx())
        subblock_idx = cbd.dtypes.int64(cbd.get_subblock_id())
        workspace_cursor = cbd.dtypes.int64(metadata[worker_idx, 7])
        if metadata[worker_idx, 0] != 0:
            first_b = cbd.dtypes.int64(metadata[worker_idx, 1])
            last_b = cbd.dtypes.int64(metadata[worker_idx, 4])
            for batch_idx in cbd.range(first_b, min(last_b + 1, batch_count), unroll=1):
                query_begin = cbd.dtypes.int64(0)
                query_end = cbd.dtypes.int64(query_rows)
                if self.has_cu:
                    query_begin = cbd.dtypes.int64(cu_seqlens_q[batch_idx])
                    query_end = cbd.dtypes.int64(cu_seqlens_q[batch_idx + 1])
                used_q = cbd.dtypes.int32(query_end - query_begin)
                if self.has_seqused_q:
                    used_q = seqused_q[batch_idx]
                actual = cbd.dtypes.int32(logical_k_capacity)
                if self.has_seqused_k:
                    actual = seqused_k[batch_idx]
                residual = cbd.dtypes.int32(0)
                if self.mask_mode == 3 and self.cmp_ratio != 1:
                    residual = cmp_residual_k[batch_idx]
                first_m = cbd.dtypes.int64(0)
                last_m = query_end - query_begin
                if batch_idx == first_b:
                    first_m = cbd.dtypes.int64(metadata[worker_idx, 2])
                if batch_idx == last_b:
                    last_m = cbd.dtypes.int64(metadata[worker_idx, 5]) + cbd.dtypes.int64(
                                              (1 if metadata[worker_idx, 6] > 0 else 0))
                self.vector0.preload_table(block_table, batch_idx, self.has_block_table)
                prefetched_tiles = cbd.dtypes.int64(0)
                for m_idx in cbd.range(first_m, last_m, unroll=1):
                    query_row = query_begin + m_idx
                    candidate_length = cbd.dtypes.int32(candidate_block_length[query_row, 0])
                    tile_begin = cbd.dtypes.int64(0)
                    tile_end = (cbd.dtypes.int64(candidate_length) + TILE_N // CANDIDATE_BLOCK_SIZE - 1) // (
                                TILE_N // CANDIDATE_BLOCK_SIZE)
                    if batch_idx == first_b and m_idx == first_m:
                        tile_begin = cbd.dtypes.int64(metadata[worker_idx, 3])
                    if batch_idx == last_b and m_idx == cbd.dtypes.int64(metadata[worker_idx, 5]):
                        tile_end = min(tile_end, cbd.dtypes.int64(metadata[worker_idx, 6]))
                    valid_s2 = actual
                    if self.mask_mode == 3:
                        valid_s2 = min(actual, max(cbd.dtypes.int32(0),
                                       (actual * self.cmp_ratio + residual - used_q + cbd.dtypes.int32(m_idx) + 1)
                                       // self.cmp_ratio))
                    if m_idx >= cbd.dtypes.int64(used_q):
                        valid_s2 = cbd.dtypes.int32(0)
                    full_tiles = (cbd.dtypes.int64(candidate_length) + TILE_N // CANDIDATE_BLOCK_SIZE - 1) // (
                                  TILE_N // CANDIDATE_BLOCK_SIZE)
                    row_ld = valid_s2 > 0 and (tile_begin > 0 or tile_end < full_tiles)
                    output_row = cbd.dtypes.int64((workspace_cursor if row_ld else query_row))
                    sparse_indices = final_indices[query_row:query_row + 1, 0:self.topk_count]
                    sparse_value_bits = final_bits[query_row:query_row + 1, 0:self.topk_count]
                    if row_ld:
                        sparse_indices = partial_indices[workspace_cursor:workspace_cursor + 1, 0:self.topk_count]
                        sparse_value_bits = partial_bits[workspace_cursor:workspace_cursor + 1, 0:self.topk_count]
                    output_row = cbd.dtypes.int64(0)
                    if subblock_idx == cbd.dtypes.int64(0):
                        self.output_writer.initialize(sparse_indices, sparse_value_bits, output_row)
                    if row_ld:
                        workspace_cursor += 1
                    # Metadata boundaries directly index complete compute tiles.
                    candidate_begin = tile_begin * (TILE_N // CANDIDATE_BLOCK_SIZE)
                    candidate_end = tile_end * (TILE_N // CANDIDATE_BLOCK_SIZE)
                    if candidate_length > 0 and tile_end > tile_begin and valid_s2 > 0:
                        valid_count = cbd.dtypes.int32(0)
                        if valid_s2 > cbd.dtypes.int32(0):
                            if subblock_idx == cbd.dtypes.int64(0):
                                self.position_mapper.count_visible(candidate_block_indices, query_row, candidate_length,
                                    valid_s2, cbd.dtypes.int32(candidate_begin), cbd.dtypes.int32(candidate_end),
                                    self.vector1.valid_counts)
                            else:
                                self.position_mapper.load_own_counts(candidate_block_indices, query_row,
                                    candidate_length, valid_s2, cbd.dtypes.int32(candidate_begin),
                                    cbd.dtypes.int32(candidate_end), self.vector1.valid_counts)

                        # Keep the Cube/AIV control flow keyed only by sequence
                        # metadata, which is uniform across the fused core group.
                        # Candidate-derived valid_count remains an AIV TopK guard.
                        if valid_s2 > cbd.dtypes.int32(0):
                            start = query_row * self.n1
                            stop = start + self.n1
                            self.cube.load_query(query[start:stop, None], query_scale[start:stop, None])
                            self.vector1.load_weights(weights, query_row)
                            if prefetched_tiles == 0:
                                self.vector0.prepare_addresses(
                                    candidate_block_indices, query_row, candidate_length,
                                    cbd.dtypes.int64(key.stride[0]), candidate_begin, candidate_end,
                                    cbd.dtypes.int64(key.shape[0]) * cbd.dtypes.int64(key.stride[0]),
                                    block_table.shape[1], self.has_block_table)
                                self.vector0.begin_buffers()
                            for qk_slot in cbd.range_constexpr(2):
                                cbd.vec_sync_intra_arrive(cbd.PIPE.V, 4 + qk_slot)
                            for tick in cbd.range(tile_begin, tile_end + 1, unroll=1):
                                if tick < tile_end and tick >= tile_begin + prefetched_tiles:
                                    if tick >= tile_begin + STAGING_DEPTH:
                                        self.vector0.await_slot(tick)
                                    self.vector0.gather(
                                        _QsliVector0GatherSource(key=key,
                                        candidate_block_indices=candidate_block_indices,
                                        candidate_block_length=candidate_length, block_table=block_table),
                                        _QsliVector0GatherHalfTask(task_query_row=query_row,
                                        batch_idx=batch_idx, candidate_tile=tick),
                                        _QsliVector0GatherStaging(staging_key=staging_key, staging_scale=staging_scale,
                                        task_idx=worker_idx, has_block_table=self.has_block_table))
                                if tick > tile_begin:
                                    candidate_tile = tick - 1
                                    self.vector0.wait_ready(candidate_tile)
                                    staging_row = (worker_idx * STAGING_DEPTH
                                                   + cbd.dtypes.int64(candidate_tile) % STAGING_DEPTH) * TILE_N
                                    self.cube.compute_qk(
                                        cbd.tile_slice(staging_key_fp4[staging_row:, 0:], (TILE_N, LOGICAL_D), (0, 0)),
                                        cbd.tile_slice(staging_scale_e8m0[staging_row:, 0:, 0:], (TILE_N, 2, 2),
                                        (0, 0, 0)), self.qk_handoff, candidate_tile % 2)
                                    self.vector0.signal_consumed(candidate_tile)
                                    cbd.vec_sync_intra_wait(cbd.PIPE.V, 14 + candidate_tile % 2)
                                    self.vector1.compute(cbd.tile_slice(self.qk_handoff, (self.tile_m, TILE_N // 2),
                                                         (candidate_tile % 2, 0)), candidate_tile, subblock_idx,
                                                         candidate_tile - tile_begin, self.vector0.pair_swaps)
                                    cbd.vec_sync_intra_arrive(cbd.PIPE.V, 4 + candidate_tile % 2)

                            for final_tick in cbd.range(max(tile_begin, tile_end - STAGING_DEPTH), tile_end, unroll=1):
                                self.vector0.await_slot(final_tick)
                            self.vector0.drain_buffers()
                            for qk_slot in cbd.range_constexpr(2):
                                cbd.cube_sync_intra_wait(cbd.PIPE.FIXPIPE, 4 + qk_slot)
                                cbd.cube_sync_intra_wait(cbd.PIPE.FIXPIPE, 20 + qk_slot)
                            self.vector1.join_scores(key_workspace, worker_idx, tile_end - tile_begin, subblock_idx)
                            prefetched_tiles = cbd.dtypes.int64(0)
                            next_m = m_idx + 1
                            if next_m < last_m and next_m < cbd.dtypes.int64(used_q):
                                next_row = query_row + 1
                                next_length = cbd.dtypes.int32(candidate_block_length[next_row, 0])
                                next_end = (cbd.dtypes.int64(next_length) + CANDIDATE_BLOCKS_PER_TILE - 1
                                            ) // CANDIDATE_BLOCKS_PER_TILE
                                if batch_idx == last_b and next_m == cbd.dtypes.int64(metadata[worker_idx, 5]):
                                    next_end = min(next_end, cbd.dtypes.int64(metadata[worker_idx, 6]))
                                next_visible = actual
                                if self.mask_mode == 3:
                                    next_visible = min(actual, max(cbd.dtypes.int32(0), (actual * self.cmp_ratio
                                                       + residual - used_q + cbd.dtypes.int32(next_m) + 1)
                                                       // self.cmp_ratio))
                                if next_length > 0 and next_end > 0 and next_visible > 0:
                                    self.vector0.prepare_addresses(
                                        candidate_block_indices, next_row, next_length, cbd.dtypes.int64(key.stride[0]),
                                        cbd.dtypes.int64(0), next_end * CANDIDATE_BLOCKS_PER_TILE,
                                        cbd.dtypes.int64(key.shape[0]) * cbd.dtypes.int64(key.stride[0]),
                                        block_table.shape[1], self.has_block_table)
                                    self.vector0.begin_buffers()
                                    prefetched_tiles = min(cbd.dtypes.int64(STAGING_DEPTH), next_end)
                                    for future_tile in cbd.range(prefetched_tiles, unroll=1):
                                        self.vector0.gather(
                                            _QsliVector0GatherSource(key=key,
                                            candidate_block_indices=candidate_block_indices,
                                            candidate_block_length=next_length, block_table=block_table),
                                            _QsliVector0GatherHalfTask(task_query_row=next_row, batch_idx=batch_idx,
                                            candidate_tile=future_tile), _QsliVector0GatherStaging(
                                            staging_key=staging_key, staging_scale=staging_scale, task_idx=worker_idx,
                                            has_block_table=self.has_block_table))
                            if subblock_idx == cbd.dtypes.int64(0):
                                valid_count = self.position_mapper.read_count()
                                if valid_count > cbd.dtypes.int32(0):
                                    self.topk.select_local(
                                        self.vector1.key_ub, (tile_end - tile_begin) * TILE_N, valid_count,
                                        selected_position_workspace[worker_idx:worker_idx + 1, 0:self.topk_count],
                                        sparse_value_bits[output_row:output_row + 1, 0:self.topk_count],
                                        cbd.dtypes.int64((1 if metadata[LD_RECORD_START, 0] != 0 else return_values)))
                                    output_offset = cbd.dtypes.int32(0)
                                    if output_idx_offset.shape[0] > 0 and not row_ld:
                                        output_offset = cbd.dtypes.int32(output_idx_offset[query_row, 0])
                                    self.position_mapper.apply(
                                        self.topk.output_idx_stage, candidate_block_indices,
                                        sparse_indices[output_row:output_row + 1, 0:self.topk_count], query_row,
                                        valid_count, output_offset, cbd.dtypes.uint32(tile_begin * TILE_N))


_COMPILED_KERNEL = {}
_COMPILED_KERNEL_LOCK = threading.Lock()


def _build_compiled_fused_runner(tokens, topk_capacity, candidate_capacity):
    """Compile the dynamic TensorSpec contract using the standard DSL entry."""

    @cbd.kernel(profile=cbd.ProfileSpec(name="QuantSparseLightningIndexer", op_type="QuantSparseLightningIndexer",
                inputs=("query_data", "key", "weights", "query_scale_data", "candidate_block_indices",
                "candidate_block_length", "cu_seqlens_q", "seqused_q", "block_table", "seqused_k", "cmp_residual_k",
                "output_idx_offset",), outputs=("final_sparse_indices_data", "profile_sparse_values")))
    def qsli_kernel(query_data: cbd.Tensor, key, key_storage: cbd.Tensor, weights: cbd.Tensor,
                    query_scale_data: cbd.Tensor, candidate_block_indices,
                    candidate_block_length: cbd.Tensor, cu_seqlens_q: cbd.Tensor, seqused_q: cbd.Tensor,
                    block_table: cbd.Tensor, seqused_k: cbd.Tensor, cmp_residual_k: cbd.Tensor,
                    cmp_ratio, mask_mode, page_reciprocal, output_idx_offset: cbd.Tensor, staging_key,
                    staging_key_fp4, staging_scale, staging_scale_e8m0, key_workspace: cbd.Tensor,
                    key_workspace_address, selected_position_workspace: cbd.Tensor,
                    sparse_indices_address, sparse_value_address, worker_count, query_rows, batch_count,
                    logical_k_capacity, metadata: cbd.Tensor, final_sparse_indices_data: cbd.Tensor,
                    final_sparse_values_data: cbd.Tensor, return_values, merge_workers,
                    output_offset_address, batch_consistency, profile_sparse_values: cbd.Tensor):
        ld_enabled = metadata[LD_RECORD_START, 0] != 0
        topk = final_sparse_indices_data.shape[2]
        final_sparse_indices = final_sparse_indices_data.view(query_rows, topk)
        final_sparse_bits = final_sparse_values_data.view(query_rows, topk).view(dtype=cbd.dtypes.uint16)
        query = query_data.flatten(0, 1)
        query_scale = cbd.from_tensor(query_scale_data,
                                      layout=cbd.make_layout((query_rows * query_data.shape[1], 4), stride=(4, 1)))
        index_pointer = cbd.tensor.make_pointer(
            cbd.dtypes.int32, cbd.dtypes.int64(sparse_indices_address), cbd.MemLoc.GM)
        value_pointer = cbd.tensor.make_pointer(
            cbd.dtypes.uint16, cbd.dtypes.int64(sparse_value_address), cbd.MemLoc.GM)
        sparse_indices = cbd.make_tensor(index_pointer, cbd.make_layout((worker_count * 2, topk), stride=(topk, 1)))
        sparse_value_bits = cbd.make_tensor(value_pointer, cbd.make_layout((worker_count * 2, topk), stride=(topk, 1)))
        merge_indices = cbd.make_tensor(index_pointer, cbd.make_layout((worker_count * 2, topk), stride=(topk, 1)))
        merge_bits = cbd.make_tensor(value_pointer, cbd.make_layout((worker_count * 2, topk), stride=(topk, 1)))
        QsliFusedKernel(
            tokens, topk, topk_capacity, candidate_capacity, mask_mode, cmp_ratio, cu_seqlens_q.shape[0] > 0,
            seqused_q.shape[0] > 0, seqused_k.shape[0] > 0, block_table.shape[0] > 0, key.shape[1],
            page_reciprocal, query_data.shape[1])(_QsliFusedKernelCallInputs(query=query,
            key=key, key_storage=key_storage, weights=weights, query_scale=query_scale,
            candidate_block_indices=candidate_block_indices, candidate_block_length=candidate_block_length),
            _QsliFusedKernelCallSequences(cu_seqlens_q=cu_seqlens_q, seqused_q=seqused_q, block_table=block_table,
            seqused_k=seqused_k, cmp_residual_k=cmp_residual_k, output_idx_offset=output_idx_offset),
            _QsliFusedKernelCallWorkspace(staging_key=staging_key, staging_key_fp4=staging_key_fp4,
            staging_scale=staging_scale, staging_scale_e8m0=staging_scale_e8m0, key_workspace=key_workspace,
            key_workspace_address=key_workspace_address, selected_position_workspace=selected_position_workspace),
            _QsliFusedKernelCallOutputs(sparse_indices=sparse_indices, sparse_value_bits=sparse_value_bits),
            _QsliFusedKernelCallSchedule(worker_count=worker_count, query_rows=query_rows, batch_count=batch_count,
            logical_k_capacity=logical_k_capacity, metadata=metadata, return_values=return_values,
            partial_idx_address=sparse_indices_address, partial_bits_address=sparse_value_address,
            final_indices=final_sparse_indices, final_bits=final_sparse_bits, batch_consistency=batch_consistency))
        if ld_enabled:
            cbd.global_sync_all()
            cbd.onchip_rewind(reset_sync_id=True)
            LdMergeStage(
                topk, topk_capacity)(_LdMergeStageCallBuffers(partial_indices=merge_indices, partial_bits=merge_bits,
                indices=final_sparse_indices, bits=final_sparse_bits, metadata=metadata), _LdMergeStageCallRows(
                rows=query_rows, workers=worker_count * 2, cu_seqlens_q=cu_seqlens_q, query_tile_rows=1),
                _LdMergeStageCallOptions(has_cu=cu_seqlens_q.shape[0] > 0, output_offset_address=output_offset_address))

    @cbd.host
    def run_fused(query_data: cbd.Tensor, key, key_storage: cbd.Tensor, weights: cbd.Tensor,
                  query_scale_data: cbd.Tensor, candidate_block_indices, candidate_block_length: cbd.Tensor,
                  cu_seqlens_q: cbd.Tensor, seqused_q: cbd.Tensor, block_table: cbd.Tensor, seqused_k: cbd.Tensor,
                  cmp_residual_k: cbd.Tensor, cmp_ratio, mask_mode, page_reciprocal, output_idx_offset: cbd.Tensor,
                  staging_key, staging_key_fp4, staging_scale, staging_scale_e8m0, key_workspace: cbd.Tensor,
                  key_workspace_address, selected_position_workspace: cbd.Tensor, sparse_indices_address,
                  sparse_value_address, worker_count, query_rows, batch_count, logical_k_capacity, metadata: cbd.Tensor,
                  final_sparse_indices_data: cbd.Tensor, final_sparse_values_data: cbd.Tensor, return_values,
                  merge_workers, output_offset_address, batch_consistency, profile_sparse_values: cbd.Tensor,
                  specialization: cbd.Constexpr[str]):
        qsli_kernel[worker_count](
            query_data, key, key_storage, weights, query_scale_data, candidate_block_indices, candidate_block_length,
            cu_seqlens_q, seqused_q, block_table, seqused_k, cmp_residual_k, cmp_ratio, mask_mode, page_reciprocal,
            output_idx_offset, staging_key, staging_key_fp4, staging_scale, staging_scale_e8m0, key_workspace,
            key_workspace_address, selected_position_workspace, sparse_indices_address, sparse_value_address,
            worker_count, query_rows, batch_count, logical_k_capacity, metadata, final_sparse_indices_data,
            final_sparse_values_data, return_values, merge_workers, output_offset_address, batch_consistency,
            profile_sparse_values)

    query_rows_dim = cbd.Dim("T1")
    n1 = cbd.Dim("NQ", min=1, max=N1)
    topk_dim = cbd.Dim("TOPK", min=1, max=topk_capacity)
    physical_blocks_dim = cbd.Dim("PA")
    worker_dim = cbd.Dim("WORKERS", min=1, max=MAX_CUBE_WORKERS)
    # FP4 暂存按最大核数预留；输入形状、实际 launch 核数和 TopK 工作区仍为动态参数。
    staging_workers = MAX_CUBE_WORKERS
    block_table_width_dim = cbd.Dim("MAX_BLOCKS")
    key_stride_dim = cbd.Dim("K_S0")
    fake = cbd.TensorSpec
    cu_spec = fake((cbd.Dim("CU_LENGTH", min=0),), cbd.dtypes.int32)
    seqused_q_spec = fake((cbd.Dim("SEQUSED_Q_LENGTH", min=0),), cbd.dtypes.int32)
    block_table_spec = fake((cbd.Dim("BLOCK_TABLE_ROWS", min=0), block_table_width_dim), cbd.dtypes.int32)
    seqused_k_spec = fake((cbd.Dim("SEQUSED_K_LENGTH", min=0),), cbd.dtypes.int32)
    residual_spec = fake((cbd.Dim("RESIDUAL_LENGTH", min=0),), cbd.dtypes.int32)
    offset_spec = fake((cbd.Dim("OFFSET_ROWS", min=0), N2), cbd.dtypes.int32)
    compiled = cbd.compile(run_fused, fake((query_rows_dim, n1, PACKED_D), cbd.dtypes.uint8), fake((physical_blocks_dim,
                           cbd.Dim("BLOCKS_PER_PAGE", min=2, max=MAX_PA_BLOCK_SIZE // CANDIDATE_BLOCK_SIZE),
                           PACKED_BLOCK_BYTES), cbd.dtypes.uint8, stride=(key_stride_dim, PACKED_BLOCK_BYTES, 1)),
                           fake((cbd.Dim("K_STORAGE_BYTES"),), cbd.dtypes.uint8),
                           fake((query_rows_dim, n1), cbd.dtypes.float32),
                           fake((query_rows_dim, n1, 2, 2), cbd.dtypes.float8_e8m0),
                           fake((query_rows_dim, N2, candidate_capacity), cbd.dtypes.int32),
                           fake((query_rows_dim, N2), cbd.dtypes.int32), cu_spec, seqused_q_spec, block_table_spec,
                           seqused_k_spec, residual_spec, cbd.dtypes.int32, cbd.dtypes.int32, cbd.dtypes.uint32,
                           offset_spec, fake((staging_workers * STAGING_DEPTH * TILE_N, PACKED_D), cbd.dtypes.uint8),
                           fake((staging_workers * STAGING_DEPTH * TILE_N, LOGICAL_D), cbd.dtypes.fp4x2_e2m1),
                           fake((staging_workers * STAGING_DEPTH * TILE_N, 4), cbd.dtypes.uint8),
                           fake((staging_workers * STAGING_DEPTH * TILE_N, 2, 2), cbd.dtypes.float8_e8m0),
                           fake((worker_dim, tokens), cbd.dtypes.uint16), cbd.dtypes.int64,
                           fake((worker_dim, topk_dim), cbd.dtypes.int32), cbd.dtypes.int64,
                           cbd.dtypes.int64, cbd.dtypes.int64, cbd.dtypes.int64, cbd.dtypes.int64,
                           cbd.dtypes.int64, fake((METADATA_ROWS, METADATA_FIELDS), cbd.dtypes.int32),
                           fake((query_rows_dim, N2, topk_dim), cbd.dtypes.int32),
                           fake((query_rows_dim, N2, topk_dim), cbd.dtypes.bfloat16),
                           cbd.dtypes.int64, cbd.dtypes.int64, cbd.dtypes.int64, cbd.dtypes.int32,
                           fake((cbd.Dim("PROFILE_VALUE_ROWS", min=0), N2, topk_dim), cbd.dtypes.bfloat16),
                           # Make closed-over compile choices part of the Native symbol contract.
                           repr((tokens, topk_capacity, candidate_capacity)))
    return compiled


def clear_caches():
    """Close cached dynamic executables before and after native export."""
    with _COMPILED_KERNEL_LOCK:
        for compiled in _COMPILED_KERNEL.values():
            compiled.close()
        _COMPILED_KERNEL.clear()


def _get_compiled_fused_runner(*config):
    """Cache the dynamic QSLI executable; shape axes remain dynamic."""
    # DSL native policy is process-wide; never compile a missing runtime binary.
    cache_key = config
    with _COMPILED_KERNEL_LOCK:
        compiled = _COMPILED_KERNEL.get(cache_key)
        if compiled is None:
            compiled = _build_compiled_fused_runner(*cache_key)
            _COMPILED_KERNEL[cache_key] = compiled
        return compiled


def _batch_consistency_enabled():
    """Use the framework's batch-consistency level without changing global settings."""
    try:
        import torch_npu

        return int(torch_npu.npu._get_deterministic_level()) == 3
    except (AttributeError, ImportError):
        return False


# PA/TND 共享属性和候选输入的数据契约。
def _validate_compute_attributes(candidate_block_size, topk, mask_mode, cmp_ratio, max_seqlen_q):
    if int(candidate_block_size) != CANDIDATE_BLOCK_SIZE:
        raise ValueError("Candidate_block_size must be 8")
    if int(topk) < 1 or int(topk) > 8192:
        raise ValueError(f"topk must be in [1, 8192], got {topk}")
    if int(mask_mode) not in (0, 3):
        raise ValueError(f"mask_mode must be 0 or 3, got {mask_mode}")
    if int(cmp_ratio) < 1 or int(cmp_ratio) > 128:
        raise ValueError(f"cmp_ratio must be in [1, 128], got {cmp_ratio}")
    if not -1 <= int(max_seqlen_q) < 2**31:
        raise ValueError("Max_seqlen_q must be in [-1, 2147483647]")


def _validate_candidate_inputs(candidate_block_indices, candidate_block_length, query_rows):
    if (candidate_block_indices.ndim != 3 or tuple(candidate_block_indices.shape[:2]) != (query_rows, N2)
        or int(candidate_block_indices.shape[2]) != CANDIDATE_CAPACITY):
        raise ValueError("Candidate_block_indices must have shape (T1,1,2048)")
    if candidate_block_indices.dtype != torch.int32 or candidate_block_indices.device.type != "npu":
        raise TypeError("Candidate_block_indices must be an NPU int32 tensor")
    expected_length_shape = (query_rows, N2)
    if tuple(candidate_block_length.shape) != expected_length_shape:
        raise ValueError(
            f"Parameter candidate_block_length must have shape {expected_length_shape} with one row per query token, "
            f"got {tuple(candidate_block_length.shape)}")
    if (candidate_block_length.dtype != torch.int32 or candidate_block_length.device.type != "npu"
        or not candidate_block_length.is_contiguous()):
        raise ValueError("Candidate_block_length must be contiguous NPU int32 (T1,1)")


def _validate_pa_sequences(sequences, geometry, options):
    """校验 PA 序列与页表形状，返回 batch 数和逻辑 K 容量。"""
    (cu_seqlens_q, seqused_q, seqused_k, cmp_residual_k, block_table, output_idx_offset) = sequences
    query_rows, pa_block_size = geometry
    mask_mode, cmp_ratio = options
    if cu_seqlens_q is None:
        batch = 1
    else:
        invalid_input = cu_seqlens_q.dtype != torch.int32 or cu_seqlens_q.device.type != "npu" or cu_seqlens_q.ndim != 1
        if invalid_input or int(cu_seqlens_q.numel()) < 2:
            raise ValueError("Cu_seqlens_q must be NPU int32 with shape (B+1,)")
        batch = int(cu_seqlens_q.numel()) - 1
    if seqused_q is not None:
        if tuple(seqused_q.shape) != (batch,) or seqused_q.dtype != torch.int32 or seqused_q.device.type != "npu":
            raise ValueError("Seqused_q must be NPU int32 with shape (B,)")

    invalid_shape = block_table.ndim != 2 or int(block_table.shape[0]) != batch or int(block_table.shape[1]) <= 0
    if invalid_shape or block_table.dtype != torch.int32 or block_table.device.type != "npu":
        raise ValueError("Block_table must be nonempty NPU int32 (B,max_blocks)")
    logical_k_capacity = int(block_table.shape[1]) * pa_block_size
    if tuple(seqused_k.shape) != (batch,) or seqused_k.dtype != torch.int32 or seqused_k.device.type != "npu":
        raise ValueError("Seqused_k must be NPU int32 with shape (B,)")

    needs_residual = int(mask_mode) == 3 and int(cmp_ratio) != 1
    if needs_residual:
        invalid_input = (cmp_residual_k is None or tuple(cmp_residual_k.shape) != (batch,)
                         or cmp_residual_k.dtype != torch.int32)
        if invalid_input or cmp_residual_k.device.type != "npu":
            raise ValueError("Cmp_residual_k must be NPU int32 with shape (B,) for causal compression")
    elif cmp_residual_k is not None:
        raise ValueError("Cmp_residual_k must be None unless mask_mode=3 and cmp_ratio!=1")
    if output_idx_offset is not None:
        if (tuple(output_idx_offset.shape) != (query_rows, N2) or output_idx_offset.dtype != torch.int32
            or output_idx_offset.device.type != "npu"):
            raise ValueError("Output_idx_offset must be NPU int32 with shape (T1,1)")
    return batch, logical_k_capacity


def _validate_query_heads(q, w, descale_q):
    if q.ndim not in (3, 4) or q.shape[-1] != PACKED_D:
        raise ValueError(
            f"Parameter query must have rank 3 or 4 and last dimension {PACKED_D}, got shape {tuple(q.shape)}")
    if not 1 <= q.shape[-2] <= N1:
        raise ValueError(f"The query head count must be in [1, {N1}], got {q.shape[-2]}")
    expected_weights = tuple(q.shape[:-1])
    if w is None or tuple(w.shape) != expected_weights:
        actual_weights = None if w is None else tuple(w.shape)
        raise ValueError(f"Parameter weights must have shape {expected_weights}, got {actual_weights}")
    expected_scale = (*q.shape[:-1], 2, 2)
    if descale_q is None or tuple(descale_q.shape) != expected_scale:
        actual_scale = None if descale_q is None else tuple(descale_q.shape)
        raise ValueError(f"Parameter query_dequant_scale must have shape {expected_scale}, got {actual_scale}")
    if q.device.type != "npu" or w.device != q.device or descale_q.device != q.device:
        raise ValueError("Q, w and descale_q must share an NPU device")
    if w.dtype != torch.float32:
        raise TypeError(f"Parameter weights must be float32, got {w.dtype}")
    if q.dtype != torch.uint8 or descale_q.dtype not in (torch.uint8, torch.float8_e8m0fnu):
        raise TypeError("Parameters query and query_dequant_scale require packed MXFP4 and E8M0 storage")
    if not all(tensor.is_contiguous() for tensor in (q, w, descale_q)):
        raise ValueError("Q, w and descale_q must be contiguous")
    return int(q.shape[-2])


def quant_sparse_lightning_indexer(q: torch.Tensor, k: torch.Tensor, w: torch.Tensor, descale_q: torch.Tensor,
                                   candidate_block_indices: torch.Tensor, candidate_block_length: torch.Tensor,
                                   cu_seqlens_q: Optional[torch.Tensor] = None,
                                   cu_seqlens_k: Optional[torch.Tensor] = None,
                                   seqused_q: Optional[torch.Tensor] = None, seqused_k: Optional[torch.Tensor] = None,
                                   cmp_residual_k: Optional[torch.Tensor] = None,
                                   block_table: Optional[torch.Tensor] = None,
                                   output_idx_offset: Optional[torch.Tensor] = None,
                                   metadata: Optional[torch.Tensor] = None, *, descale_k: Optional[torch.Tensor] = None,
                                   topk: int, candidate_block_size: int, quant_mode: int, max_seqlen_q: int = -1,
                                   mask_mode: int = 0, cmp_ratio: int = 1, layout_q: str = "TND", layout_k: str = "TND",
                                   return_value: bool = False) -> tuple[torch.Tensor, ...]:
    """Run fused QSLI without a Host-built scheduling metadata table.

    ``candidate_block_length[t, 0]`` is the exact number of valid leading
    entries in ``candidate_block_indices[t, 0]`` and must be in ``[0, 2048]``.
    Every entry in that prefix is a logical eight-token block id valid for the
    row's batch; the suffix is ignored.  These value constraints are consumed
    as the device-side contract so Host does not copy candidates or lengths
    back to CPU.  ``metadata`` must supply reusable device-produced S2 shard records.
    """
    if q is None:
        raise TypeError("q must be a Tensor, got None")
    if k is None:
        raise TypeError("k must be a Tensor, got None")
    if w is None:
        raise TypeError("w (weights) must be a Tensor, got None")
    if descale_q is None:
        raise TypeError("descale_q (Q scale) must be a Tensor, got None")
    if layout_k != "PA_BBND" and descale_k is None:
        raise TypeError("descale_k (K scale) must be a Tensor, got None")
    if candidate_block_indices is None:
        raise TypeError("candidate_block_indices must be a Tensor, got None")
    if candidate_block_length is None:
        raise TypeError("candidate_block_length must be a Tensor, got None")
    if layout_q == "TND" and cu_seqlens_q is None:
        raise ValueError("When layout_q is TND, cu_seqlens_q must be provided.")
    if layout_k == "TND" and cu_seqlens_k is None:
        raise ValueError("When layout_k is TND, cu_seqlens_k must be provided.")
    if layout_k == "PA_BBND":
        if block_table is None:
            raise ValueError("block_table must be provided for PA_BBND")
        if seqused_k is None:
            raise ValueError("seqused_k must be provided for PA_BBND")
        if cu_seqlens_k is not None:
            raise ValueError("PA_BBND must not supply cu_seqlens_k")
    if metadata is None:
        raise ValueError("Metadata is required; call quant_sparse_lightning_indexer_metadata before this operator")
    query_heads = _validate_query_heads(q, w, descale_q)
    output_prefix = tuple(q.shape[:-2])
    if layout_q == "BSND":
        if q.ndim != 4 or tuple(q.shape[2:]) != (query_heads, PACKED_D):
            raise ValueError("BSND Q must have shape (B,S1,Nq,64)")
        if layout_k not in ("PA_BBND", "BSND"):
            raise ValueError("BSND Q requires PA_BBND or BSND K")
        if cu_seqlens_q is not None or cu_seqlens_k is not None:
            raise ValueError("BSND inputs must not supply cu_seqlens_q/k")
        batch_size, query_length = map(int, q.shape[:2])
        if batch_size <= 0 or query_length <= 0 or batch_size * query_length >= 2**31:
            raise ValueError("BSND query capacity must be positive and fit int32")
        for name, tensor, shape in (
            ("q", q, (batch_size, query_length, query_heads, PACKED_D)),
            ("w", w, (batch_size, query_length, query_heads)),
            ("descale_q", descale_q, (batch_size, query_length, query_heads, 2, 2)),
            ("candidate_block_indices", candidate_block_indices, (batch_size, query_length, 1, CANDIDATE_CAPACITY)),
            ("candidate_block_length", candidate_block_length, (batch_size, query_length, 1))):
            if tensor is None or tuple(tensor.shape) != shape or not tensor.is_contiguous():
                raise ValueError(f"BSND {name} must be contiguous with shape {shape}")
        q = q.view(-1, query_heads, PACKED_D)
        w = w.view(-1, query_heads)
        descale_q = descale_q.view(-1, query_heads, 2, 2)
        candidate_block_indices = candidate_block_indices.view(-1, 1, CANDIDATE_CAPACITY)
        candidate_block_length = candidate_block_length.view(-1, 1)
        cu_seqlens_q = torch.arange(batch_size + 1, dtype=torch.int32, device=q.device) * query_length
        if output_idx_offset is not None:
            if tuple(output_idx_offset.shape) != (batch_size, query_length, 1):
                raise ValueError("BSND output_idx_offset must have shape (B,S1,1)")
            output_idx_offset = output_idx_offset.view(-1, 1)
        if int(max_seqlen_q) == -1:
            max_seqlen_q = query_length
        if layout_k == "BSND":
            if k.ndim != 4 or int(k.shape[0]) != batch_size or tuple(k.shape[2:]) != (1, PACKED_D):
                raise ValueError("BSND K must have shape (B,S2,1,64)")
            if descale_k is None or tuple(descale_k.shape) != (*k.shape[:-1], 2, 2):
                raise ValueError("BSND descale_k must have shape (B,S2,1,2,2)")
            if not k.is_contiguous() or not descale_k.is_contiguous():
                raise ValueError("BSND K and descale_k must be contiguous")
            key_length = int(k.shape[1])
            if key_length <= 0 or batch_size * key_length >= 2**31:
                raise ValueError("BSND key capacity must be positive and fit int32")
            k = k.view(-1, 1, PACKED_D)
            descale_k = descale_k.view(-1, 1, 2, 2)
            cu_seqlens_k = torch.arange(batch_size + 1, dtype=torch.int32, device=q.device) * key_length
            layout_k = "TND"
        layout_q = "TND"
    if layout_k == "TND":
        result = _run_tnd(
            _RunTndInputs(q=q, k=k, w=w, descale_q=descale_q, candidate_block_indices=candidate_block_indices,
            candidate_block_length=candidate_block_length, cu_seqlens_q=cu_seqlens_q),
            _RunTndSequences(cu_seqlens_k=cu_seqlens_k, seqused_q=seqused_q, seqused_k=seqused_k,
            cmp_residual_k=cmp_residual_k, block_table=block_table, output_idx_offset=output_idx_offset,
            metadata=metadata, descale_k=descale_k), _RunTndOptions(topk=topk,
            candidate_block_size=candidate_block_size, quant_mode=quant_mode, max_seqlen_q=max_seqlen_q,
            mask_mode=mask_mode, cmp_ratio=cmp_ratio, layout_q=layout_q, layout_k=layout_k, return_value=return_value))
        if len(output_prefix) == 2:
            indices, values = result
            return (indices.view(*output_prefix, N2, int(topk)),
                    values.view(*output_prefix, N2, int(topk)) if return_value else values)
        return result
    if layout_k == "PA_BBND" and descale_k is not None:
        if k.ndim != 4 or tuple(k.shape[2:]) != (1, PACKED_D):
            raise ValueError("Unpacked PA K must have shape (P,page_size,1,64)")
        page_size = int(k.shape[1])
        if not 16 <= page_size <= MAX_PA_BLOCK_SIZE or page_size % PA_BLOCK_ALIGNMENT:
            raise ValueError("PA block_size must be a multiple of 16 in [16,1024]")
        if tuple(descale_k.shape) != (*k.shape[:-1], 2, 2):
            raise ValueError("PA descale_k must have shape (P,page_size,1,2,2)")
        if k.dtype != torch.uint8 or descale_k.dtype not in (torch.uint8, torch.float8_e8m0fnu):
            raise TypeError("PA K/scale must contain packed MXFP4/E8M0 bits")
        if k.device != q.device or descale_k.device != q.device:
            raise ValueError("PA K/scale must share q's device")
        if tuple(k.stride()[1:]) != (64, 64, 1) or tuple(descale_k.stride()[1:]) != (4, 4, 2, 1):
            raise ValueError("Only axis 0 may be non-contiguous in PA K/scale")
        invalid_input = k.stride(0) < page_size * 64 or descale_k.stride(0) < page_size * 4 or k.stride(0) % 32
        if invalid_input or descale_k.stride(0) % 32:
            raise ValueError("PA page strides must be non-overlapping and 32B aligned")
        k = torch.cat((k.view(-1, page_size // 8, 512), descale_k.view(torch.uint8).view(-1, page_size // 8, 32)),
                      dim=-1)
        descale_k = None
    if metadata is None:
        raise ValueError("Metadata is required; call quant_sparse_lightning_indexer_metadata before this operator")
    if int(quant_mode) != 1:
        raise ValueError("QSLI supports MXFP4 quant_mode=1 only")
    if layout_q != "TND" or layout_k != "PA_BBND":
        raise ValueError("Current QSLI layouts must be TND and PA_BBND")
    if descale_k is not None:
        raise ValueError("Descale_k is only supported with TND K; PA_BBND stores scales in packed k")
    if k.device.type != "npu":
        raise ValueError("Quant_sparse_lightning_indexer requires NPU q/k tensors")
    if k.dtype != torch.uint8:
        raise TypeError("Q/k storage must be uint8 packed MXFP4")
    if q.ndim != 3:
        raise ValueError("Q must have shape (T1,Nq,64)")
    if k.ndim != 3 or int(k.shape[2]) != PACKED_BLOCK_BYTES:
        raise ValueError(f"PA_BBND key must have shape (block_num, block_size/8, {PACKED_BLOCK_BYTES}), "
                         f"got {tuple(k.shape)}. Each group packs 512 key bytes and 32 scale bytes.")
    pa_block_size = int(k.shape[1]) * CANDIDATE_BLOCK_SIZE
    if pa_block_size <= 0 or pa_block_size > MAX_PA_BLOCK_SIZE or pa_block_size % PA_BLOCK_ALIGNMENT != 0:
        raise ValueError("PA block_size must be a multiple of 16 in (0, 1024]")
    query_rows = int(q.shape[0])
    physical_k_blocks = int(k.shape[0])
    if query_rows <= 0 or physical_k_blocks <= 0:
        raise ValueError("T1 and the physical K block count must be positive")
    _validate_pa_dim0_stride(k, "k")

    _validate_compute_attributes(candidate_block_size, topk, mask_mode, cmp_ratio, max_seqlen_q)

    _validate_candidate_inputs(candidate_block_indices, candidate_block_length, query_rows)
    for name, tensor in (("k", k), ("candidate_block_indices", candidate_block_indices),
                         ("candidate_block_length", candidate_block_length), ("cu_seqlens_q", cu_seqlens_q),
                         ("seqused_q", seqused_q), ("seqused_k", seqused_k), ("cmp_residual_k", cmp_residual_k),
                         ("block_table", block_table), ("output_idx_offset", output_idx_offset)):
        if tensor is not None:
            if tensor.device != q.device:
                raise ValueError(f"{name} must share q's device")
            if name != "k" and not tensor.is_contiguous():
                raise ValueError(f"{name} must be contiguous")
    batch, logical_k_capacity = _validate_pa_sequences(
        _ValidatePaSequencesSequences(cu_seqlens_q=cu_seqlens_q, seqused_q=seqused_q, seqused_k=seqused_k,
        cmp_residual_k=cmp_residual_k, block_table=block_table, output_idx_offset=output_idx_offset),
        _ValidatePaSequencesGeometry(query_rows=query_rows, pa_block_size=pa_block_size),
        _ValidatePaSequencesOptions(mask_mode=mask_mode, cmp_ratio=cmp_ratio))

    # Static capacity supplies the rolled loop bound; dynamic lengths and
    # candidate prefixes are consumed in the kernel and never copied to CPU.
    # Compile the candidate-capacity workspace once.  ``logical_k_capacity``
    # remains a runtime scalar used by masking and position mapping, so S2 and
    # PA/block-table shapes no longer create shape-specialized binaries.
    full_tokens = CANDIDATE_CAPACITY * CANDIDATE_BLOCK_SIZE
    # Streaming-merge workspace capacity; actual shard boundaries come from metadata.
    invalid_input = metadata.dtype != torch.int32 or metadata.ndim != 1 or metadata.numel() != METADATA_ELEMENTS
    if invalid_input or not metadata.is_contiguous():
        raise ValueError("Metadata must be contiguous int32 [1024] in LI/LD boundary format")
    if metadata.device != q.device:
        raise ValueError("Metadata must be on the same device as q")
    tokens = full_tokens
    device_index = q.device.index
    stream = torch.npu.current_stream(device_index)
    worker_count = int(cbd.get_platform_info(stream=stream).cube_core_num)
    if not 1 <= worker_count <= LD_RECORD_START:
        raise RuntimeError(f"Unsupported Cube core count {worker_count}; LI metadata supports 1..{LD_RECORD_START}")

    sparse_indices = torch.empty((worker_count * 2, N2, int(topk)), dtype=torch.int32, device=q.device)
    sparse_values = torch.empty((worker_count * 2, N2, int(topk)), dtype=torch.bfloat16, device=w.device)
    staging_key = torch.empty((MAX_CUBE_WORKERS * STAGING_DEPTH * TILE_N, PACKED_D), dtype=q.dtype, device=q.device)
    staging_scale = torch.empty((MAX_CUBE_WORKERS * STAGING_DEPTH * TILE_N, 4), dtype=q.dtype, device=q.device)
    key_workspace = torch.empty((worker_count, tokens), dtype=torch.uint16, device=q.device)
    selected_position_workspace = torch.empty((worker_count, int(topk)), dtype=torch.int32, device=q.device)

    # Optional inputs use an existing int32 tensor as an ABI placeholder.
    # Zero-length dynamic axes guard every dummy access at runtime.
    empty_seq = metadata[:0] if any(tensor is None for tensor in (cu_seqlens_q, seqused_q, cmp_residual_k)) else None
    cu_npu = cu_seqlens_q if cu_seqlens_q is not None else empty_seq
    seqused_q_npu = seqused_q if seqused_q is not None else empty_seq
    residual_npu = cmp_residual_k if cmp_residual_k is not None else empty_seq
    offset_npu = output_idx_offset if output_idx_offset is not None else candidate_block_length[:0]

    output_shape = (query_rows, N2, int(topk))
    final_sparse_indices = torch.empty(output_shape, dtype=torch.int32, device=q.device)
    final_sparse_values = torch.empty(output_shape, dtype=torch.bfloat16, device=q.device)
    profile_values = final_sparse_values if return_value else final_sparse_values[:0]
    blocks_per_page = int(k.shape[1])
    page_reciprocal = ((1 << 32) + blocks_per_page - 1) // blocks_per_page
    _get_compiled_fused_runner(
        tokens, _topk_capacity(int(topk)), CANDIDATE_CAPACITY)(q, k,
        torch.as_strided(k, ((int(k.shape[0]) - 1) * int(k.stride(0)) + int(k.shape[1]) * PACKED_BLOCK_BYTES,), (1,)),
        w, descale_q.view(torch.float8_e8m0fnu), candidate_block_indices, candidate_block_length, cu_npu, seqused_q_npu,
        block_table, seqused_k, residual_npu, int(cmp_ratio), int(mask_mode), page_reciprocal, offset_npu, staging_key,
        staging_key.view(torch.int8), staging_scale, staging_scale.reshape(-1, 2, 2).view(torch.float8_e8m0fnu),
        key_workspace, key_workspace.data_ptr(), selected_position_workspace, sparse_indices.data_ptr(),
        sparse_values.data_ptr(), worker_count, query_rows, batch, logical_k_capacity,
        metadata.view(METADATA_ROWS, METADATA_FIELDS), final_sparse_indices, final_sparse_values, int(return_value),
        min(worker_count * 2, query_rows), 0 if output_idx_offset is None else output_idx_offset.data_ptr(),
        int(_batch_consistency_enabled()), profile_values)
    if len(output_prefix) == 2:
        final_sparse_indices = final_sparse_indices.view(*output_prefix, N2, int(topk))
        if return_value:
            final_sparse_values = final_sparse_values.view(*output_prefix, N2, int(topk))
    return (final_sparse_indices, final_sparse_values if return_value else profile_values.view(-1))


def _topk_capacity(topk):
    if topk <= 512:
        return 512
    if topk <= 2048:
        return 2048
    return 8192


def _export_variants():
    """Enumerate export profiles with dynamic tensor axes."""
    import json

    defaults = {"tokens": 16384, "topk": 512, "candidate_capacity": 2048, "mask_mode": 3, "cmp_ratio": 1,
                "has_cu": True, "has_seqused_q": True, "has_seqused_k": True, "has_block_table": True,
                "has_output_offset": True, "pa_block_size": 128, "splits": 8, "layout_k": "PA_BBND"}
    profiles = [
        dict(topk=capacity, layout_k=layout)
        for capacity in (512, 2048, 8192)
        for layout in ("PA_BBND", "TND")
    ]
    profile_path = os.environ.get("CANNBOTDSL_DS41_PROFILES")
    if profile_path:
        with open(profile_path, encoding="utf-8") as stream:
            profiles = json.load(stream).get("qsli", profiles)
    exported = set()
    for profile in profiles:
        unknown = set(profile) - set(defaults)
        if unknown:
            raise ValueError(f"Unknown export profile fields: {sorted(unknown)}")
        config = dict(defaults, **profile)
        layout_k = config["layout_k"]
        if layout_k not in ("PA_BBND", "TND"):
            raise ValueError("Layout_k export profile must be PA_BBND or TND")
        identity = (layout_k, config["tokens"], _topk_capacity(config["topk"]), config["candidate_capacity"])
        if identity not in exported:
            exported.add(identity)
            yield identity


@cbd.aot.compile_cache
def _compile_export_variant(layout_k, tokens, topk_capacity, candidate_capacity):
    build = _build_tnd_compiled_fused_runner if layout_k == "TND" else _build_compiled_fused_runner
    return build(tokens, topk_capacity, candidate_capacity)


@cbd.aot.export("qsli")
def export_qsli():
    """Collect the configured variants for Native AOT."""
    for variant in _export_variants():
        _compile_export_variant(*variant)


class QsliTndGather(QsliVector0):
    """Use plain DMA for full contiguous blocks, NDDMA for tails/strides."""

    def __init__(self, subblock_idx):
        super().__init__(subblock_idx)

    def _allocate_buffers(self):
        # 每个 AIV 每槽接收 32 个候选块：32 * 544 = 17408 字节。
        # 两槽交替承担 MTE2 搬入和 MTE3 搬出，生命周期仍沿用原有同步。
        self.packed_buffers = [
            cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.uint8, cbd.make_layout((CANDIDATE_BLOCKS_PER_AIV, PACKED_BLOCK_BYTES)))
            for _ in range(V0_BUFFER_COUNT)]
        self.pair_swaps = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.uint32, cbd.make_layout((1, CANDIDATE_CAPACITY // 2)))

    @cbd.jit
    def prepare_identity(self):
        with cbd.vf(mode="simd"):
            mask = reg.full_mask()
            zero = reg.vdups(0, cbd.dtypes.uint32, mask=mask)
            for chunk in cbd.range(CANDIDATE_CAPACITY // 128, unroll=1):
                reg.vstore(self.pair_swaps, chunk * 64, zero, mask)

    @cbd.jit
    def _copy_block(self, packed_ub, block_idx, key, key_scale, source_row, count):
        key_source = key[source_row : source_row + count, None]
        scale_source = key_scale[source_row : source_row + count, None]
        key_target = cbd.tile_slice(packed_ub, (1, 512), (block_idx, 0)).view(8, 64)
        scale_target = packed_ub[block_idx:block_idx + 1, 512:PACKED_BLOCK_BYTES].view(8, 4)
        if count == 8:
            if key.stride[0] == PACKED_D and key_scale.stride[0] == 4:
                key_flat = key.view(key.shape[0] * PACKED_D)
                scale_flat = key_scale.view(key_scale.shape[0] * 4)
                cbd.mem_copy(key_target.view(1, 512),
                             key_flat[source_row * PACKED_D:(source_row + 8) * PACKED_D,].view(1, 512))
                cbd.mem_copy(scale_target.view(1, 32), scale_flat[source_row * 4:(source_row + 8) * 4,].view(1, 32))
            else:
                cbd.mem_copy(key_target, key_source)
                cbd.mem_copy(scale_target, scale_source)
        else:
            cbd.mem_copy(key_target, key_source.pad((0, 0, 0, 8 - count), mode="replicate"),
                         options=cbd.copy_options(engine="nddma"))
            cbd.mem_copy(scale_target, scale_source.pad((0, 0, 0, 8 - count), mode="replicate"),
                         options=cbd.copy_options(engine="nddma"))

    @cbd.jit
    def _gather_half_tnd(self, source, task, staging):
        key, key_scale, candidates, candidate_length, cu_k = source
        query_row, batch_idx, tile = task
        staging_key, staging_scale, worker, packed_ub, slot = staging
        staging_row = (cbd.dtypes.int64(worker) * STAGING_DEPTH + cbd.dtypes.int64(tile) % STAGING_DEPTH
                       ) * TILE_N + cbd.dtypes.int64(self.subblock_idx) * (TILE_N // 2)
        first_candidate = (cbd.dtypes.int64(tile) * CANDIDATE_BLOCKS_PER_TILE
                           + cbd.dtypes.int64(self.subblock_idx) * CANDIDATE_BLOCKS_PER_AIV)
        base = cbd.dtypes.int64(cu_k[batch_idx])
        length = cbd.dtypes.int64(cu_k[batch_idx + 1]) - base
        if slot == 0:
            cbd.ops.sync.vec_sync_wait(cbd.PIPE.MTE3, cbd.PIPE.MTE2, 2)
        else:
            cbd.ops.sync.vec_sync_wait(cbd.PIPE.MTE3, cbd.PIPE.MTE2, 3)
        for block_idx in range(CANDIDATE_BLOCKS_PER_AIV):
            pos = first_candidate + block_idx
            safe_pos = cbd.dtypes.int64(
                (pos if pos < cbd.dtypes.int64(candidate_length) else cbd.dtypes.int64(candidate_length) - 1))
            block = cbd.dtypes.int64(candidates[query_row, 0, safe_pos])
            start = block * CANDIDATE_BLOCK_SIZE
            count = min(cbd.dtypes.int64(8), length - start)
            if count == 8:
                self._copy_block(packed_ub, block_idx, key, key_scale, base + start, 8)
            else:
                # Padding attributes are static; only the matching branch runs.
                for tail in cbd.range_constexpr(1, 8):
                    if count == tail:
                        self._copy_block(packed_ub, block_idx, key, key_scale, base + start, tail)
        cbd.ops.sync.vec_sync_notify(cbd.PIPE.MTE2, cbd.PIPE.MTE3, 2)
        cbd.ops.sync.vec_sync_wait(cbd.PIPE.MTE2, cbd.PIPE.MTE3, 2)
        _publish_packed_k(packed_ub, staging_key, staging_scale, staging_row)
        if slot == 0:
            cbd.ops.sync.vec_sync_notify(cbd.PIPE.MTE3, cbd.PIPE.MTE2, 2)
        else:
            cbd.ops.sync.vec_sync_notify(cbd.PIPE.MTE3, cbd.PIPE.MTE2, 3)

    @cbd.jit
    def gather(self, source, task, staging):
        (key, key_scale, candidate_block_indices, candidate_block_length, cu_seqlens_k) = source
        task_query_row, batch_idx, candidate_tile = task
        staging_key, staging_scale, task_idx, has_cu_k = staging
        for slot in cbd.range_constexpr(2):
            if candidate_tile % 2 == slot:
                self._gather_half_tnd(
                    _QsliTndGatherGatherHalfTndSource(key=key, key_scale=key_scale,
                    candidates=candidate_block_indices, candidate_length=candidate_block_length, cu_k=cu_seqlens_k),
                    _QsliTndGatherGatherHalfTndTask(query_row=task_query_row, batch_idx=batch_idx, tile=candidate_tile),
                    _QsliTndGatherGatherHalfTndStaging(staging_key=staging_key, staging_scale=staging_scale,
                    worker=task_idx, packed_ub=self.packed_buffers[slot], slot=slot))
        cbd.vec_sync_intra_arrive(cbd.PIPE.MTE3, VECTOR0_READY_ID + candidate_tile % STAGING_DEPTH)


class QsliTndFusedKernel:
    def __init__(self, tokens, topk, topk_capacity, candidate_capacity, mask_mode, cmp_ratio, has_cu, has_seqused_q,
                 has_seqused_k, has_cu_k, n1):
        self.n1 = n1
        self.tile_m = N1
        self.tokens = int(tokens)
        self.token_tiles = self.tokens // TILE_N
        self.topk_count = topk
        self.mask_mode = mask_mode
        self.cmp_ratio = cmp_ratio
        self.has_cu = has_cu
        self.has_seqused_q = has_seqused_q
        self.has_seqused_k = has_seqused_k
        self.has_cu_k = bool(has_cu_k)
        self.qk_handoff = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.bfloat16,
                                     cbd.make_layout((self.tile_m * 2, TILE_N // 2)))
        self.cube = QsliCube()
        self.vector0 = QsliTndGather(cbd.get_subblock_id())
        self.vector1 = QsliVector1(tokens, n1)
        self.topk_workspace = QsliLocalTopKWorkspace(TOPK_TRUNK_LEN, topk_capacity)
        self.topk = QsliLocalTopKSelector(topk, topk_capacity, self.topk_workspace)
        self.output_writer = QsliOutputWriter(
            self.topk_count, self.topk.output_idx_stage, self.topk.output_value_bits_stage)
        self.position_mapper = QsliPositionMapper(self.topk_count, candidate_capacity, self.topk.output_idx_stage)

    @cbd.jit
    def __call__(self, inputs, sequences, workspace, outputs, schedule):
        (query, key, key_scale, weights, query_scale, candidate_block_indices, candidate_block_length) = inputs
        (cu_seqlens_q, seqused_q, cu_seqlens_k, seqused_k, cmp_residual_k, output_idx_offset) = sequences
        (staging_key, staging_key_fp4, staging_scale, staging_scale_e8m0, key_workspace, key_workspace_address,
         selected_position_workspace) = workspace
        sparse_indices, sparse_value_bits = outputs
        (worker_count, query_rows, batch_count, logical_k_capacity, metadata, return_values, partial_idx_address,
         partial_bits_address, final_indices, final_bits) = schedule
        self.vector1.key_workspace_address = key_workspace_address
        partial_indices, partial_bits = sparse_indices, sparse_value_bits
        worker_idx = cbd.dtypes.int64(cbd.get_block_idx())
        subblock_idx = cbd.dtypes.int64(cbd.get_subblock_id())
        workspace_cursor = cbd.dtypes.int64(metadata[worker_idx, 7])
        if metadata[worker_idx, 0] != 0:
            first_b = cbd.dtypes.int64(metadata[worker_idx, 1])
            last_b = cbd.dtypes.int64(metadata[worker_idx, 4])
            for batch_idx in cbd.range(first_b, min(last_b + 1, batch_count), unroll=1):
                query_begin = cbd.dtypes.int64(0)
                query_end = cbd.dtypes.int64(query_rows)
                if self.has_cu:
                    query_begin = cbd.dtypes.int64(cu_seqlens_q[batch_idx])
                    query_end = cbd.dtypes.int64(cu_seqlens_q[batch_idx + 1])
                used_q = cbd.dtypes.int32(query_end - query_begin)
                if self.has_seqused_q:
                    used_q = seqused_q[batch_idx]
                actual = cbd.dtypes.int32(cu_seqlens_k[batch_idx + 1] - cu_seqlens_k[batch_idx])
                if self.has_seqused_k:
                    actual = seqused_k[batch_idx]
                residual = cbd.dtypes.int32(0)
                if self.mask_mode == 3 and self.cmp_ratio != 1:
                    residual = cmp_residual_k[batch_idx]
                first_m = cbd.dtypes.int64(0)
                last_m = query_end - query_begin
                if batch_idx == first_b:
                    first_m = cbd.dtypes.int64(metadata[worker_idx, 2])
                if batch_idx == last_b:
                    last_m = cbd.dtypes.int64(metadata[worker_idx, 5]) + cbd.dtypes.int64(
                                              (1 if metadata[worker_idx, 6] > 0 else 0))
                self.vector0.prepare_identity()
                prefetched_tiles = cbd.dtypes.int64(0)
                for m_idx in cbd.range(first_m, last_m, unroll=1):
                    query_row = query_begin + m_idx
                    candidate_length = cbd.dtypes.int32(candidate_block_length[query_row, 0])
                    tile_begin = cbd.dtypes.int64(0)
                    tile_end = (cbd.dtypes.int64(candidate_length) + TILE_N // CANDIDATE_BLOCK_SIZE - 1) // (
                                TILE_N // CANDIDATE_BLOCK_SIZE)
                    if batch_idx == first_b and m_idx == first_m:
                        tile_begin = cbd.dtypes.int64(metadata[worker_idx, 3])
                    if batch_idx == last_b and m_idx == cbd.dtypes.int64(metadata[worker_idx, 5]):
                        tile_end = min(tile_end, cbd.dtypes.int64(metadata[worker_idx, 6]))
                    valid_s2 = actual
                    if self.mask_mode == 3:
                        valid_s2 = min(actual, max(cbd.dtypes.int32(0),
                                       (actual * self.cmp_ratio + residual - used_q + cbd.dtypes.int32(m_idx) + 1)
                                       // self.cmp_ratio))
                    if m_idx >= cbd.dtypes.int64(used_q):
                        valid_s2 = cbd.dtypes.int32(0)
                    full_tiles = (cbd.dtypes.int64(candidate_length) + TILE_N // CANDIDATE_BLOCK_SIZE - 1) // (
                                  TILE_N // CANDIDATE_BLOCK_SIZE)
                    row_ld = valid_s2 > 0 and (tile_begin > 0 or tile_end < full_tiles)
                    output_row = cbd.dtypes.int64((workspace_cursor if row_ld else query_row))
                    sparse_indices = final_indices[query_row:query_row + 1, 0:self.topk_count]
                    sparse_value_bits = final_bits[query_row:query_row + 1, 0:self.topk_count]
                    if row_ld:
                        sparse_indices = partial_indices[workspace_cursor:workspace_cursor + 1, 0:self.topk_count]
                        sparse_value_bits = partial_bits[workspace_cursor:workspace_cursor + 1, 0:self.topk_count]
                    output_row = cbd.dtypes.int64(0)
                    if subblock_idx == cbd.dtypes.int64(0):
                        self.output_writer.initialize(sparse_indices, sparse_value_bits, output_row)
                    if row_ld:
                        workspace_cursor += 1
                    candidate_begin = tile_begin * (TILE_N // CANDIDATE_BLOCK_SIZE)
                    candidate_end = tile_end * (TILE_N // CANDIDATE_BLOCK_SIZE)
                    if candidate_length > 0 and tile_end > tile_begin and valid_s2 > 0:
                        valid_count = cbd.dtypes.int32(0)
                        if valid_s2 > cbd.dtypes.int32(0):
                            if subblock_idx == cbd.dtypes.int64(0):
                                self.position_mapper.count_visible(candidate_block_indices, query_row, candidate_length,
                                    valid_s2, cbd.dtypes.int32(candidate_begin), cbd.dtypes.int32(candidate_end),
                                    self.vector1.valid_counts)
                            else:
                                self.position_mapper.load_own_counts(candidate_block_indices, query_row,
                                    candidate_length, valid_s2, cbd.dtypes.int32(candidate_begin),
                                    cbd.dtypes.int32(candidate_end), self.vector1.valid_counts)

                        if valid_s2 > cbd.dtypes.int32(0):
                            start = query_row * self.n1
                            stop = start + self.n1
                            self.cube.load_query(query[start:stop, None], query_scale[start:stop, None])
                            self.vector1.load_weights(weights, query_row)
                            if prefetched_tiles == 0:
                                self.vector0.begin_buffers()
                            for qk_slot in cbd.range_constexpr(2):
                                cbd.vec_sync_intra_arrive(cbd.PIPE.V, 4 + qk_slot)
                            for tick in cbd.range(tile_begin, tile_end + 1, unroll=1):
                                if tick < tile_end and tick >= tile_begin + prefetched_tiles:
                                    if tick >= tile_begin + STAGING_DEPTH:
                                        self.vector0.await_slot(tick)
                                    self.vector0.gather(
                                        _QsliTndGatherGatherSource(key=key, key_scale=key_scale,
                                        candidate_block_indices=candidate_block_indices,
                                        candidate_block_length=candidate_length, cu_seqlens_k=cu_seqlens_k),
                                        _QsliVector0GatherHalfTask(task_query_row=query_row, batch_idx=batch_idx,
                                        candidate_tile=tick), _QsliTndGatherGatherStaging(staging_key=staging_key,
                                        staging_scale=staging_scale, task_idx=worker_idx, has_cu_k=self.has_cu_k))
                                if tick > tile_begin:
                                    candidate_tile = tick - 1
                                    self.vector0.wait_ready(candidate_tile)
                                    staging_row = (worker_idx * STAGING_DEPTH
                                                   + cbd.dtypes.int64(candidate_tile) % STAGING_DEPTH) * TILE_N
                                    self.cube.compute_qk(
                                        cbd.tile_slice(staging_key_fp4[staging_row:, 0:], (TILE_N, LOGICAL_D), (0, 0)),
                                        cbd.tile_slice(staging_scale_e8m0[staging_row:, 0:, 0:], (TILE_N, 2, 2),
                                        (0, 0, 0)), self.qk_handoff, candidate_tile % 2)
                                    self.vector0.signal_consumed(candidate_tile)
                                    cbd.vec_sync_intra_wait(cbd.PIPE.V, 14 + candidate_tile % 2)
                                    self.vector1.compute(cbd.tile_slice(self.qk_handoff, (self.tile_m, TILE_N // 2),
                                                         (candidate_tile % 2, 0)), candidate_tile, subblock_idx,
                                                         candidate_tile - tile_begin, self.vector0.pair_swaps)
                                    cbd.vec_sync_intra_arrive(cbd.PIPE.V, 4 + candidate_tile % 2)

                            for final_tick in cbd.range(max(tile_begin, tile_end - STAGING_DEPTH), tile_end, unroll=1):
                                self.vector0.await_slot(final_tick)
                            self.vector0.drain_buffers()
                            for qk_slot in cbd.range_constexpr(2):
                                cbd.cube_sync_intra_wait(cbd.PIPE.FIXPIPE, 4 + qk_slot)
                                cbd.cube_sync_intra_wait(cbd.PIPE.FIXPIPE, 20 + qk_slot)
                            self.vector1.join_scores(key_workspace, worker_idx, tile_end - tile_begin, subblock_idx)
                            prefetched_tiles = cbd.dtypes.int64(0)
                            next_m = m_idx + 1
                            if next_m < last_m and next_m < cbd.dtypes.int64(used_q):
                                next_row = query_row + 1
                                next_length = cbd.dtypes.int32(candidate_block_length[next_row, 0])
                                next_end = (cbd.dtypes.int64(next_length) + CANDIDATE_BLOCKS_PER_TILE - 1
                                            ) // CANDIDATE_BLOCKS_PER_TILE
                                if batch_idx == last_b and next_m == cbd.dtypes.int64(metadata[worker_idx, 5]):
                                    next_end = min(next_end, cbd.dtypes.int64(metadata[worker_idx, 6]))
                                next_visible = actual
                                if self.mask_mode == 3:
                                    next_visible = min(actual, max(cbd.dtypes.int32(0), (actual * self.cmp_ratio
                                                       + residual - used_q + cbd.dtypes.int32(next_m) + 1)
                                                       // self.cmp_ratio))
                                if next_length > 0 and next_end > 0 and next_visible > 0:
                                    self.vector0.begin_buffers()
                                    prefetched_tiles = min(cbd.dtypes.int64(STAGING_DEPTH), next_end)
                                    for future_tile in cbd.range(prefetched_tiles, unroll=1):
                                        self.vector0.gather(
                                            _QsliTndGatherGatherSource(key=key, key_scale=key_scale,
                                            candidate_block_indices=candidate_block_indices,
                                            candidate_block_length=next_length, cu_seqlens_k=cu_seqlens_k),
                                            _QsliVector0GatherHalfTask(task_query_row=next_row,
                                            batch_idx=batch_idx, candidate_tile=future_tile),
                                            _QsliTndGatherGatherStaging(staging_key=staging_key,
                                            staging_scale=staging_scale, task_idx=worker_idx, has_cu_k=self.has_cu_k))
                            if subblock_idx == cbd.dtypes.int64(0):
                                valid_count = self.position_mapper.read_count()
                                if valid_count > cbd.dtypes.int32(0):
                                    self.topk.select_local(
                                        self.vector1.key_ub, (tile_end - tile_begin) * TILE_N, valid_count,
                                        selected_position_workspace[worker_idx:worker_idx + 1, 0:self.topk_count],
                                        sparse_value_bits[output_row:output_row + 1, 0:self.topk_count],
                                        cbd.dtypes.int64((1 if metadata[LD_RECORD_START, 0] != 0 else return_values)))
                                    output_offset = cbd.dtypes.int32(0)
                                    if output_idx_offset.shape[0] > 0 and not row_ld:
                                        output_offset = cbd.dtypes.int32(output_idx_offset[query_row, 0])
                                    self.position_mapper.apply(
                                        self.topk.output_idx_stage, candidate_block_indices,
                                        sparse_indices[output_row:output_row + 1, 0:self.topk_count], query_row,
                                        valid_count, output_offset, cbd.dtypes.uint32(tile_begin * TILE_N))


_TND_COMPILED_KERNEL = {}
_TND_COMPILED_KERNEL_LOCK = threading.Lock()


def _build_tnd_compiled_fused_runner(tokens, topk_capacity, candidate_capacity):
    """Compile the dynamic TensorSpec contract using the standard DSL entry."""

    @cbd.kernel(profile=cbd.ProfileSpec(name="QuantSparseLightningIndexer", op_type="QuantSparseLightningIndexer",
                inputs=("query_data", "profile_key", "profile_key_scale", "weights", "query_scale_data",
                "candidate_block_indices", "candidate_block_length", "cu_seqlens_q", "seqused_q", "cu_seqlens_k",
                "seqused_k", "cmp_residual_k", "output_idx_offset",),
                outputs=("final_sparse_indices_data", "profile_sparse_values")))
    def qsli_kernel(query_data: cbd.Tensor, key, key_scale, weights: cbd.Tensor,
                    query_scale_data: cbd.Tensor, candidate_block_indices,
                    candidate_block_length: cbd.Tensor, cu_seqlens_q: cbd.Tensor, seqused_q: cbd.Tensor,
                    cu_seqlens_k: cbd.Tensor, seqused_k: cbd.Tensor, cmp_residual_k: cbd.Tensor,
                    cmp_ratio, mask_mode, output_idx_offset: cbd.Tensor, staging_key,
                    staging_key_fp4, staging_scale, staging_scale_e8m0, key_workspace: cbd.Tensor,
                    key_workspace_address, selected_position_workspace: cbd.Tensor,
                    sparse_indices_address, sparse_value_address, worker_count, query_rows, batch_count,
                    logical_k_capacity, metadata: cbd.Tensor, final_sparse_indices_data: cbd.Tensor,
                    final_sparse_values_data: cbd.Tensor, return_values, merge_workers,
                    output_offset_address, profile_key: cbd.Tensor, profile_key_scale: cbd.Tensor,
                    profile_sparse_values: cbd.Tensor):
        ld_enabled = metadata[LD_RECORD_START, 0] != 0
        topk = final_sparse_indices_data.shape[2]
        final_sparse_indices = final_sparse_indices_data.view(query_rows, topk)
        final_sparse_bits = final_sparse_values_data.view(query_rows, topk).view(dtype=cbd.dtypes.uint16)
        query = query_data.flatten(0, 1)
        query_scale = cbd.from_tensor(query_scale_data,
                                      layout=cbd.make_layout((query_rows * query_data.shape[1], 4), stride=(4, 1)))
        index_pointer = cbd.tensor.make_pointer(
            cbd.dtypes.int32, cbd.dtypes.int64(sparse_indices_address), cbd.MemLoc.GM)
        value_pointer = cbd.tensor.make_pointer(
            cbd.dtypes.uint16, cbd.dtypes.int64(sparse_value_address), cbd.MemLoc.GM)
        sparse_indices = cbd.make_tensor(index_pointer, cbd.make_layout((worker_count * 2, topk), stride=(topk, 1)))
        sparse_value_bits = cbd.make_tensor(value_pointer, cbd.make_layout((worker_count * 2, topk), stride=(topk, 1)))
        merge_indices = cbd.make_tensor(index_pointer, cbd.make_layout((worker_count * 2, topk), stride=(topk, 1)))
        merge_bits = cbd.make_tensor(value_pointer, cbd.make_layout((worker_count * 2, topk), stride=(topk, 1)))
        QsliTndFusedKernel(
            tokens, topk, topk_capacity, candidate_capacity, mask_mode, cmp_ratio, cu_seqlens_q.shape[0] > 0,
            seqused_q.shape[0] > 0, seqused_k.shape[0] > 0, True, query_data.shape[1])(_QsliTndFusedKernelCallInputs(
            query=query, key=key, key_scale=key_scale, weights=weights, query_scale=query_scale,
            candidate_block_indices=candidate_block_indices, candidate_block_length=candidate_block_length),
            _QsliTndFusedKernelCallSequences(cu_seqlens_q=cu_seqlens_q, seqused_q=seqused_q, cu_seqlens_k=cu_seqlens_k,
            seqused_k=seqused_k, cmp_residual_k=cmp_residual_k, output_idx_offset=output_idx_offset),
            _QsliFusedKernelCallWorkspace(staging_key=staging_key, staging_key_fp4=staging_key_fp4,
            staging_scale=staging_scale, staging_scale_e8m0=staging_scale_e8m0, key_workspace=key_workspace,
            key_workspace_address=key_workspace_address, selected_position_workspace=selected_position_workspace),
            _QsliFusedKernelCallOutputs(sparse_indices=sparse_indices, sparse_value_bits=sparse_value_bits),
            _QsliTndFusedKernelCallSchedule(worker_count=worker_count, query_rows=query_rows, batch_count=batch_count,
            logical_k_capacity=logical_k_capacity, metadata=metadata, return_values=return_values,
            partial_idx_address=sparse_indices_address, partial_bits_address=sparse_value_address,
            final_indices=final_sparse_indices, final_bits=final_sparse_bits))
        if ld_enabled:
            cbd.global_sync_all()
            cbd.onchip_rewind(reset_sync_id=True)
            LdMergeStage(
                topk, topk_capacity)(_LdMergeStageCallBuffers(partial_indices=merge_indices, partial_bits=merge_bits,
                indices=final_sparse_indices, bits=final_sparse_bits, metadata=metadata), _LdMergeStageCallRows(
                rows=query_rows, workers=worker_count * 2, cu_seqlens_q=cu_seqlens_q, query_tile_rows=1),
                _LdMergeStageCallOptions(has_cu=cu_seqlens_q.shape[0] > 0, output_offset_address=output_offset_address))

    @cbd.host
    def run_fused(query_data: cbd.Tensor, key, key_scale, weights: cbd.Tensor, query_scale_data: cbd.Tensor,
                  candidate_block_indices, candidate_block_length: cbd.Tensor, cu_seqlens_q: cbd.Tensor,
                  seqused_q: cbd.Tensor, cu_seqlens_k: cbd.Tensor, seqused_k: cbd.Tensor, cmp_residual_k: cbd.Tensor,
                  cmp_ratio, mask_mode, output_idx_offset: cbd.Tensor, staging_key, staging_key_fp4,
                  staging_scale, staging_scale_e8m0, key_workspace: cbd.Tensor, key_workspace_address,
                  selected_position_workspace: cbd.Tensor, sparse_indices_address, sparse_value_address,
                  worker_count, query_rows, batch_count, logical_k_capacity, metadata: cbd.Tensor,
                  final_sparse_indices_data: cbd.Tensor, final_sparse_values_data: cbd.Tensor, return_values,
                  merge_workers, output_offset_address, profile_key: cbd.Tensor, profile_key_scale: cbd.Tensor,
                  profile_sparse_values: cbd.Tensor, specialization: cbd.Constexpr[str]):
        qsli_kernel[worker_count](
            query_data, key, key_scale, weights, query_scale_data, candidate_block_indices, candidate_block_length,
            cu_seqlens_q, seqused_q, cu_seqlens_k, seqused_k, cmp_residual_k, cmp_ratio, mask_mode, output_idx_offset,
            staging_key, staging_key_fp4, staging_scale, staging_scale_e8m0, key_workspace, key_workspace_address,
            selected_position_workspace, sparse_indices_address, sparse_value_address, worker_count, query_rows,
            batch_count, logical_k_capacity, metadata, final_sparse_indices_data, final_sparse_values_data,
            return_values, merge_workers, output_offset_address, profile_key, profile_key_scale, profile_sparse_values)

    query_rows_dim = cbd.Dim("T1")
    n1 = cbd.Dim("NQ", min=1, max=N1)
    topk_dim = cbd.Dim("TOPK", min=1, max=topk_capacity)
    key_rows_dim = cbd.Dim("T2")
    boundary_dim = cbd.Dim("B_PLUS_1")
    worker_dim = cbd.Dim("WORKERS", min=1, max=MAX_CUBE_WORKERS)
    # FP4 暂存按最大核数预留；输入形状、实际 launch 核数和 TopK 工作区仍为动态参数。
    staging_workers = MAX_CUBE_WORKERS
    key_stride_dim = cbd.Dim("K_S0")
    scale_stride_dim = cbd.Dim("KS_S0")
    fake = cbd.TensorSpec
    cu_spec = fake((boundary_dim,), cbd.dtypes.int32)
    seqused_q_spec = fake((cbd.Dim("SEQUSED_Q_LENGTH", min=0),), cbd.dtypes.int32)
    cu_seqlens_k_spec = fake((boundary_dim,), cbd.dtypes.int32)
    seqused_k_spec = fake((cbd.Dim("SEQUSED_K_LENGTH", min=0),), cbd.dtypes.int32)
    residual_spec = fake((cbd.Dim("RESIDUAL_LENGTH", min=0),), cbd.dtypes.int32)
    offset_spec = fake((cbd.Dim("OFFSET_ROWS", min=0), N2), cbd.dtypes.int32)
    compiled = cbd.compile(run_fused, fake((query_rows_dim, n1, PACKED_D), cbd.dtypes.uint8),
                           fake((key_rows_dim, PACKED_D), cbd.dtypes.uint8, stride=(key_stride_dim, 1)),
                           fake((key_rows_dim, 4), cbd.dtypes.uint8, stride=(scale_stride_dim, 1)),
                           fake((query_rows_dim, n1), cbd.dtypes.float32),
                           fake((query_rows_dim, n1, 2, 2), cbd.dtypes.float8_e8m0),
                           fake((query_rows_dim, N2, candidate_capacity), cbd.dtypes.int32),
                           fake((query_rows_dim, N2), cbd.dtypes.int32), cu_spec, seqused_q_spec, cu_seqlens_k_spec,
                           seqused_k_spec, residual_spec, cbd.dtypes.int32, cbd.dtypes.int32, offset_spec,
                           fake((staging_workers * STAGING_DEPTH * TILE_N, PACKED_D), cbd.dtypes.uint8),
                           fake((staging_workers * STAGING_DEPTH * TILE_N, LOGICAL_D), cbd.dtypes.fp4x2_e2m1),
                           fake((staging_workers * STAGING_DEPTH * TILE_N, 4), cbd.dtypes.uint8),
                           fake((staging_workers * STAGING_DEPTH * TILE_N, 2, 2), cbd.dtypes.float8_e8m0),
                           fake((worker_dim, tokens), cbd.dtypes.uint16), cbd.dtypes.int64,
                           fake((worker_dim, topk_dim), cbd.dtypes.int32), cbd.dtypes.int64,
                           cbd.dtypes.int64, cbd.dtypes.int64, cbd.dtypes.int64, cbd.dtypes.int64,
                           cbd.dtypes.int64, fake((METADATA_ROWS, METADATA_FIELDS), cbd.dtypes.int32),
                           fake((query_rows_dim, N2, topk_dim), cbd.dtypes.int32),
                           fake((query_rows_dim, N2, topk_dim), cbd.dtypes.bfloat16),
                           cbd.dtypes.int64, cbd.dtypes.int64, cbd.dtypes.int64,
                           fake((key_rows_dim, 1, PACKED_D), cbd.dtypes.uint8, stride=(key_stride_dim, PACKED_D, 1)),
                           fake((key_rows_dim, 1, 2, 2), cbd.dtypes.uint8, stride=(scale_stride_dim, 4, 2, 1)),
                           fake((cbd.Dim("PROFILE_VALUE_ROWS", min=0), N2, topk_dim), cbd.dtypes.bfloat16),
                           # Make closed-over compile choices part of the Native symbol contract.
                           repr((tokens, topk_capacity, candidate_capacity)))
    return compiled


def clear_tnd_caches():
    """Close cached dynamic executables before and after native export."""
    with _TND_COMPILED_KERNEL_LOCK:
        for compiled in _TND_COMPILED_KERNEL.values():
            compiled.close()
        _TND_COMPILED_KERNEL.clear()


def _get_tnd_compiled_fused_runner(*config):
    """Cache the dynamic QSLI executable; shape axes remain dynamic."""
    # DSL native policy is process-wide; never compile a missing runtime binary.
    cache_key = config
    with _TND_COMPILED_KERNEL_LOCK:
        compiled = _TND_COMPILED_KERNEL.get(cache_key)
        if compiled is None:
            compiled = _build_tnd_compiled_fused_runner(*cache_key)
            _TND_COMPILED_KERNEL[cache_key] = compiled
        return compiled


def _validate_tnd_sequence(tensor, name, device, count=None):
    if tensor is None or tensor.dtype != torch.int32 or tensor.ndim != 1:
        raise ValueError(f"{name} must be a one-dimensional int32 tensor")
    if tensor.device != device or device.type != "npu" or not tensor.is_contiguous():
        raise ValueError(f"{name} must be contiguous on the input NPU device")
    if count is not None and tensor.numel() != count:
        raise ValueError(f"{name} must have {count} entries")


def _validate_tnd_geometry(lengths, cu_q, cu_k, used_q, used_k, residual, *, topk, mask_mode, cmp_ratio):
    invalid_input = lengths.ndim != 2 or lengths.shape[1] != 1 or lengths.shape[0] <= 0
    invalid_input = invalid_input or lengths.dtype != torch.int32 or lengths.device.type != "npu"
    if invalid_input or not lengths.is_contiguous():
        raise ValueError("Candidate_block_length must be contiguous NPU int32 (T1,1), T1>0")
    device = lengths.device
    _validate_tnd_sequence(cu_q, "cu_seqlens_q", device)
    if cu_q.numel() < 2:
        raise ValueError("Cu_seqlens_q must contain at least two boundaries")
    batch = cu_q.numel() - 1
    _validate_tnd_sequence(cu_k, "cu_seqlens_k", device, batch + 1)
    for name, tensor in (("seqused_q", used_q), ("seqused_k", used_k)):
        if tensor is not None:
            _validate_tnd_sequence(tensor, name, device, batch)
    if int(mask_mode) not in (0, 3) or not 1 <= int(cmp_ratio) <= 128:
        raise ValueError("Invalid mask_mode or cmp_ratio")
    if not 1 <= int(topk) <= 8192:
        raise ValueError(f"topk must be in [1, 8192], got {topk}")
    if int(mask_mode) == 3 and int(cmp_ratio) != 1:
        _validate_tnd_sequence(residual, "cmp_residual_k", device, batch)
    elif residual is not None:
        raise ValueError("Cmp_residual_k requires mask_mode=3 and cmp_ratio!=1")
    return batch


def _run_tnd(inputs, sequences, options) -> tuple[torch.Tensor, ...]:
    """Run fused QSLI without a Host-built scheduling metadata table.

    ``candidate_block_length[t, 0]`` is the exact number of valid leading
    entries in ``candidate_block_indices[t, 0]`` and must be in ``[0, 2048]``.
    Every entry in that prefix is a logical eight-token block id valid for the
    row's batch; the suffix is ignored.  These value constraints are consumed
    as the device-side contract so Host does not copy candidates or lengths
    back to CPU.  ``metadata`` can supply reusable device-produced S2 shard records.
    """
    (q, k, w, descale_q, candidate_block_indices, candidate_block_length, cu_seqlens_q) = inputs
    (cu_seqlens_k, seqused_q, seqused_k, cmp_residual_k, block_table, output_idx_offset, metadata,
     descale_k) = sequences
    (topk, candidate_block_size, quant_mode, max_seqlen_q, mask_mode, cmp_ratio, layout_q, layout_k,
     return_value) = options
    if int(quant_mode) != 1:
        raise ValueError("QSLI supports MXFP4 quant_mode=1 only")
    if layout_q != "TND" or layout_k != "TND":
        raise ValueError("TND path requires TND Q and K")
    if block_table is not None:
        raise ValueError("Block_table must be None for TND K")
    if k.device.type != "npu":
        raise ValueError("Quant_sparse_lightning_indexer requires NPU q/k tensors")
    if k.dtype != torch.uint8:
        raise TypeError("Q/k storage must be uint8 packed MXFP4")
    if q.ndim != 3:
        raise ValueError("Q must have shape (T1,Nq,64)")
    query_rows = int(q.shape[0])
    invalid_input = query_rows <= 0 or k.ndim != 3 or tuple(k.shape[1:]) != (1, PACKED_D)
    if invalid_input or k.shape[0] <= 0:
        raise ValueError(f"TND key must have shape (T2,1,{PACKED_D}) with T1/T2>0, got {tuple(k.shape)}")
    expected_scale = (k.shape[0], 1, 2, 2)
    if descale_k is None or tuple(descale_k.shape) != expected_scale:
        actual_scale = None if descale_k is None else tuple(descale_k.shape)
        raise ValueError(f"TND key_dequant_scale must have shape {expected_scale}, got {actual_scale}")
    if descale_k.dtype not in (torch.uint8, torch.float8_e8m0fnu):
        raise TypeError("Descale_k must contain E8M0 or uint8 bits")
    if not k.is_contiguous() or not descale_k.is_contiguous():
        raise ValueError("TND K and descale_k must be contiguous")
    logical_k_capacity = int(k.shape[0])
    if not candidate_block_indices.is_contiguous():
        raise ValueError("candidate_block_indices must be contiguous")
    for name, tensor in (("k", k), ("descale_k", descale_k), ("candidate_block_indices", candidate_block_indices),
                         ("candidate_block_length", candidate_block_length)):
        if tensor.device != q.device:
            raise ValueError(f"{name} must share q's device")

    _validate_compute_attributes(candidate_block_size, topk, mask_mode, cmp_ratio, max_seqlen_q)

    _validate_candidate_inputs(candidate_block_indices, candidate_block_length, query_rows)
    batch = _validate_tnd_geometry(candidate_block_length, cu_seqlens_q, cu_seqlens_k, seqused_q, seqused_k,
                                   cmp_residual_k, topk=topk, mask_mode=mask_mode, cmp_ratio=cmp_ratio)
    if output_idx_offset is not None:
        invalid_input = (tuple(output_idx_offset.shape) != (query_rows, N2) or output_idx_offset.dtype != torch.int32
                         or output_idx_offset.device != q.device)
        if invalid_input or not output_idx_offset.is_contiguous():
            raise ValueError("Output_idx_offset must be contiguous int32 (T1,1) on q's device")

    # Static capacity supplies the rolled loop bound; dynamic lengths and
    # candidate prefixes are consumed in the kernel and never copied to CPU.
    # Compile the candidate-capacity workspace once.  ``logical_k_capacity``
    # is overridden by the per-batch effective used_k in TND.
    full_tokens = CANDIDATE_CAPACITY * CANDIDATE_BLOCK_SIZE
    if metadata is None:
        raise ValueError("Metadata is required; call quant_sparse_lightning_indexer_metadata before this operator")
    if metadata.device != q.device:
        raise ValueError("Metadata must be on q's device")
    invalid_input = metadata.dtype != torch.int32 or metadata.ndim != 1 or metadata.numel() != METADATA_ELEMENTS
    if invalid_input or not metadata.is_contiguous():
        raise ValueError("Metadata must be contiguous int32 [1024] in LI/LD boundary format")
    tokens = full_tokens
    device_index = q.device.index
    stream = torch.npu.current_stream(device_index)
    worker_count = int(cbd.get_platform_info(stream=stream).cube_core_num)
    if not 1 <= worker_count <= LD_RECORD_START:
        raise RuntimeError(f"Unsupported Cube core count {worker_count}; LI metadata supports 1..{LD_RECORD_START}")

    sparse_indices = torch.empty((worker_count * 2, N2, int(topk)), dtype=torch.int32, device=q.device)
    sparse_values = torch.empty((worker_count * 2, N2, int(topk)), dtype=torch.bfloat16, device=w.device)
    staging_key = torch.empty((MAX_CUBE_WORKERS * STAGING_DEPTH * TILE_N, PACKED_D), dtype=q.dtype, device=q.device)
    staging_scale = torch.empty((MAX_CUBE_WORKERS * STAGING_DEPTH * TILE_N, 4), dtype=q.dtype, device=q.device)
    key_workspace = torch.empty((worker_count, tokens), dtype=torch.uint16, device=q.device)
    selected_position_workspace = torch.empty((worker_count, int(topk)), dtype=torch.int32, device=q.device)

    # Optional inputs use an existing int32 tensor as an ABI placeholder.
    # Zero-length dynamic axes guard every dummy access at runtime.
    empty_seq = metadata[:0] if any(tensor is None for tensor in (seqused_q, seqused_k, cmp_residual_k)) else None
    seqused_q_npu = seqused_q if seqused_q is not None else empty_seq
    seqused_k_npu = seqused_k if seqused_k is not None else empty_seq
    residual_npu = cmp_residual_k if cmp_residual_k is not None else empty_seq
    offset_npu = output_idx_offset if output_idx_offset is not None else candidate_block_length[:0]

    output_shape = (query_rows, N2, int(topk))
    final_sparse_indices = torch.full(output_shape, -1, dtype=torch.int32, device=q.device)
    final_sparse_values = torch.zeros(output_shape, dtype=torch.bfloat16, device=q.device)
    profile_values = final_sparse_values if return_value else final_sparse_values[:0]
    _get_tnd_compiled_fused_runner(tokens, _topk_capacity(int(topk)),
                                   CANDIDATE_CAPACITY)(q, k.view(int(k.shape[0]), PACKED_D),
                                   descale_k.view(int(descale_k.shape[0]), 4).view(torch.uint8), w,
                                   descale_q.view(torch.float8_e8m0fnu), candidate_block_indices,
                                   candidate_block_length, cu_seqlens_q, seqused_q_npu, cu_seqlens_k,
                                   seqused_k_npu, residual_npu, int(cmp_ratio), int(mask_mode),
                                   offset_npu, staging_key, staging_key.view(torch.int8), staging_scale,
                                   staging_scale.reshape(-1, 2, 2).view(torch.float8_e8m0fnu), key_workspace,
                                   key_workspace.data_ptr(), selected_position_workspace, sparse_indices.data_ptr(),
                                   sparse_values.data_ptr(), worker_count, query_rows, batch, logical_k_capacity,
                                   metadata.view(METADATA_ROWS, METADATA_FIELDS), final_sparse_indices,
                                   final_sparse_values, int(return_value), min(worker_count * 2, query_rows),
                                   0 if output_idx_offset is None else output_idx_offset.data_ptr(), k,
                                   descale_k.view(torch.uint8), profile_values)
    return (final_sparse_indices, final_sparse_values if return_value else profile_values.view(-1))
