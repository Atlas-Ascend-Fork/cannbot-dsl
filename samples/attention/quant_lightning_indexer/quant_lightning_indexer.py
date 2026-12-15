# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


# fmt: off

"""Public QLI MXFP4 implementation.

The public ABI is the one in the public interface specification: q is ``uint8[T1,32,64]`` and
k is ``uint8[block_num,block_size,1,64]`` (two packed E2M1 values per byte).
The Torch-facing host layer only validates the public ABI, builds launch
metadata/workspaces, and allocates public outputs.  It never creates
test inputs or computes a CPU reference.  DSL kernels load native FP4 E2M1
into L1/L0 and perform the Cube MX QK product into an FP32 accumulator.
Cube reads paged K and scales directly from GM. Two directed F322BF16
FIXP copies deliver the M halves to their AIVs. VEC1 applies BF16 ReLU,
weighted reduction and uint16 streaming TopK, with optional candidate TopK.
"""

from __future__ import annotations


__all__ = ["quant_lightning_indexer"]

import os
import threading
from typing import NamedTuple, Optional

import cannbotdsl as cbd
import cannbotdsl.reg as reg
import torch


# Group six N1=32 query rows into an M192 tile; N1=64 uses four rows.
QUERY_TILE_ROWS = 6
TILE_M = 32 * QUERY_TILE_ROWS
TILE_N = 256
QK_COLUMNS = TILE_N
CACHE_TOKENS = 25600
LOGICAL_D = 128
PACKED_D = LOGICAL_D // 2
N1 = 32
N2 = 1
VEC_TILE = 128
CANDIDATE_BLOCK_SIZE = 8
TOPK_TRUNK_LEN = 26624
MAX_CUBE_WORKERS = 36
# Metadata 的 LI 区占 36 行，LD/FD 归并记录从固定第 36 行开始。
LD_RECORD_START = 36
METADATA_ELEMENTS = 1024
METADATA_FIELDS = 8
METADATA_ROWS = METADATA_ELEMENTS // METADATA_FIELDS
OWNER_PACK_ROWS = 8
# 该 TopK 容量采用缓存分数路径，其余容量使用通用流式路径。
CACHED_TOPK_COUNT = 512
BF16_NEG_INF_BITS = 0xFF80

BF16_SIGN_BIT = 0x8000


UINT16_ALL_BITS = 0xFFFF


OWNER_SCORE_COLUMNS = 512
OWNER_MIN_TOKENS = 32768


OWNER_MAX_TOKENS = 131072

STREAM_TOPK_TRUNK_LEN = 16384
MAX_MERGE_PARTS = 8
MAX_PA_BLOCK_SIZE = 1024
PA_BLOCK_ALIGNMENT = 16
QK_ROW_BYTES = TILE_N * 2
CACHED_QK_UB_BYTES = max(TILE_M * QK_ROW_BYTES, 98304)
CACHED_SCORE_UB_BYTES = (QUERY_TILE_ROWS // 2) * CACHE_TOKENS * 2
CACHED_HISTOGRAM_UB_OFFSET = CACHED_QK_UB_BYTES + CACHED_SCORE_UB_BYTES
HISTOGRAM_SLOT_OFFSET = QK_ROW_BYTES // 2
CACHED_VECTOR_UB_OFFSET = CACHED_HISTOGRAM_UB_OFFSET + QUERY_TILE_ROWS * QK_ROW_BYTES + QK_ROW_BYTES
VECTOR_AFTER_QK_BYTES = 12288
# Keep histogram slots beyond the weights and both score-copy buffers.
HISTOGRAM_AFTER_QK_BYTES = 18432
# 缓存 TopK 的临时索引与输出使用已排空的 QK 区，不覆盖缓存分数。
CACHED_TOPK_INDEX_OFFSET = CACHE_TOKENS * 2 + 1024
KEY_STORAGE_ROW_ELEMENTS = N2 * PACKED_D
KEY_SCALE_STORAGE_ROW_ELEMENTS = N2 * 2 * 2


@cbd.jit
def _need_topk_values(metadata, return_values):
    return cbd.dtypes.int64(1 if metadata[LD_RECORD_START, 0] != 0 else return_values)


BYTE_CACHE_TOKENS = 49664


STREAM_ROWS = QUERY_TILE_ROWS // 2


STREAM_POOL_TOKENS = 8192


STREAM_PAGE_TOKENS = 4096


STREAM_ARENA_OFFSET = 98304


BYTE_ROW2_OFFSET = 2 * BYTE_CACHE_TOKENS


BYTE_OVERFLOW_OFFSET = STREAM_ROWS * BYTE_CACHE_TOKENS


BYTE_META_OFFSET = BYTE_OVERFLOW_OFFSET + STREAM_ROWS * CACHED_TOPK_COUNT * 2


STREAM_ARENA_BYTES = BYTE_META_OFFSET + STREAM_ROWS * 128 * 2


BYTE_FALLBACK_SCRATCH_OFFSET = 2 * BYTE_CACHE_TOKENS - STREAM_ARENA_OFFSET


BYTE_SEED_OFFSET = BYTE_CACHE_TOKENS - STREAM_ROWS * TILE_N * 2


STREAM_INDICES_OFFSET = STREAM_ROWS * STREAM_POOL_TOKENS * 2


STREAM_POSITIONS_OFFSET = 2 * STREAM_INDICES_OFFSET


STREAM_HISTOGRAM_OFFSET = STREAM_POSITIONS_OFFSET + STREAM_POOL_TOKENS * 2


STREAM_CARRIER_OFFSET = STREAM_HISTOGRAM_OFFSET + 256 * 2


STREAM_THRESHOLDS_OFFSET = STREAM_CARRIER_OFFSET + 64 * 4


STREAM_COUNTS_OFFSET = STREAM_THRESHOLDS_OFFSET + STREAM_ROWS * 16 * 2


STREAM_PACKED_OFFSET = STREAM_COUNTS_OFFSET + STREAM_ROWS * 8 * 4


STREAM_TMP_VALUES_OFFSET = STREAM_PACKED_OFFSET + STREAM_PAGE_TOKENS * 2


STREAM_TMP_INDICES_OFFSET = STREAM_TMP_VALUES_OFFSET + CACHED_TOPK_COUNT * 2


STREAM_STAGE_OFFSET = STREAM_TMP_INDICES_OFFSET + CACHED_TOPK_COUNT * 2

UB_CAPACITY_BYTES = 256 * 1024
UB_ALIGNMENT_BYTES = 32
# TopK 阶段的直方图与阈值暂存；避免覆盖仍待选择的缓存分数。
TOPK_HISTOGRAM_UB_OFFSET = CACHED_HISTOGRAM_UB_OFFSET + QUERY_TILE_ROWS * QK_ROW_BYTES
TOPK_TARGET_UB_OFFSET = CACHED_VECTOR_UB_OFFSET


DMA_TOPK_SELECT_TOPK = 512


DMA_TOPK_SELECT_POOL_CAPACITY = 18432


DMA_TOPK_SELECT_COMPACT_LIMIT = 2048


DMA_TOPK_SELECT_GROUP_SIZE = 16384


DMA_TOPK_SELECT_PAGE_SIZE = 4096


DMA_TOPK_SELECT_PAGE_BITS = DMA_TOPK_SELECT_PAGE_SIZE.bit_length() - 1


assert DMA_TOPK_SELECT_PAGE_SIZE == 1 << DMA_TOPK_SELECT_PAGE_BITS


POOL_ALIGNMENT_ELEMENTS = VEC_TILE


@cbd.jit
def _encode_bf16_sort_key(value, mask):
    bits = reg.vreinterpret(value, cbd.dtypes.uint16)
    # Negative BF16 values reverse their bit order. Positive values flip the sign bit.
    flip = reg.vselect(reg.vdups(UINT16_ALL_BITS, cbd.dtypes.uint16, mask=mask),
                       reg.vdups(BF16_SIGN_BIT, cbd.dtypes.uint16, mask=mask),
                       cond_mask=reg.vges(bits, BF16_SIGN_BIT, mask=mask))
    return reg.vbitwise_xor(bits, flip, mask=mask)


@cbd.jit
def _decode_bf16_sort_key(keys, mask):
    flip = reg.vselect(reg.vdups(BF16_SIGN_BIT, cbd.dtypes.uint16, mask=mask),
                       reg.vdups(UINT16_ALL_BITS, cbd.dtypes.uint16, mask=mask),
                       cond_mask=reg.vges(keys, BF16_SIGN_BIT, mask=mask))
    return reg.vbitwise_xor(keys, flip, mask=mask)


class _UbPool:
    """编译期 UB 区间规划：保留显式别名，为其余暂存分配空闲区间。"""

    def __init__(self, start=0):
        self.start = start
        self.regions = []

    def slots(self, shape, dtype, depth=1, stride=None, addr=None):
        if stride is None:
            strides = []
            element_stride = 1
            for axis_size in reversed(shape):
                strides.insert(0, element_stride)
                element_stride *= axis_size
            stride = tuple(strides)
        span_bytes = (sum((size - 1) * step for size, step in zip(shape, stride)) + 1) * dtype.bits // 8
        alignment_mask = UB_ALIGNMENT_BYTES - 1
        slot_pitch = (span_bytes + alignment_mask) // UB_ALIGNMENT_BYTES * UB_ALIGNMENT_BYTES
        start = (self.start + alignment_mask) // UB_ALIGNMENT_BYTES * UB_ALIGNMENT_BYTES if addr is None else addr
        if addr is None:
            for ub_begin, ub_end in sorted(self.regions):
                if start + slot_pitch * depth <= ub_begin:
                    break
                start = max(start, ub_end)
        self.regions.append((start, start + slot_pitch * depth))
        if start < 0 or start + span_bytes + (depth - 1) * slot_pitch > UB_CAPACITY_BYTES:
            raise ValueError("QLI UB allocation exceeds the device capacity")
        ub_root = cbd.UB.view(UB_CAPACITY_BYTES)
        return [cbd.from_tensor(
                ub_root, dtype=dtype, offset=start + slot * slot_pitch, layout=cbd.make_layout(shape, stride=stride))
                for slot in range(depth)]


def _ub_buffer(pool, memloc, shape, dtype, *, addr=None, stride=None):
    return cbd.make_buffer(pool.slots(shape, dtype, stride=stride, addr=addr)[0])


def _ub_ring_buffer(pool, memloc, shape, dtype, *, depth=1, addr=None, stride=None):
    slots = pool.slots(shape, dtype, depth=depth, stride=stride, addr=addr)
    return cbd.make_ring_buffer(slots)


def ceil_div(value: int, divisor: int) -> int:
    return (int(value) + int(divisor) - 1) // int(divisor)


def _pa_axis0_storage_rows(
    tensor: torch.Tensor, name: str, expected_inner_strides: tuple[int, ...], storage_row_elements: int
    ) -> tuple[int, int]:
    """Validate ASC's PA stride contract and expose its storage-row span.

    Only axis 0 may contain padding. The returned extent includes that
    padding without copying or repacking public input data; the fused kernel
    still selects physical pages with the original axis-0 stride.
    """
    strides = tuple(int(step) for step in tensor.stride())
    if strides[1:] != expected_inner_strides:
        raise ValueError(f"{name} only supports non-contiguous storage on axis 0 in PA_BBND layout")
    stride0 = strides[0]
    if stride0 < int(tensor.shape[1]) * storage_row_elements:
        raise ValueError(f"{name} axis-0 stride must preserve non-overlapping PA pages")
    if stride0 % storage_row_elements != 0:
        raise ValueError(f"{name} axis-0 stride must preserve complete PA storage rows")
    blocks = int(tensor.shape[0])
    if blocks <= 0:
        raise ValueError(f"{name} must contain at least one physical PA block")
    storage_rows = (blocks - 1) * (stride0 // storage_row_elements) + int(tensor.shape[1])
    return stride0, storage_rows


@cbd.jit
def _packed_query_rows(length, cap):
    groups = max(1, (length + cap - 1) // cap)
    return 2 * max(1, (length + 2 * groups - 1) // (2 * groups))


@cbd.jit
def _pairwise_max(left, right, mask):
    even, odd = reg.vdeinterleave(left, right)
    return reg.vmax(even, odd, mask=mask)


@cbd.jit
def _candidate_block_maxima(keys, row_offset, block_mask, columns: cbd.Constexpr = OWNER_SCORE_COLUMNS):
    """Reduce each group of eight adjacent scores across a 256- or 512-token tile."""
    full_mask = reg.update_mask(128, elem_bits=16)[0]
    first = _pairwise_max(reg.vload(keys, row_offset), reg.vload(keys, row_offset + 128), full_mask)
    if cbd.const_expr(columns == OWNER_SCORE_COLUMNS):
        second = _pairwise_max(reg.vload(keys, row_offset + 256), reg.vload(keys, row_offset + 384), full_mask)
    else:
        second = first
    quads = _pairwise_max(first, second, full_mask)
    return _pairwise_max(quads, quads, block_mask)


@cbd.jit
def _gather_candidate_block_maxima(keys, row_offset, block_mask):
    offsets = reg.vadds(reg.vmuls(reg.varange(0, cbd.dtypes.uint16), CANDIDATE_BLOCK_SIZE, mask=block_mask), row_offset,
                        mask=block_mask)
    maximum = reg.vgather(keys, offsets, mask=block_mask)
    for lane in cbd.range_constexpr(1, CANDIDATE_BLOCK_SIZE):
        lane_offsets = reg.vadds(offsets, lane, mask=block_mask)
        maximum = reg.vmax(maximum, reg.vgather(keys, lane_offsets, mask=block_mask), mask=block_mask)
    return maximum


class Owner64Vector:
    def __init__(self, n1):
        self.n1 = int(n1)
        self.vec_rows = OWNER_PACK_ROWS
        self.subblock_idx = 0
        self.ub_pool = _UbPool(196608)
        self.weight_ub = _ub_ring_buffer(self.ub_pool, cbd.MemLoc.UB, (self.vec_rows, self.n1), cbd.dtypes.float32,
                                         depth=1)
        self.packed_weight = _ub_buffer(self.ub_pool, cbd.MemLoc.UB, (self.vec_rows, 128), cbd.dtypes.bfloat16)
        self.key_ub = _ub_ring_buffer(self.ub_pool, cbd.MemLoc.UB, (2, 512), cbd.dtypes.uint16, depth=2)

    @cbd.jit
    def load_weights(self, weights, public_row_base, task_span_count):
        weight_row = cbd.dtypes.int64(public_row_base) + cbd.dtypes.int64(self.subblock_idx) * self.vec_rows
        if cbd.dtypes.int32(self.subblock_idx) * self.vec_rows >= task_span_count:
            weight_row = cbd.dtypes.int64(public_row_base)
        cbd.mem_copy(self.weight_ub.next_write()[:task_span_count, None],
                     weights[weight_row:weight_row + task_span_count, None])
        weight_read = self.weight_ub.next_read()
        with cbd.vf(mode="simd"):
            mask32 = reg.update_mask(self.n1, elem_bits=32)[0]
            mask16 = reg.update_mask(self.n1, elem_bits=16)[0]
            for row in cbd.range_constexpr(self.vec_rows):
                weight = reg.vcast(reg.vload(weight_read, row * self.n1), cbd.dtypes.bfloat16, mask=mask32,
                                   reg_layout=reg.RegLayout.ZERO)
                packed = reg.vpack(reg.vreinterpret_lanes(weight, cbd.dtypes.uint32), cbd.dtypes.uint16, part="lower")
                reg.vstore(self.packed_weight, row * self.n1, reg.vreinterpret(packed, cbd.dtypes.bfloat16), mask16)
            reg.vmem_bar("vst_vld")

    # 处理单 Vector 接收的 M64/N512 结果，完成两行加权评分。
    @cbd.jit
    def score(self, qk_handoff, query_start, paired: cbd.Constexpr):
        key_write = self.key_ub.next_write()
        with cbd.vf(mode="simd"):
            mask16 = reg.update_mask(128, elem_bits=16)[0]
            acc0_0 = reg.vdups(0.0, cbd.dtypes.bfloat16, mask=mask16)
            acc0_1 = reg.vdups(0.0, cbd.dtypes.bfloat16, mask=mask16)
            acc0_2 = reg.vdups(0.0, cbd.dtypes.bfloat16, mask=mask16)
            acc0_3 = reg.vdups(0.0, cbd.dtypes.bfloat16, mask=mask16)
            acc1_0 = reg.vdups(0.0, cbd.dtypes.bfloat16, mask=mask16)
            acc1_1 = reg.vdups(0.0, cbd.dtypes.bfloat16, mask=mask16)
            acc1_2 = reg.vdups(0.0, cbd.dtypes.bfloat16, mask=mask16)
            acc1_3 = reg.vdups(0.0, cbd.dtypes.bfloat16, mask=mask16)
            for group in cbd.range(self.n1, unroll=1):
                w0 = reg.vload_broadcast(self.packed_weight, (query_start + 0) * self.n1 + group)
                x0_0 = reg.vload(qk_handoff, (0 * self.n1 + group) * 512 + 0)
                acc0_0 = reg.vmula(acc0_0, x0_0, w0, mask=mask16)
                x0_1 = reg.vload(qk_handoff, (0 * self.n1 + group) * 512 + 128)
                acc0_1 = reg.vmula(acc0_1, x0_1, w0, mask=mask16)
                x0_2 = reg.vload(qk_handoff, (0 * self.n1 + group) * 512 + 256)
                acc0_2 = reg.vmula(acc0_2, x0_2, w0, mask=mask16)
                x0_3 = reg.vload(qk_handoff, (0 * self.n1 + group) * 512 + 384)
                acc0_3 = reg.vmula(acc0_3, x0_3, w0, mask=mask16)
                if cbd.const_expr(paired):
                    w1 = reg.vload_broadcast(self.packed_weight, (query_start + 1) * self.n1 + group)
                    x1_0 = reg.vload(qk_handoff, (1 * self.n1 + group) * 512 + 0)
                    acc1_0 = reg.vmula(acc1_0, x1_0, w1, mask=mask16)
                    x1_1 = reg.vload(qk_handoff, (1 * self.n1 + group) * 512 + 128)
                    acc1_1 = reg.vmula(acc1_1, x1_1, w1, mask=mask16)
                    x1_2 = reg.vload(qk_handoff, (1 * self.n1 + group) * 512 + 256)
                    acc1_2 = reg.vmula(acc1_2, x1_2, w1, mask=mask16)
                    x1_3 = reg.vload(qk_handoff, (1 * self.n1 + group) * 512 + 384)
                    acc1_3 = reg.vmula(acc1_3, x1_3, w1, mask=mask16)
            acc0_0 = reg.vadds(acc0_0, 0.0, mask=mask16)
            sortable_bits = _encode_bf16_sort_key(acc0_0, mask16)
            key = sortable_bits
            reg.vstore(key_write, 0 * 512 + 0, key, mask16)
            acc0_1 = reg.vadds(acc0_1, 0.0, mask=mask16)
            sortable_bits = _encode_bf16_sort_key(acc0_1, mask16)
            key = sortable_bits
            reg.vstore(key_write, 0 * 512 + 128, key, mask16)
            acc0_2 = reg.vadds(acc0_2, 0.0, mask=mask16)
            sortable_bits = _encode_bf16_sort_key(acc0_2, mask16)
            key = sortable_bits
            reg.vstore(key_write, 0 * 512 + 256, key, mask16)
            acc0_3 = reg.vadds(acc0_3, 0.0, mask=mask16)
            sortable_bits = _encode_bf16_sort_key(acc0_3, mask16)
            key = sortable_bits
            reg.vstore(key_write, 0 * 512 + 384, key, mask16)
            if cbd.const_expr(paired):
                acc1_0 = reg.vadds(acc1_0, 0.0, mask=mask16)
                sortable_bits = _encode_bf16_sort_key(acc1_0, mask16)
                key = sortable_bits
                reg.vstore(key_write, 1 * 512 + 0, key, mask16)
                acc1_1 = reg.vadds(acc1_1, 0.0, mask=mask16)
                sortable_bits = _encode_bf16_sort_key(acc1_1, mask16)
                key = sortable_bits
                reg.vstore(key_write, 1 * 512 + 128, key, mask16)
                acc1_2 = reg.vadds(acc1_2, 0.0, mask=mask16)
                sortable_bits = _encode_bf16_sort_key(acc1_2, mask16)
                key = sortable_bits
                reg.vstore(key_write, 1 * 512 + 256, key, mask16)
                acc1_3 = reg.vadds(acc1_3, 0.0, mask=mask16)
                sortable_bits = _encode_bf16_sort_key(acc1_3, mask16)
                key = sortable_bits
                reg.vstore(key_write, 1 * 512 + 384, key, mask16)
            reg.vmem_bar("vst_vld")


class _QliInputs(NamedTuple):
    query: object
    key: object
    weights: object
    query_scale: object
    key_scale: object
    key_stride0: object
    key_dequant_scale_stride0: object
    block_table: object


class _TaskOutputs(NamedTuple):
    key_out: object
    candidate_key_out: object
    sparse_indices: object
    sparse_value_bits: object
    candidate_indices: object
    candidate_value_bits: object
    candidate_length: object


class _TaskSchedule(NamedTuple):
    batch_idx: object
    public_row_base: object
    query_offset: object
    task_span_count: object
    task_active_count: object
    used_q: object
    actual_s2: object
    cmp_residual: object
    workspace_task_idx: object
    tokens: object
    tile_begin: object
    tile_end: object
    row_ld: object


class _FinalOutputs(NamedTuple):
    final_indices: object
    final_bits: object
    final_candidates: object
    final_candidate_bits: object


class _ScoredRow(NamedTuple):
    score0: object
    score1: object
    row: object
    valid: object


class _ScoreMasks(NamedTuple):
    mask16: object
    zero_hist: object
    reset16: object


class _VectorBuffers(NamedTuple):
    qk_handoff: object
    weights: object
    key_out: object
    candidate_key_out: object
    candidate_length_out: object


class _VectorRows(NamedTuple):
    public_row_base: object
    task_span_count: object
    task_active_count: object
    workspace_task_idx: object
    task_q_offset: object
    task_used_q: object


class _VectorTile(NamedTuple):
    token_offset: object
    actual_s2: object
    cmp_residual: object
    total_candidate_tokens: object
    workspace_token_offset: object
    tile_tokens: object


class _VectorCache(NamedTuple):
    stream_hist: object
    hist: object
    cache_task: object
    stream_task: object
    stream_total: object


class _SixRowTile(NamedTuple):
    token_tile: object
    qk_slot: object
    hist_slot: object
    stream_hist: object
    cache_task: object
    stream_task: object
    tokens: object
    c0: object
    c1: object
    c2: object


class _MergeBuffers(NamedTuple):
    partial_indices: object
    partial_bits: object
    indices: object
    bits: object
    metadata: object


class _MergeRows(NamedTuple):
    rows: object
    cu_seqlens_q: object
    query_tile_rows: object
    workspace_stride: object
    has_cu: object


class _MergeOptions(NamedTuple):
    output_offset_address: object
    need_values: object


class _ByteBucket(NamedTuple):
    bucket_key: object
    byte_base: object
    byte_used: object


class _ByteChunk(NamedTuple):
    row: object
    valid_count: object
    byte_cache: object
    cache_offset: object


class _ByteHistogram(NamedTuple):
    histogram_low_reg: object
    histogram_high_reg: object
    mask16: object
    zero_hist: object


class _ByteScoreCache(NamedTuple):
    byte_cache: object
    key_write: object
    hist: object
    workspace_offset: object


class _RowScoreCache(NamedTuple):
    mode: object
    key_write: object
    hist: object
    workspace_offset: object


class _OwnerBuffers(NamedTuple):
    query_ring: object
    qk_slot: object
    key_read: object
    key_out: object


class _OwnerTile(NamedTuple):
    query_start: object
    owner: object
    task_span_count: object
    workspace_task_idx: object
    token_tile: object
    tile_begin: object
    tokens: object


class _EmptyGroupSchedule(NamedTuple):
    total_q: object
    batch_count: object
    tokens: object


class _QliSequences(NamedTuple):
    cu_seqlens_q: object
    seqused_q: object
    seqused_k: object
    cmp_residual_k: object


class _KernelSchedule(NamedTuple):
    total_q: object
    batch_count: object
    tokens: object
    metadata: object


class _KernelMergeOutputs(NamedTuple):
    final_indices: object
    final_bits: object
    final_candidates: object
    final_candidate_bits: object


class _RunnerConfig(NamedTuple):
    topk: object
    candidate_enabled: object
    candidate_topk: object
    key_copy_rows: object
    split_count: object
    n1: object
    query_tile_rows: object
    streaming_mode: object
    tnd_layout: object


class _WorkspaceOffsets(NamedTuple):
    candidate_key: object
    candidate_bits: object
    partial_indices: object
    partial_values: object
    partial_candidates: object
    partial_candidate_bits: object
    candidate_output: object
    disabled_length: object


class _ScoreAccumulators(NamedTuple):
    query0_s2_half0_acc_reg: object
    query0_s2_half1_acc_reg: object
    query1_s2_half0_acc_reg: object
    query1_s2_half1_acc_reg: object
    query2_s2_half0_acc_reg: object
    query2_s2_half1_acc_reg: object


class QliRawTopKWorkspace:
    """UB scratch shared by sequential Sparse and Candidate TopK stages."""

    def __init__(
        self, max_trunk_len: int, max_topk: int, pipelined: bool = False, live_histogram=None, merge_only=False):
        self.ub_pool = _UbPool()
        if live_histogram is not None:
            self.ub_pool.regions.append(live_histogram)
        self.max_trunk_len = int(max_trunk_len)
        self.max_topk = int(max_topk)
        self.pipelined = bool(pipelined)
        self.topk_pad = ceil_div(self.max_topk, 256) * 256
        self.merge_len_pad = ceil_div(self.topk_pad + self.max_trunk_len, 128) * 128
        self._allocate_buffers(merge_only)

    def _allocate_buffers(self, merge_only=False):
        if self.pipelined:
            self.current_trunk = _ub_ring_buffer(self.ub_pool, cbd.MemLoc.UB, (1, self.max_trunk_len),
                                                 cbd.dtypes.uint16, depth=1, addr=4 * self.merge_len_pad)
        self.merge_key = _ub_ring_buffer(self.ub_pool, cbd.MemLoc.UB, (1, self.merge_len_pad), cbd.dtypes.uint16,
                                         depth=2 if self.pipelined else 1, addr=0)
        self._allocate_index_scratch(merge_only)
        if not merge_only:
            self.history_idx = _ub_buffer(self.ub_pool, cbd.MemLoc.UB, (2, self.topk_pad), cbd.dtypes.int32)
            self.next_idx = self.history_idx

    def _allocate_index_scratch(self, merge_only=False):
        self.tmp_idx = _ub_buffer(self.ub_pool, cbd.MemLoc.UB, (self.merge_len_pad,), cbd.dtypes.uint16)
        self.histogram = _ub_buffer(
            self.ub_pool, cbd.MemLoc.UB, (256,), cbd.dtypes.uint16, addr=TOPK_HISTOGRAM_UB_OFFSET)
        self.high_target_carrier = _ub_buffer(
            self.ub_pool, cbd.MemLoc.UB, (64,), cbd.dtypes.int32, addr=TOPK_TARGET_UB_OFFSET)
        if not merge_only:
            self.history_key = _ub_buffer(self.ub_pool, cbd.MemLoc.UB, (2, self.topk_pad), cbd.dtypes.uint16)
            self.next_history_key = self.history_key


class QliRawTopKSelector:
    """Select TopK within one AIV, merging each score chunk into the row's TopK history."""

    def __init__(self, topk: int, workspace: QliRawTopKWorkspace, trunk_len=None, rank=None):
        self.ub_pool = workspace.ub_pool
        self.topk = topk if rank is None else rank
        self.topk_capacity = int(topk)
        self.dynamic_rank = rank is not None
        if self.topk_capacity <= 0:
            raise ValueError("ASC raw TopK requires positive topk")
        # The ASC VF works in fixed 16K trunks.  The number of complete trunks
        # and the final tail length are runtime values so one compiled kernel
        # can serve every supported S2.
        self.trunk_len = workspace.max_trunk_len if trunk_len is None else trunk_len
        # ASC reserves history in 256-element units before the next trunk.
        self.topk_pad = ceil_div(self.topk_capacity, 256) * 256
        self.merge_len_pad = ceil_div(self.topk_pad + self.trunk_len, 128) * 128
        self.workspace = workspace
        self.pipelined = bool(getattr(workspace, "pipelined", False))
        if (self.trunk_len > workspace.max_trunk_len or self.topk_capacity > workspace.max_topk
            or self.merge_len_pad > workspace.merge_len_pad):
            raise ValueError("TopK selector exceeds the shared UB workspace")
        # Final V->MTE3 stages are selector-owned so Sparse and Candidate can
        # share computational scratch without racing each other's GM writes.
        self.output_idx_stage = _ub_ring_buffer(self.ub_pool, cbd.MemLoc.UB, (1, self.topk_capacity), cbd.dtypes.int32,
                                                depth=1)
        self.output_value_bits_stage = _ub_ring_buffer(self.ub_pool, cbd.MemLoc.UB, (1, self.topk_capacity),
                                                       cbd.dtypes.uint16, depth=1)
        self.hist_slot0 = workspace.histogram
        self.hist_slot1 = workspace.histogram

    @cbd.jit
    def _ranked_output_vf(self, keys, pos32, chunk, mask16, mask32, index_base, output_valid_count):
        value_bits = _decode_bf16_sort_key(keys, mask16)
        valid32 = reg.vlts(reg.varange(chunk * 64, cbd.dtypes.uint32), output_valid_count, mask=mask32)
        valid16 = reg.vlts(reg.varange(chunk * 64, cbd.dtypes.uint16), output_valid_count, mask=mask16)
        indices = reg.vselect(reg.vadds(reg.vreinterpret(pos32, cbd.dtypes.int32), index_base, mask=mask32),
                              reg.vdups(-1, cbd.dtypes.int32, mask=mask32), cond_mask=valid32)
        value_bits = reg.vselect(
            value_bits, reg.vdups(BF16_NEG_INF_BITS, cbd.dtypes.uint16, mask=mask16), cond_mask=valid16)
        return (indices, value_bits)

    @cbd.jit
    def _collect_threshold_indices_vf(self, sort_key, valid_len, tmp_idx, kth):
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

    @cbd.jit
    def _emit_indices_only_vf(self, tmp, out, output_valid_count, index_base):
        for chunk in cbd.range((self.topk + 63) // 64, unroll=1):
            mask = reg.update_mask(self.topk - chunk * 64, elem_bits=32)[0]
            positions = reg.vunpack(reg.vload(tmp, chunk * 64), cbd.dtypes.uint32, part="lower")
            indices = reg.vadds(reg.vreinterpret(positions, cbd.dtypes.int32), index_base, mask=mask)
            valid = reg.vlts(reg.varange(chunk * 64, cbd.dtypes.uint32), output_valid_count, mask=mask)
            reg.vstore(out, chunk * 64,
                       reg.vselect(indices, reg.vdups(-1, cbd.dtypes.int32, mask=mask), cond_mask=valid), mask)

    @cbd.jit
    def _prepare_ld_merge(self, partial_indices, partial_bits, valid_length, preloaded):
        if not preloaded:
            cbd.mem_copy(cbd.from_tensor(self.ld_indices.next_write(), layout=cbd.make_layout((1, valid_length))),
                         partial_indices[0:1, 0:valid_length])
            cbd.mem_copy(cbd.from_tensor(self.ld_bits.next_write(), layout=cbd.make_layout((1, valid_length))),
                         partial_bits[0:1, 0:valid_length])
        current_trunk = self.workspace.merge_key
        trunk_write = current_trunk.next_write()
        ld_idx_read = self.ld_indices.next_read()
        ld_bits_read = self.ld_bits.next_read()
        with cbd.vf(mode="simd"):
            mask16 = reg.update_mask(64, elem_bits=16)[0]
            mask32 = reg.update_mask(64, elem_bits=32)[0]
            for chunk in cbd.range((valid_length + 63) // 64, unroll=1):
                count = min(64, valid_length - chunk * 64)
                mask16 = reg.update_mask(count, elem_bits=16)[0]
                mask32 = reg.update_mask(count, elem_bits=32)[0]
                bits = reg.vload(ld_bits_read, chunk * 64)
                indices = reg.vload(ld_idx_read, chunk * 64)
                keys = _encode_bf16_sort_key(bits, mask16)
                valid32 = reg.vselect(reg.vdups(1, cbd.dtypes.int32, mask=mask32),
                                      reg.vdups(0, cbd.dtypes.int32, mask=mask32),
                                      cond_mask=reg.vges(indices, 0, mask=mask32))
                valid16 = reg.vpack(reg.vreinterpret(valid32, cbd.dtypes.uint32), cbd.dtypes.uint16, part="lower")
                keys = reg.vselect(
                    keys, reg.vdups(0, cbd.dtypes.uint16, mask=mask16), cond_mask=reg.veqs(valid16, 1, mask=mask16))
                reg.vstore(trunk_write, chunk * 64, keys, mask16)
            reg.vmem_bar("vst_vld")
        trunk_read = current_trunk.next_read()
        self._find_indices(trunk_read, valid_length, self.workspace.tmp_idx, self.workspace.histogram,
                           self.workspace.high_target_carrier)
        return (trunk_read, ld_idx_read, ld_bits_read)

    @cbd.jit
    def _emit_ld_values(self, current_trunk, ld_indices, ld_bits, output_offset, gm_sparse_indices,
                        gm_selected_value_bits, emit_gm=1):
        output_idx_stage = self.output_idx_stage.next_write()
        out_value_bits = self.output_value_bits_stage.next_write()
        output_valid_count = cbd.dtypes.int32(self.topk)
        with cbd.vf(mode="simd"):
            for chunk in cbd.range((self.topk + 63) // 64, unroll=1):
                count = self.topk - chunk * 64
                mask32 = reg.update_mask(count, elem_bits=32)[0]
                mask16 = reg.mask_and(reg.update_mask(count, elem_bits=16)[0], reg.update_mask(64, elem_bits=16)[0],
                                      exec_mask=reg.update_mask(64, elem_bits=16)[0])
                positions = reg.vunpack(reg.vload(self.workspace.tmp_idx, chunk * 64), cbd.dtypes.uint32, part="lower")
                indices = reg.vgather(ld_indices, reg.vreinterpret(positions, cbd.dtypes.uint32), mask=mask32)
                positions16 = reg.vload(self.workspace.tmp_idx, chunk * 64)
                keys = reg.vgather(current_trunk, positions16, mask=mask16)
                value_bits = reg.vgather(ld_bits, positions16, mask=mask16)
                reg.vlts(reg.varange(chunk * 64, cbd.dtypes.uint32), output_valid_count, mask=mask32)
                reg.vlts(reg.varange(chunk * 64, cbd.dtypes.uint16), output_valid_count, mask=mask16)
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
        if emit_gm != 0:
            cbd.mem_copy(gm_sparse_indices,
                         cbd.from_tensor(self.output_idx_stage.next_read(), layout=cbd.make_layout((1, self.topk))))
            cbd.mem_copy(gm_selected_value_bits, cbd.from_tensor(self.output_value_bits_stage.next_read(),
                         layout=cbd.make_layout((1, self.topk))))

    @cbd.jit
    def _emit_ld_indices(self, current_trunk, ld_indices, output_offset, gm_sparse_indices, emit_gm=1):
        output_idx_stage = self.output_idx_stage.next_write()
        with cbd.vf(mode="simd"):
            for chunk in cbd.range((self.topk + 63) // 64, unroll=1):
                count = self.topk - chunk * 64
                mask32 = reg.update_mask(count, elem_bits=32)[0]
                mask16 = reg.mask_and(reg.update_mask(count, elem_bits=16)[0], reg.update_mask(64, elem_bits=16)[0],
                                      exec_mask=reg.update_mask(64, elem_bits=16)[0])
                positions16 = reg.vload(self.workspace.tmp_idx, chunk * 64)
                positions32 = reg.vunpack(positions16, cbd.dtypes.uint32, part="lower")
                indices = reg.vgather(ld_indices, positions32, mask=mask32)
                keys = reg.vgather(current_trunk, positions16, mask=mask16)
                valid16 = reg.vselect(reg.vdups(1, cbd.dtypes.uint16, mask=mask16),
                                      reg.vdups(0, cbd.dtypes.uint16, mask=mask16),
                                      cond_mask=reg.vges(keys, 1, mask=mask16))
                valid32 = reg.vunpack(valid16, cbd.dtypes.uint32, part="lower")
                indices = reg.vselect(reg.vadds(indices, output_offset, mask=mask32),
                                      reg.vdups(-1, cbd.dtypes.int32, mask=mask32),
                                      cond_mask=reg.veqs(valid32, 1, mask=mask32))
                reg.vstore(output_idx_stage, chunk * 64, indices, mask32)
            reg.vmem_bar("vst_vld")
        if emit_gm != 0:
            cbd.mem_copy(gm_sparse_indices,
                         cbd.from_tensor(self.output_idx_stage.next_read(), layout=cbd.make_layout((1, self.topk))))

    def _init_ld_buffers(self, splits):
        self.ld_length = int(splits) * self.topk_capacity
        if self.dynamic_rank:
            self.ld_length = min(STREAM_TOPK_TRUNK_LEN, self.ld_length)
        storage_length = ceil_div(self.ld_length, 128) * 128
        self.ld_indices = _ub_ring_buffer(self.ub_pool, cbd.MemLoc.UB, (1, storage_length), cbd.dtypes.int32, depth=1)
        self.ld_bits = _ub_ring_buffer(self.ub_pool, cbd.MemLoc.UB, (1, storage_length), cbd.dtypes.uint16, depth=1)

    @cbd.jit
    def _select_from_prefix_hist_vf(
        self, sort_key, valid_len, tmp_idx, histogram_low_reg, histogram_high_reg, threshold_out=None):
        full16 = reg.update_mask(128, elem_bits=16)[0]
        reg.update_mask(1, elem_bits=16)[0]
        bottom_k = valid_len - self.topk + 1
        all_ones = reg.vdups(UINT16_ALL_BITS, cbd.dtypes.uint16, mask=full16)
        hist0 = histogram_low_reg
        hist1 = histogram_high_reg
        candidate0 = reg.vselect(
            reg.varange(0, cbd.dtypes.uint16), all_ones, cond_mask=reg.vges(hist0, bottom_k, mask=full16))
        candidate1 = reg.vselect(
            reg.varange(128, cbd.dtypes.uint16), all_ones, cond_mask=reg.vges(hist1, bottom_k, mask=full16))
        high_target = reg.vreduce_min(reg.vmin(candidate0, candidate1, mask=full16), mask=full16)
        full16 = reg.update_mask(128, elem_bits=16)[0]
        reg.update_mask(1, elem_bits=16)[0]
        zero16 = reg.vdups(0, cbd.dtypes.uint16, mask=full16)
        one16 = reg.vdups(1, cbd.dtypes.uint16, mask=full16)
        bottom_k = valid_len - self.topk + 1
        high_target = reg.vdup(high_target, mask=full16)
        high_target8 = reg.vreinterpret_lanes(
            reg.vbitwise_or(high_target, reg.vshl(high_target, 8, mask=full16), mask=full16), cbd.dtypes.uint8)
        prev = reg.vsub(high_target, one16, mask=full16)
        is_zero = reg.veqs(high_target, 0, mask=full16)
        prev = reg.vselect(zero16, prev, cond_mask=is_zero)
        prev_lane = reg.vbitwise_and(prev, reg.vdups(127, cbd.dtypes.uint16, mask=full16), mask=full16)
        prev0 = reg.vgather_reg(histogram_low_reg, prev_lane)
        prev1 = reg.vgather_reg(histogram_high_reg, prev_lane)
        prev_count = reg.vselect(prev0, prev1, cond_mask=reg.vlts(prev, 128, mask=full16))
        prev_count = reg.vselect(zero16, prev_count, cond_mask=is_zero)
        next_k = reg.vsub(reg.vdups(bottom_k, cbd.dtypes.uint16, mask=full16), prev_count, mask=full16)
        next_k_register = reg.vdup(next_k, mask=full16)
        l0c0 = reg.vdups(0, cbd.dtypes.uint16, mask=full16)
        l1c0 = reg.vdups(0, cbd.dtypes.uint16, mask=full16)
        l0c1 = reg.vdups(0, cbd.dtypes.uint16, mask=full16)
        l1c1 = reg.vdups(0, cbd.dtypes.uint16, mask=full16)
        l0c2 = reg.vdups(0, cbd.dtypes.uint16, mask=full16)
        l1c2 = reg.vdups(0, cbd.dtypes.uint16, mask=full16)
        l0c3 = reg.vdups(0, cbd.dtypes.uint16, mask=full16)
        l1c3 = reg.vdups(0, cbd.dtypes.uint16, mask=full16)
        full8 = reg.update_mask(256, elem_bits=8)[0]
        for block in cbd.range(valid_len // 1024, unroll=1):
            low, high = reg.vload_deinterleave(sort_key, block * 1024 + 0, width="b8")
            eq_high = reg.veq(high, high_target8, mask=full8)
            l0c0 = reg.vhistogram_accumulate(l0c0, low, mask=eq_high, bin=0)
            l1c0 = reg.vhistogram_accumulate(l1c0, low, mask=eq_high, bin=1)
            low, high = reg.vload_deinterleave(sort_key, block * 1024 + 256, width="b8")
            eq_high = reg.veq(high, high_target8, mask=full8)
            l0c1 = reg.vhistogram_accumulate(l0c1, low, mask=eq_high, bin=0)
            l1c1 = reg.vhistogram_accumulate(l1c1, low, mask=eq_high, bin=1)
            low, high = reg.vload_deinterleave(sort_key, block * 1024 + 512, width="b8")
            eq_high = reg.veq(high, high_target8, mask=full8)
            l0c2 = reg.vhistogram_accumulate(l0c2, low, mask=eq_high, bin=0)
            l1c2 = reg.vhistogram_accumulate(l1c2, low, mask=eq_high, bin=1)
            low, high = reg.vload_deinterleave(sort_key, block * 1024 + 768, width="b8")
            eq_high = reg.veq(high, high_target8, mask=full8)
            l0c3 = reg.vhistogram_accumulate(l0c3, low, mask=eq_high, bin=0)
            l1c3 = reg.vhistogram_accumulate(l1c3, low, mask=eq_high, bin=1)
        for chunk in cbd.range(valid_len // 1024 * 4, (valid_len + 255) // 256, unroll=1):
            mask8 = reg.update_mask(valid_len - chunk * 256, elem_bits=8)[0]
            low, high = reg.vload_deinterleave(sort_key, chunk * 256, width="b8")
            eq_high = reg.veq(high, high_target8, mask=mask8)
            l0c0 = reg.vhistogram_accumulate(l0c0, low, mask=eq_high, bin=0)
            l1c0 = reg.vhistogram_accumulate(l1c0, low, mask=eq_high, bin=1)
        l0 = reg.vadd(l0c0, l0c1, mask=full16)
        l0 = reg.vadd(l0, l0c2, mask=full16)
        l0 = reg.vadd(l0, l0c3, mask=full16)
        l1 = reg.vadd(l1c0, l1c1, mask=full16)
        l1 = reg.vadd(l1, l1c2, mask=full16)
        l1 = reg.vadd(l1, l1c3, mask=full16)
        full16 = reg.update_mask(128, elem_bits=16)[0]
        reg.update_mask(1, elem_bits=16)[0]
        next_k = next_k_register
        all_ones = reg.vdups(UINT16_ALL_BITS, cbd.dtypes.uint16, mask=full16)
        hist0 = l0
        hist1 = l1
        candidate0 = reg.vselect(
            reg.varange(0, cbd.dtypes.uint16), all_ones, cond_mask=reg.vge(hist0, next_k, mask=full16))
        candidate1 = reg.vselect(
            reg.varange(128, cbd.dtypes.uint16), all_ones, cond_mask=reg.vge(hist1, next_k, mask=full16))
        low_target = reg.vreduce_min(reg.vmin(candidate0, candidate1, mask=full16), mask=full16)
        full16 = reg.update_mask(128, elem_bits=16)[0]
        low_target = reg.vdup(low_target, mask=full16)
        kth = reg.vbitwise_or(reg.vshl(high_target, 8, mask=full16), low_target, mask=full16)
        if cbd.const_expr(threshold_out is not None):
            reg.vstore(threshold_out, 0, kth, reg.update_mask(1, elem_bits=16)[0])
        self._collect_threshold_indices_vf(sort_key, valid_len, tmp_idx, kth)
        reg.vmem_bar("vst_vld")

    @cbd.jit
    def _scan_high_histogram_vf(self, sort_key, valid_len):
        full16 = reg.update_mask(128, elem_bits=16)[0]
        h0c0 = reg.vdups(0, cbd.dtypes.uint16, mask=full16)
        h1c0 = reg.vdups(0, cbd.dtypes.uint16, mask=full16)
        h0c1 = reg.vdups(0, cbd.dtypes.uint16, mask=full16)
        h1c1 = reg.vdups(0, cbd.dtypes.uint16, mask=full16)
        h0c2 = reg.vdups(0, cbd.dtypes.uint16, mask=full16)
        h1c2 = reg.vdups(0, cbd.dtypes.uint16, mask=full16)
        h0c3 = reg.vdups(0, cbd.dtypes.uint16, mask=full16)
        h1c3 = reg.vdups(0, cbd.dtypes.uint16, mask=full16)
        full8 = reg.update_mask(256, elem_bits=8)[0]
        for block in cbd.range(valid_len // 1024, unroll=1):
            low, high = reg.vload_deinterleave(sort_key, block * 1024 + 0, width="b8")
            h0c0 = reg.vhistogram_accumulate(h0c0, high, mask=full8, bin=0)
            h1c0 = reg.vhistogram_accumulate(h1c0, high, mask=full8, bin=1)
            low, high = reg.vload_deinterleave(sort_key, block * 1024 + 256, width="b8")
            h0c1 = reg.vhistogram_accumulate(h0c1, high, mask=full8, bin=0)
            h1c1 = reg.vhistogram_accumulate(h1c1, high, mask=full8, bin=1)
            low, high = reg.vload_deinterleave(sort_key, block * 1024 + 512, width="b8")
            h0c2 = reg.vhistogram_accumulate(h0c2, high, mask=full8, bin=0)
            h1c2 = reg.vhistogram_accumulate(h1c2, high, mask=full8, bin=1)
            low, high = reg.vload_deinterleave(sort_key, block * 1024 + 768, width="b8")
            h0c3 = reg.vhistogram_accumulate(h0c3, high, mask=full8, bin=0)
            h1c3 = reg.vhistogram_accumulate(h1c3, high, mask=full8, bin=1)
        for chunk in cbd.range(valid_len // 1024 * 4, (valid_len + 255) // 256, unroll=1):
            mask8 = reg.update_mask(valid_len - chunk * 256, elem_bits=8)[0]
            low, high = reg.vload_deinterleave(sort_key, chunk * 256, width="b8")
            h0c0 = reg.vhistogram_accumulate(h0c0, high, mask=mask8, bin=0)
            h1c0 = reg.vhistogram_accumulate(h1c0, high, mask=mask8, bin=1)
        histogram_low_reg = reg.vadd(h0c0, h0c1, mask=full16)
        histogram_low_reg = reg.vadd(histogram_low_reg, h0c2, mask=full16)
        histogram_low_reg = reg.vadd(histogram_low_reg, h0c3, mask=full16)
        histogram_high_reg = reg.vadd(h1c0, h1c1, mask=full16)
        histogram_high_reg = reg.vadd(histogram_high_reg, h1c2, mask=full16)
        histogram_high_reg = reg.vadd(histogram_high_reg, h1c3, mask=full16)
        return (histogram_low_reg, histogram_high_reg)

    @cbd.jit
    def _build_merge(self, current_trunk, history_key, merge_key, current_len, current_len_pad, history_prefix=None):
        """Assemble a trunk, optionally preceded by its retained TopK."""
        if history_prefix is None:
            history_prefix = self.topk_pad
        with cbd.vf(mode="simd"):
            mask16 = reg.update_mask(128, elem_bits=16)[0]
            for chunk in cbd.range((history_prefix + 127) // 128, unroll=1):
                offset = chunk * 128
                reg.vstore(merge_key, offset, reg.vload(history_key, offset), mask16)
            current_chunk_count = (current_len + 127) // 128
            zero = reg.vdups(0, cbd.dtypes.uint16, mask=mask16)
            for chunk in cbd.range(current_chunk_count, unroll=1):
                source_offset = chunk * 128
                count = current_len - source_offset
                current_mask = reg.update_mask(count, elem_bits=16)[0]
                selected = reg.vselect(reg.vload(current_trunk, source_offset), zero, cond_mask=current_mask)
                reg.vstore(merge_key, history_prefix + source_offset, selected, mask16)
            for chunk in cbd.range(current_chunk_count, (current_len_pad + 127) // 128, unroll=1):
                reg.vstore(merge_key, history_prefix + chunk * 128, zero, mask16)
            reg.vmem_bar("vst_vld")

    @cbd.jit
    def _load_merge(self, gm_keys, history, merge, source_offset, history_prefix, length):
        copied = ((length + 127) // 128) * 128
        if not self.pipelined:
            merge_slot = merge.next_write()
            cbd.mem_copy(cbd.from_tensor(merge_slot[0:, history_prefix:], layout=cbd.make_layout((1, copied))),
                         gm_keys[0:1, source_offset:source_offset + copied])
            with cbd.vf(mode="simd"):
                mask = reg.update_mask(128, elem_bits=16)[0]
                for chunk in cbd.range(history_prefix // 128, unroll=1):
                    reg.vstore(merge_slot, chunk * 128, reg.vload(history, chunk * 128), mask)
                reg.vmem_bar("vst_vld")
        elif history_prefix == 0:
            # Common case: no retained history -> load the trunk straight into
            # the double-buffered merge RingBuffer (async, no extra V copy).
            cbd.mem_copy(cbd.from_tensor(merge.next_write(), layout=cbd.make_layout((1, copied))),
                         gm_keys[0:1, source_offset:source_offset + copied])
        else:
            cbd.mem_copy(
                cbd.from_tensor(self.workspace.current_trunk.next_write(), layout=cbd.make_layout((1, copied))),
                gm_keys[0:1, source_offset:source_offset + copied])
            self._build_merge(self.workspace.current_trunk.next_read(), history, merge.next_write(), length, copied,
                              history_prefix)

    @cbd.jit
    def _find_indices(self, sort_key, valid_len, tmp_idx, histogram, high_target_carrier, threshold_out=None):
        with cbd.vf(mode="simd"):
            self._find_indices_vf(sort_key, valid_len, tmp_idx, histogram, high_target_carrier, threshold_out)

    @cbd.jit
    def _find_indices_vf(self, sort_key, valid_len, tmp_idx, histogram, high_target_carrier, threshold_out=None):
        histogram_low_reg, histogram_high_reg = self._scan_high_histogram_vf(sort_key, valid_len)
        self._select_from_prefix_hist_vf(
            sort_key, valid_len, tmp_idx, histogram_low_reg, histogram_high_reg, threshold_out)

    @cbd.jit
    def _find_indices_dispatch(
        self, sort_key, valid_len, tmp_idx, histogram, high_target_carrier, cached_hist, hist_row):
        if cached_hist:
            self._find_indices_dispatch_cached(sort_key, valid_len, tmp_idx, histogram, high_target_carrier, hist_row)
        else:
            self._find_indices_dispatch_scanned(sort_key, valid_len, tmp_idx, histogram, high_target_carrier, hist_row)

    @cbd.jit
    def _find_indices_dispatch_cached(self, sort_key, valid_len, tmp_idx, histogram, high_target_carrier, hist_row):
        with cbd.vf(mode="simd"):
            full16 = reg.update_mask(128, elem_bits=16)[0]
            histogram_low_reg = reg.vdups(0, cbd.dtypes.uint16, mask=full16)
            histogram_high_reg = reg.vdups(0, cbd.dtypes.uint16, mask=full16)
            histogram_low_reg = reg.vadd(
                reg.vload(self.hist_slot0, hist_row * 512), reg.vload(self.hist_slot1, hist_row * 512), mask=full16)
            histogram_high_reg = reg.vadd(reg.vload(self.hist_slot0, hist_row * 512 + 256),
                                          reg.vload(self.hist_slot1, hist_row * 512 + 256), mask=full16)

            self._select_from_prefix_hist_vf(sort_key, valid_len, tmp_idx, histogram_low_reg, histogram_high_reg)

    @cbd.jit
    def _find_indices_dispatch_scanned(self, sort_key, valid_len, tmp_idx, histogram, high_target_carrier, hist_row):
        with cbd.vf(mode="simd"):
            histogram_low_reg, histogram_high_reg = self._scan_high_histogram_vf(sort_key, valid_len)

            self._select_from_prefix_hist_vf(sort_key, valid_len, tmp_idx, histogram_low_reg, histogram_high_reg)

    @cbd.jit
    def _select_pass(self, sort_key, valid_len, history_prefix, current_global_base, tmp_idx, histogram,
                     high_target_carrier, history_idx_in, history_idx_out, next_history_key):
        """Run one ASC radix pass over one trunk or history+trunk."""
        self._find_indices(sort_key, valid_len, tmp_idx, histogram, high_target_carrier)

        with cbd.vf(mode="simd"):
            # ASC FindValueOutputVFImpl keeps the compacted positions as
            # uint16 and gathers 128 values per iteration.  Do not reuse the
            # uint16->uint32 unpack used by FindRealIndexVFImpl below: that
            # unpack exposes only 64 lanes and breaks value/index pairing
            # once history is merged with another trunk.
            for chunk in cbd.range((self.topk + 127) // 128, unroll=1):
                count = self.topk - chunk * 128
                mask16 = reg.update_mask(count, elem_bits=16)[0]
                pos16 = reg.vload(tmp_idx, chunk * 128)
                selected_key = reg.vgather(sort_key, pos16, mask=mask16)
                reg.vstore(next_history_key, chunk * 128, selected_key, mask16)

            # ASC FindRealIndexVFImpl loads the same compacted positions with
            # DIST_UNPACK_B16, yielding 64 uint32 lanes for history/current
            # index mapping.  Keep this separate from the value gather above.
            reg.update_mask(64, elem_bits=32)[0]
            for chunk in cbd.range((self.topk + 63) // 64, unroll=1):
                count = self.topk - chunk * 64
                mask32 = reg.update_mask(count, elem_bits=32)[0]
                pos16 = reg.vload(tmp_idx, chunk * 64)
                pos32 = reg.vunpack(pos16, cbd.dtypes.uint32, part="lower")
                is_current = reg.vges(pos32, history_prefix, mask=mask32)
                is_history = reg.vlts(pos32, history_prefix, mask=mask32)
                old_idx = reg.vgather(history_idx_in, pos32, mask=is_history)
                current_idx = reg.vadds(
                    reg.vreinterpret(pos32, cbd.dtypes.int32), current_global_base - history_prefix, mask=mask32)
                global_idx = reg.vselect(current_idx, old_idx, cond_mask=is_current)
                reg.vstore(history_idx_out, chunk * 64, global_idx, mask32)
            reg.vmem_bar("vst_vld")

    @cbd.jit
    def store_empty_indices(self, gm_indices: cbd.Tensor):
        """Fill the entire public index row with the invalid index."""
        idx_write = self.output_idx_stage.next_write()
        with cbd.vf(mode="simd"):
            for chunk in cbd.range((self.topk + 63) // 64, unroll=1):
                mask32 = reg.update_mask(self.topk - chunk * 64, elem_bits=32)[0]
                reg.vstore(idx_write, chunk * 64, reg.vdups(-1, cbd.dtypes.int32, mask=mask32), mask32)
            reg.vmem_bar("vst_vld")
        cbd.mem_copy(gm_indices,
                     cbd.from_tensor(self.output_idx_stage.next_read(), layout=cbd.make_layout((1, self.topk))))

    @cbd.jit
    def store_empty_row(self, gm_sparse_indices: cbd.Tensor, gm_selected_value_bits: cbd.Tensor):
        """Store the public empty-TopK representation without scanning GM."""
        idx_write = self.output_idx_stage.next_write()
        val_write = self.output_value_bits_stage.next_write()
        with cbd.vf(mode="simd"):
            for chunk in cbd.range((self.topk + 63) // 64, unroll=1):
                count = self.topk - chunk * 64
                mask32 = reg.update_mask(count, elem_bits=32)[0]
                mask16 = reg.mask_and(reg.update_mask(count, elem_bits=16)[0], reg.update_mask(64, elem_bits=16)[0],
                                      exec_mask=reg.update_mask(64, elem_bits=16)[0])
                reg.vstore(idx_write, chunk * 64, reg.vdups(-1, cbd.dtypes.int32, mask=mask32), mask32)
                reg.vstore(val_write, chunk * 64, reg.vdups(BF16_NEG_INF_BITS, cbd.dtypes.uint16, mask=mask16), mask16)
            reg.vmem_bar("vst_vld")
        cbd.mem_copy(gm_sparse_indices,
                     cbd.from_tensor(self.output_idx_stage.next_read(), layout=cbd.make_layout((1, self.topk))))

        cbd.mem_copy(gm_selected_value_bits,
                     cbd.from_tensor(self.output_value_bits_stage.next_read(), layout=cbd.make_layout((1, self.topk))))

    @cbd.jit
    def _store_index_prefix(self, gm_indices, valid_count, index_base):
        out = self.output_idx_stage.next_write()
        with cbd.vf(mode="simd"):
            for chunk in cbd.range((self.topk + 63) // 64, unroll=1):
                mask = reg.update_mask(self.topk - chunk * 64, elem_bits=32)[0]
                rank = reg.varange(chunk * 64, cbd.dtypes.int32)
                valid = reg.vlts(rank, valid_count, mask=mask)
                indices = reg.vadds(rank, index_base, mask=mask)
                reg.vstore(out, chunk * 64,
                           reg.vselect(indices, reg.vdups(-1, cbd.dtypes.int32, mask=mask), cond_mask=valid), mask)
            reg.vmem_bar("vst_vld")
        cbd.mem_copy(gm_indices,
                     cbd.from_tensor(self.output_idx_stage.next_read(), layout=cbd.make_layout((1, self.topk))))

    @cbd.jit
    def select_candidate_row(
        self, gm_sort_key, total_tokens, valid_count, gm_indices, gm_values, index_base, need_values):
        if need_values == 0 and valid_count <= self.topk:
            self._store_index_prefix(gm_indices, valid_count, index_base)
        else:
            self.select_row(gm_sort_key, total_tokens, valid_count, gm_indices, gm_values, index_base, need_values)

    @cbd.jit
    def _emit_visible_prefix(self, gm_keys, count, output_indices, output_bits, index_base, need_values):
        """Every visible token is selected. Copy its value directly for LD or value output."""
        output = self.output_idx_stage.next_write()
        if need_values:
            values = self.output_value_bits_stage.next_write()
            if count > 0:
                cbd.mem_copy(values[0:1, 0:count], gm_keys[0:1, 0:count])
            with cbd.vf(mode="simd"):
                for chunk in cbd.range((self.topk + 127) // 128, unroll=1):
                    mask = reg.update_mask(self.topk - chunk * 128, elem_bits=16)[0]
                    valid = reg.vlts(reg.varange(chunk * 128, cbd.dtypes.uint16), count, mask=mask)
                    keys = reg.vload(values, chunk * 128)
                    bits = _decode_bf16_sort_key(keys, mask)
                    reg.vstore(values, chunk * 128, reg.vselect(bits,
                               reg.vdups(BF16_NEG_INF_BITS, cbd.dtypes.uint16, mask=mask), cond_mask=valid), mask)
                reg.vmem_bar("vst_vld")
            cbd.mem_copy(output_bits, cbd.from_tensor(self.output_value_bits_stage.next_read(),
                         layout=cbd.make_layout((1, self.topk))))
        with cbd.vf(mode="simd"):
            for chunk in cbd.range((self.topk + 63) // 64, unroll=1):
                mask = reg.update_mask(self.topk - chunk * 64, elem_bits=32)[0]
                rank = reg.varange(chunk * 64, cbd.dtypes.int32)
                reg.vstore(output, chunk * 64, reg.vselect(reg.vadds(rank, index_base, mask=mask),
                           reg.vdups(-1, cbd.dtypes.int32, mask=mask), cond_mask=reg.vlts(rank, count, mask=mask)),
                           mask)
            reg.vmem_bar("vst_vld")
        cbd.mem_copy(output_indices,
                     cbd.from_tensor(self.output_idx_stage.next_read(), layout=cbd.make_layout((1, self.topk))))

    @cbd.jit
    def select_row(self, gm_sort_key: cbd.Tensor, total_tokens, output_valid_count, gm_sparse_indices: cbd.Tensor,
                   gm_selected_value_bits: cbd.Tensor, index_base, need_values=1, cached_hist=0, hist_row=0):
        if output_valid_count <= self.topk:
            self._emit_visible_prefix(gm_sort_key, output_valid_count, gm_sparse_indices, gm_selected_value_bits,
                                      index_base, need_values)
        elif need_values == 0 and total_tokens >= self.topk and total_tokens <= self.trunk_len:
            merge_key = self.workspace.merge_key
            self._load_merge(gm_sort_key, self.workspace.history_key, merge_key, cbd.dtypes.int64(0),
                             cbd.dtypes.int64(0), total_tokens)
            merge_read = merge_key.next_read()
            self._find_indices_dispatch(merge_read, total_tokens, self.workspace.tmp_idx, self.workspace.histogram,
                                        self.workspace.high_target_carrier, cached_hist, hist_row)
            out = self.output_idx_stage.next_write()
            tmp = self.workspace.tmp_idx
            with cbd.vf(mode="simd"):
                self._emit_indices_only_vf(tmp, out, output_valid_count, index_base)
                reg.vmem_bar("vst_vld")
            cbd.mem_copy(gm_sparse_indices,
                         cbd.from_tensor(self.output_idx_stage.next_read(), layout=cbd.make_layout((1, self.topk))))
        elif need_values != 0 and total_tokens >= self.topk and total_tokens <= self.trunk_len:
            self._select_row_single_trunk(gm_sort_key, total_tokens, output_valid_count, gm_sparse_indices,
                                          gm_selected_value_bits, index_base, cached_hist, hist_row)
        else:
            self._select_row_values(
                gm_sort_key, total_tokens, output_valid_count, gm_sparse_indices, gm_selected_value_bits, index_base)

    @cbd.jit
    def _select_row_single_trunk(self, gm_sort_key: cbd.Tensor, total_tokens, output_valid_count,
                                 gm_sparse_indices: cbd.Tensor, gm_selected_value_bits: cbd.Tensor, index_base,
                                 cached_hist=0, hist_row=0):
        """PV-C8 port: single-trunk fast path WITH values.

        When the entire input fits in one trunk (total_tokens <= 16384) and
        this is the first (and only) pass, history stays empty: skip its
        zero-init, skip the next_history_key/next_idx round-trip, and gather
        value bits directly from merge_key at the squeeze positions.
        Mathematically identical to _select_row_values for this case because
        history_prefix == 0 makes the position mapping an identity.
        """
        merge_key = self.workspace.merge_key
        tmp_idx = self.workspace.tmp_idx
        histogram = self.workspace.histogram
        high_target_carrier = self.workspace.high_target_carrier
        self._load_merge(gm_sort_key, self.workspace.history_key, merge_key, cbd.dtypes.int64(0), cbd.dtypes.int64(0),
                         total_tokens)
        merge_read = merge_key.next_read()
        self._find_indices_dispatch(
            merge_read, total_tokens, tmp_idx, histogram, high_target_carrier, cached_hist, hist_row)
        out_idx = self.output_idx_stage.next_write()
        out_val = self.output_value_bits_stage.next_write()
        self._emit_single_trunk(index_base, merge_read, out_idx, out_val, output_valid_count, tmp_idx)
        cbd.mem_copy(gm_sparse_indices,
                     cbd.from_tensor(self.output_idx_stage.next_read(), layout=cbd.make_layout((1, self.topk))))
        cbd.mem_copy(gm_selected_value_bits,
                     cbd.from_tensor(self.output_value_bits_stage.next_read(), layout=cbd.make_layout((1, self.topk))))

    @cbd.jit
    def _select_row_cached_ub(self, sort_key: cbd.Tensor, total_tokens, output_valid_count,
                              gm_sparse_indices: cbd.Tensor, gm_selected_value_bits: cbd.Tensor, index_base,
                              cached_hist=0, hist_row=0):
        """PV-C8 port: single-trunk fast path WITH values.

        When the entire input fits in one trunk (total_tokens <= 16384) and
        this is the first (and only) pass, history stays empty: skip its
        zero-init, skip the next_history_key/next_idx round-trip, and gather
        value bits directly from merge_key at the squeeze positions.
        Mathematically identical to _select_row_values for this case because
        history_prefix == 0 makes the position mapping an identity.
        """
        merge_key = sort_key
        tmp_idx = self.cache_tmp
        histogram = self.workspace.histogram
        high_target_carrier = self.workspace.high_target_carrier
        self._find_indices_dispatch(
            merge_key, total_tokens, tmp_idx, histogram, high_target_carrier, cached_hist, hist_row)
        out_idx = self.cache_output_idx_stage.next_write()
        out_val = self.cache_output_value_bits_stage.next_write()
        with cbd.vf(mode="simd"):
            for chunk in cbd.range((self.topk + 63) // 64, unroll=1):
                count = self.topk - chunk * 64
                mask32 = reg.update_mask(count, elem_bits=32)[0]
                mask16 = reg.update_mask(count, elem_bits=16)[0]
                pos16 = reg.vload(tmp_idx, chunk * 64)
                pos32 = reg.vunpack(pos16, cbd.dtypes.uint32, part="lower")
                keys = reg.vgather(merge_key, pos16, mask=mask16)
                indices, value_bits = self._ranked_output_vf(
                    keys, pos32, chunk, mask16, mask32, index_base, output_valid_count)
                reg.vstore(out_idx, chunk * 64, indices, mask32)
                reg.vstore(out_val, chunk * 64, value_bits, mask16)
            reg.vmem_bar("vst_vld")
        cbd.mem_copy(gm_sparse_indices, self.cache_output_idx_stage.next_read())
        cbd.mem_copy(gm_selected_value_bits, self.cache_output_value_bits_stage.next_read())

    @cbd.jit
    def _select_row_values(self, gm_sort_key: cbd.Tensor, total_tokens, output_valid_count,
                           gm_sparse_indices: cbd.Tensor, gm_selected_value_bits: cbd.Tensor, index_base):
        # Rank masks use uint16 lanes; clamp the count before narrowing.
        if output_valid_count > self.topk:
            output_valid_count = self.topk
        merge_key = self.workspace.merge_key
        tmp_idx = self.workspace.tmp_idx
        histogram = self.workspace.histogram
        high_target_carrier = self.workspace.high_target_carrier
        history_key_storage = cbd.from_tensor(self.workspace.history_key, layout=cbd.make_layout((2, self.topk_pad)))
        history_key = history_key_storage
        next_history_key = self.workspace.next_history_key
        history_idx_storage = cbd.from_tensor(self.workspace.history_idx, layout=cbd.make_layout((2, self.topk_pad)))
        history_idx = history_idx_storage
        next_idx = self.workspace.next_idx
        output_idx_stage = self.output_idx_stage.next_write()
        out_value_bits = self.output_value_bits_stage.next_write()

        # Finite signed BF16 scores have positive sortable keys; zero marks
        # invalid tokens and empty history slots.
        with cbd.vf(mode="simd"):
            init_mask16 = reg.update_mask(128, elem_bits=16)[0]
            init_mask32 = reg.update_mask(64, elem_bits=32)[0]
            zero16 = reg.vdups(0, cbd.dtypes.uint16, mask=init_mask16)
            zero32 = reg.vdups(0, cbd.dtypes.int32, mask=init_mask32)
            for chunk in cbd.range(ceil_div(self.topk_pad * 2, 128), unroll=1):
                reg.vstore(history_key, chunk * 128, zero16, init_mask16)
            for chunk in cbd.range(ceil_div(self.topk_pad * 2, 64), unroll=1):
                reg.vstore(history_idx, chunk * 64, zero32, init_mask32)
            reg.vmem_bar("vst_vld")

        full_trunk_count = total_tokens // self.trunk_len
        tail_len = total_tokens % self.trunk_len
        for pass_idx in cbd.range(full_trunk_count, unroll=1):
            parity = pass_idx % 2
            history_key = cbd.tile_slice(history_key_storage, (1, self.topk_pad), (parity, 0))
            next_history_key = cbd.tile_slice(history_key_storage, (1, self.topk_pad), (1 - parity, 0))
            history_idx = cbd.tile_slice(history_idx_storage, (1, self.topk_pad), (parity, 0))
            next_idx = cbd.tile_slice(history_idx_storage, (1, self.topk_pad), (1 - parity, 0))
            trunk_offset = pass_idx * self.trunk_len
            history_prefix = cbd.dtypes.int64((0 if pass_idx == 0 else self.topk_pad))
            self._load_merge(gm_sort_key, history_key, merge_key, trunk_offset, history_prefix, self.trunk_len)
            self._select_pass(merge_key.next_read(), history_prefix + self.trunk_len, history_prefix, trunk_offset,
                              tmp_idx, histogram, high_target_carrier, history_idx, next_idx, next_history_key)

        if tail_len > 0:
            parity = full_trunk_count % 2
            history_key = cbd.tile_slice(history_key_storage, (1, self.topk_pad), (parity, 0))
            next_history_key = cbd.tile_slice(history_key_storage, (1, self.topk_pad), (1 - parity, 0))
            history_idx = cbd.tile_slice(history_idx_storage, (1, self.topk_pad), (parity, 0))
            next_idx = cbd.tile_slice(history_idx_storage, (1, self.topk_pad), (1 - parity, 0))
            tail_offset = full_trunk_count * self.trunk_len
            history_prefix = cbd.dtypes.int64(self.topk_pad)
            if full_trunk_count == 0 and tail_len >= self.topk:
                history_prefix = cbd.dtypes.int64(0)
            self._load_merge(gm_sort_key, history_key, merge_key, tail_offset, history_prefix, tail_len)
            self._select_pass(merge_key.next_read(), history_prefix + tail_len, history_prefix, tail_offset, tmp_idx,
                              histogram, high_target_carrier, history_idx, next_idx, next_history_key)

        final_slot = (full_trunk_count + cbd.dtypes.int64((1 if tail_len > 0 else 0))) % 2
        final_idx = cbd.tile_slice(history_idx_storage, (1, self.topk_pad), (final_slot, 0))
        history_key = cbd.tile_slice(history_key_storage, (1, self.topk_pad), (final_slot, 0))
        self._emit_selected_values(
            final_idx, history_key, index_base, out_value_bits, output_idx_stage, output_valid_count)
        cbd.mem_copy(gm_sparse_indices,
                     cbd.from_tensor(self.output_idx_stage.next_read(), layout=cbd.make_layout((1, self.topk))))
        cbd.mem_copy(gm_selected_value_bits,
                     cbd.from_tensor(self.output_value_bits_stage.next_read(), layout=cbd.make_layout((1, self.topk))))

    @cbd.jit
    def _find_indices_dispatch_byte(self, sort_key, valid_len, tmp_idx, histogram, high_target_carrier, hist_row):
        with cbd.vf(mode="simd"):
            m = reg.update_mask(128, elem_bits=16)[0]
            h0 = reg.vadd(
                reg.vload(self.hist_slot0, hist_row * 512), reg.vload(self.hist_slot1, hist_row * 512), mask=m)
            h1 = reg.vadd(reg.vload(self.hist_slot0, hist_row * 512 + 256),
                          reg.vload(self.hist_slot1, hist_row * 512 + 256), mask=m)
            sentinel = reg.vdups(UINT16_ALL_BITS, cbd.dtypes.uint16, mask=m)
            c0 = reg.vselect(reg.varange(0, cbd.dtypes.uint16), sentinel,
                             cond_mask=reg.vges(h0, valid_len - self.topk + 1, mask=m))
            c1 = reg.vselect(reg.varange(128, cbd.dtypes.uint16), sentinel,
                             cond_mask=reg.vges(h1, valid_len - self.topk + 1, mask=m))
            high = reg.vdup(reg.vreduce_min(reg.vmin(c0, c1, mask=m), mask=m), mask=m)
            zero = reg.vdups(0, cbd.dtypes.uint16, mask=m)
            lane = reg.vbitwise_and(high, reg.vdups(127, cbd.dtypes.uint16, mask=m), mask=m)
            upto = reg.vselect(
                reg.vgather_reg(h0, lane), reg.vgather_reg(h1, lane), cond_mask=reg.vlts(high, 128, mask=m))
            prev = reg.vselect(zero, reg.vsub(high, reg.vdups(1, cbd.dtypes.uint16, mask=m), mask=m),
                               cond_mask=reg.veqs(high, 0, mask=m))
            lane = reg.vbitwise_and(prev, reg.vdups(127, cbd.dtypes.uint16, mask=m), mask=m)
            before = reg.vselect(
                reg.vgather_reg(h0, lane), reg.vgather_reg(h1, lane), cond_mask=reg.vlts(prev, 128, mask=m))
            before = reg.vselect(zero, before, cond_mask=reg.veqs(high, 0, mask=m))
            gt = reg.vsub(reg.vdups(valid_len, cbd.dtypes.uint16, mask=m), upto, mask=m)
            eq = reg.vsub(upto, before, mask=m)
            reg.vstore_first(high_target_carrier, 0,
                             reg.vreinterpret(reg.vunpack(gt, cbd.dtypes.uint32, part="lower"), cbd.dtypes.int32))
            reg.vstore_first(high_target_carrier, 1,
                             reg.vreinterpret(reg.vunpack(high, cbd.dtypes.uint32, part="lower"), cbd.dtypes.int32))
            reg.vstore_first(high_target_carrier, 2,
                             reg.vreinterpret(reg.vunpack(eq, cbd.dtypes.uint32, part="lower"), cbd.dtypes.int32))
            upper = reg.vgather_reg(h1, reg.vdups(126, cbd.dtypes.uint16, mask=m))
            overflow = reg.vsub(reg.vdups(valid_len, cbd.dtypes.uint16, mask=m), upper, mask=m)
            reg.vstore_first(
                high_target_carrier, 3,
                reg.vreinterpret(reg.vunpack(overflow, cbd.dtypes.uint32, part="lower"), cbd.dtypes.int32))
            reg.vstore_first(
                high_target_carrier, 31, reg.vdups(0, cbd.dtypes.int32, mask=reg.update_mask(1, elem_bits=32)[0]))
            reg.vmem_bar("vst_vld")
        gt = cbd.dtypes.int32(high_target_carrier[0])
        high = cbd.dtypes.int32(high_target_carrier[1])
        eq = cbd.dtypes.int32(high_target_carrier[2])
        cbd.dtypes.int32(high_target_carrier[32 + hist_row * 8])
        partial_bucket = high > 0 and high < 255
        enough_tokens = valid_len >= self.topk and gt < self.topk
        if partial_bucket and enough_tokens and gt + eq <= (tmp_idx.shape[0] // 256) * 128:
            self._byte_select(sort_key, valid_len, tmp_idx, high, gt + eq)
        else:
            with cbd.vf(mode="simd"):
                reg.vstore_first(high_target_carrier, 31,
                                 reg.vdups(1, cbd.dtypes.int32, mask=reg.update_mask(1, elem_bits=32)[0]))
                reg.vmem_bar("vst_vld")

    @cbd.jit
    def _byte_compact(self, sort_key, valid_len, output, kth):
        with cbd.vf(mode="simd"):
            cursor = reg.vsqueeze_and_storeunalign_init(output)
            for chunk in cbd.range((valid_len + 127) // 128):
                m = reg.update_mask(valid_len - chunk * 128, elem_bits=16)[0]
                idx = reg.varange(chunk * 128, cbd.dtypes.uint16)
                keys = reg.vload_unpack(sort_key, chunk * 128, unpack_mode="unpack2")
                reg.vsqueeze_and_storeunalign(output, 0, idx, cursor, mask=reg.vges(keys, kth, mask=m))
            reg.vsqueeze_and_storeunalign_finalize(output, 0, cursor)
            reg.vmem_bar("vst_vld")

    @cbd.jit
    def _byte_select(self, sort_key, valid_len, tmp_idx, kth, retained):
        candidates = cbd.from_tensor(
            tmp_idx, offset=(tmp_idx.shape[0] // 2) * 2, layout=cbd.make_layout((tmp_idx.shape[0] // 2,)))
        if retained == self.topk:
            self._byte_compact(sort_key, valid_len, tmp_idx, kth)
        else:
            self._byte_compact(sort_key, valid_len, candidates, kth)
            with cbd.vf(mode="simd"):
                cursor = reg.vsqueeze_and_storeunalign_init(tmp_idx)
                for chunk in cbd.range((retained + 127) // 128):
                    m = reg.update_mask(retained - chunk * 128, elem_bits=16)[0]
                    idx = reg.vload(candidates, chunk * 128)
                    keys = reg.vreinterpret_lanes(reg.vgather(sort_key, idx, mask=m), cbd.dtypes.uint16)
                    reg.vsqueeze_and_storeunalign(tmp_idx, 0, idx, cursor, mask=reg.vgts(keys, kth, mask=m))
                for chunk in cbd.range((retained + 127) // 128):
                    m = reg.update_mask(retained - chunk * 128, elem_bits=16)[0]
                    idx = reg.vload(candidates, chunk * 128)
                    keys = reg.vreinterpret_lanes(reg.vgather(sort_key, idx, mask=m), cbd.dtypes.uint16)
                    reg.vsqueeze_and_storeunalign(tmp_idx, 0, idx, cursor, mask=reg.veqs(keys, kth, mask=m))
                reg.vsqueeze_and_storeunalign_finalize(tmp_idx, 0, cursor)
                reg.vmem_bar("vst_vld")

    @cbd.jit
    def _select_row_byte(self, gm_keys, cached, overflow_cache, length, out_ids, out_bits, index_base, hist_row):
        if cbd.is_aiv():
            idx_write = self.cache_output_idx_stage.next_write()
            bits_write = self.cache_output_value_bits_stage.next_write()
            carrier = self.workspace.high_target_carrier
            failed = cbd.dtypes.int32(carrier[30])
            if failed == 0:
                self._find_indices_dispatch_byte(
                    cached, length, self.byte_tmp, self.workspace.histogram, carrier, hist_row)
                failed = cbd.dtypes.int32(carrier[31])
            if failed == 0:
                base = cbd.dtypes.int32(carrier[32 + hist_row * 8])
                with cbd.vf(mode="simd"):
                    all16 = reg.update_mask(128, elem_bits=16)[0]
                    offset = reg.vdups(0, cbd.dtypes.uint16, mask=all16)
                    for chunk in cbd.range(8):
                        m16 = reg.update_mask(64, elem_bits=16)[0]
                        m32 = reg.update_mask(64, elem_bits=32)[0]
                        idx = reg.vload(self.byte_tmp, chunk * 64)
                        code = reg.vreinterpret_lanes(reg.vgather(cached, idx, mask=m16), cbd.dtypes.uint16)
                        over = reg.veqs(code, 255, mask=m16)
                        prefix = reg.vunsqueeze(over, cbd.dtypes.uint16)
                        position = reg.vadd(prefix, offset, mask=m16)
                        exact = reg.vgather(overflow_cache, position, mask=over)
                        keys16 = reg.vselect(exact, reg.vadds(code, base, mask=m16), cond_mask=over)
                        number = reg.vselect(reg.vdups(1, cbd.dtypes.uint16, mask=m16),
                                             reg.vdups(0, cbd.dtypes.uint16, mask=m16), cond_mask=over)
                        offset = reg.vadd(
                            offset, reg.vdup(reg.vreduce_max(reg.vadd(prefix, number, mask=m16), mask=m16), mask=all16),
                            mask=all16)
                        values = _decode_bf16_sort_key(keys16, m16)
                        indices = reg.vreinterpret(reg.vunpack(idx, cbd.dtypes.uint32, part="lower"), cbd.dtypes.int32)
                        reg.vstore(idx_write, chunk * 64, reg.vadds(indices, index_base, mask=m32), m32)
                        reg.vstore(bits_write, chunk * 64, values, m16)
                    reg.vmem_bar("vst_vld")
            else:
                with cbd.vf(mode="simd"):
                    mask = reg.update_mask(1, elem_bits=32)[0]
                    reg.vstore_first(carrier, 30, reg.vdups(1, cbd.dtypes.int32, mask=mask))
                    reg.vmem_bar("vst_vld")
                copied = ((length + 127) // 128) * 128
                cbd.mem_copy(
                    cbd.from_tensor(
                    self.byte_fallback_keys, layout=cbd.make_layout((1, copied), stride=(BYTE_CACHE_TOKENS, 1))),
                    gm_keys[0:1, 0:copied])
                self._find_indices_dispatch_scanned(self.byte_fallback_keys, length, self.byte_fallback_tmp,
                                                    self.workspace.histogram, carrier, hist_row)
                with cbd.vf(mode="simd"):
                    for chunk in cbd.range(8):
                        m16 = reg.update_mask(64, elem_bits=16)[0]
                        m32 = reg.update_mask(64, elem_bits=32)[0]
                        idx = reg.vload(self.byte_fallback_tmp, chunk * 64)
                        keys16 = reg.vgather(self.byte_fallback_keys, idx, mask=m16)
                        values = _decode_bf16_sort_key(keys16, m16)
                        indices = reg.vreinterpret(reg.vunpack(idx, cbd.dtypes.uint32, part="lower"), cbd.dtypes.int32)
                        reg.vstore(idx_write, chunk * 64, reg.vadds(indices, index_base, mask=m32), m32)
                        reg.vstore(bits_write, chunk * 64, values, m16)
                    reg.vmem_bar("vst_vld")
            cbd.mem_copy(out_ids, self.cache_output_idx_stage.next_read())
            cbd.mem_copy(out_bits, self.cache_output_value_bits_stage.next_read())
            if hist_row == 2:
                cbd.vec_sync_all()

    @cbd.jit
    def _emit_single_trunk(self, index_base, merge_read, out_idx, out_val, output_valid_count, tmp_idx):
        with cbd.vf(mode="simd"):
            for chunk in cbd.range((self.topk + 63) // 64, unroll=1):
                count = self.topk - chunk * 64
                mask32 = reg.update_mask(count, elem_bits=32)[0]
                mask16 = reg.update_mask(count, elem_bits=16)[0]
                pos16 = reg.vload(tmp_idx, chunk * 64)
                pos32 = reg.vunpack(pos16, cbd.dtypes.uint32, part="lower")
                keys = reg.vgather(merge_read, pos16, mask=mask16)
                indices, value_bits = self._ranked_output_vf(
                    keys, pos32, chunk, mask16, mask32, index_base, output_valid_count)
                reg.vstore(out_idx, chunk * 64, indices, mask32)
                reg.vstore(out_val, chunk * 64, value_bits, mask16)
            reg.vmem_bar("vst_vld")

    @cbd.jit
    def _emit_selected_values(
        self, final_idx, history_key, index_base, out_value_bits, output_idx_stage, output_valid_count):
        with cbd.vf(mode="simd"):
            for chunk in cbd.range((self.topk + 63) // 64, unroll=1):
                count = self.topk - chunk * 64
                mask32 = reg.update_mask(count, elem_bits=32)[0]
                mask16 = reg.mask_and(reg.update_mask(count, elem_bits=16)[0], reg.update_mask(64, elem_bits=16)[0],
                                      exec_mask=reg.update_mask(64, elem_bits=16)[0])
                indices = reg.vadds(reg.vload(final_idx, chunk * 64), index_base, mask=mask32)
                keys = reg.vload(history_key, chunk * 64)
                value_bits = _decode_bf16_sort_key(keys, mask16)
                valid_rank32 = reg.vlts(reg.varange(chunk * 64, cbd.dtypes.uint32), output_valid_count, mask=mask32)
                valid_rank16 = reg.vlts(reg.varange(chunk * 64, cbd.dtypes.uint16), output_valid_count, mask=mask16)
                indices = reg.vselect(indices, reg.vdups(-1, cbd.dtypes.int32, mask=mask32), cond_mask=valid_rank32)
                value_bits = reg.vselect(
                    value_bits, reg.vdups(BF16_NEG_INF_BITS, cbd.dtypes.uint16, mask=mask16), cond_mask=valid_rank16)
                reg.vstore(output_idx_stage, chunk * 64, indices, mask32)
                reg.vstore(out_value_bits, chunk * 64, value_bits, mask16)
            reg.vmem_bar("vst_vld")


class LdTopKSelector(QliRawTopKSelector):
    def __init__(self, topk, workspace, splits, rank=None):
        self.ub_pool = workspace.ub_pool
        super().__init__(topk, workspace, rank=rank)
        self._init_ld_buffers(splits)

    @cbd.jit
    def merge_ld(self, partial_indices, partial_bits, gm_sparse_indices, gm_selected_value_bits, valid_length,
                 output_offset=0, preloaded=False, need_values=1, emit_gm=1):
        trunk_read, ld_idx_read, ld_bits_read = self._prepare_ld_merge(
            partial_indices, partial_bits, valid_length, preloaded)
        self.output_idx_stage.next_write()
        self.output_value_bits_stage.next_write()
        if need_values != 0:
            self._emit_ld_values(trunk_read, ld_idx_read, ld_bits_read, output_offset, gm_sparse_indices,
                                 gm_selected_value_bits, emit_gm)
        else:
            self._emit_ld_indices(trunk_read, ld_idx_read, output_offset, gm_sparse_indices, emit_gm)


# Split workers write disjoint K intervals of the same row into the existing score arena.
LD_FROM_WHOLE_ROW = 2
LD_FROM_BLOCK_SCORES = 3


# Token-only final selection can use the UB space normally reserved for LD indices.
WHOLE_TOKEN_TRUNK = 2 * STREAM_TOPK_TRUNK_LEN
# Candidate scores use one entry per eight K tokens.
WHOLE_CANDIDATE_TRUNK = 32768


@cbd.jit
def _whole_score_limit(score_block: cbd.Constexpr):
    if cbd.const_expr(score_block == 1):
        return WHOLE_TOKEN_TRUNK
    return WHOLE_CANDIDATE_TRUNK * score_block


@cbd.jit
def _whole_score_layout(total_q, workspace_rows, work_rows: cbd.Constexpr, tokens, metadata, return_values,
                        output_offset_address, enabled: cbd.Constexpr, score_block: cbd.Constexpr,
                        packed_k: cbd.Constexpr):
    if cbd.const_expr(enabled):
        # Each group has its own row interval, including padding for the two-row DMA.
        return (metadata[LD_RECORD_START, 0] != 0 and 2 * total_q + work_rows <= workspace_rows and (packed_k
                or tokens <= _whole_score_limit(score_block)) and return_values == 0 and output_offset_address == 0)
    return False


class WholeRowTopK:
    """Select indices from one contiguous, bounded row after the K workers finish."""

    _collect_threshold_indices_vf = QliRawTopKSelector._collect_threshold_indices_vf
    _emit_indices_only_vf = QliRawTopKSelector._emit_indices_only_vf
    _select_from_prefix_hist_vf = QliRawTopKSelector._select_from_prefix_hist_vf
    _scan_high_histogram_vf = QliRawTopKSelector._scan_high_histogram_vf
    _store_index_prefix = QliRawTopKSelector._store_index_prefix

    def __init__(self, topk, trunk_len, rank=None):
        self.topk = topk if rank is None else rank
        pool = _UbPool()
        self.scores = _ub_ring_buffer(pool, cbd.MemLoc.UB, (1, trunk_len), cbd.dtypes.uint16)
        self.positions = _ub_buffer(pool, cbd.MemLoc.UB, (trunk_len,), cbd.dtypes.uint16)
        self.output_idx_stage = _ub_ring_buffer(pool, cbd.MemLoc.UB, (1, topk), cbd.dtypes.int32)

    @cbd.jit
    def _select(self, scores, visible, output):
        if visible <= self.topk:
            self._store_index_prefix(output, visible, cbd.dtypes.int32(0))
        else:
            padded = (visible + 127) // 128 * 128
            cbd.mem_copy(self.scores.next_write()[0:1, :padded], scores[0:1, :padded])
            values = self.scores.next_read()
            out = self.output_idx_stage.next_write()
            with cbd.vf(mode="simd"):
                h0, h1 = self._scan_high_histogram_vf(values, visible)
                self._select_from_prefix_hist_vf(values, visible, self.positions, h0, h1)
                reg.vmem_bar("vst_vld")
                self._emit_indices_only_vf(self.positions, out, visible, cbd.dtypes.int32(0))
                reg.vmem_bar("vst_vld")
            cbd.mem_copy(output,
                         cbd.from_tensor(self.output_idx_stage.next_read(), layout=cbd.make_layout((1, self.topk))))

    @cbd.jit
    def __call__(self, scores, output, bits, metadata, rows: _MergeRows, seq: _QliSequences, used_k, mask_mode, ratio,
                 block_size: cbd.Constexpr):
        fd = cbd.dtypes.int64(LD_RECORD_START + cbd.get_block_idx() * 2 + cbd.get_subblock_id())
        if metadata[fd, 0] != 0:
            group_row = cbd.dtypes.int64(metadata[fd, 2])
            marker = metadata[METADATA_ROWS - 1, METADATA_FIELDS - 1]
            if marker >= 0:
                width = cbd.dtypes.int64(rows.query_tile_rows)
                if marker > 0:
                    width = cbd.dtypes.int64(marker)
                group_row = group_row * width
            batch = cbd.dtypes.int64(metadata[fd, 1])
            q_base = cbd.dtypes.int64(0)
            used_q = cbd.dtypes.int64(rows.rows)
            if rows.has_cu:
                q_base = cbd.dtypes.int64(rows.cu_seqlens_q[batch])
                used_q = cbd.dtypes.int64(rows.cu_seqlens_q[batch + 1]) - q_base
            if seq.seqused_q.shape[0] > 0:
                used_q = cbd.dtypes.int64(seq.seqused_q[batch])
            residual = cbd.dtypes.int64(0)
            if mask_mode == 3 and ratio != 1:
                residual = cbd.dtypes.int64(seq.cmp_residual_k[batch])
            first = cbd.dtypes.int64(metadata[fd, 5])
            for row in cbd.range(first, first + cbd.dtypes.int64(metadata[fd, 6]), unroll=1):
                visible_tokens = used_k
                if mask_mode == 3:
                    causal_end = (used_k * ratio + residual - used_q + group_row + row + 1) // ratio
                    visible_tokens = max(cbd.dtypes.int64(0), min(used_k, causal_end))
                visible = (visible_tokens + block_size - 1) // block_size
                score_row = 2 * (q_base + group_row) + row
                dst = q_base + group_row + row
                self._select(scores[score_row:, 0:], visible, output[dst:dst + 1, : self.topk])


class LdMergeStage:
    def __init__(self, topk, splits, rank=None):
        # The merge can stage several token shards in the same UB trunk.
        splits = max(splits, min(MAX_CUBE_WORKERS, 8192 // topk))
        self.topk = topk if rank is None else rank
        self.topk_capacity = topk
        self.dynamic_rank = rank is not None
        self.splits = splits
        self.length = topk * splits
        if self.dynamic_rank:
            self.length = min(STREAM_TOPK_TRUNK_LEN, self.length)
        self._initialize_selector(splits)

    def _initialize_selector(self, splits):
        topk = self.topk_capacity
        rank = self.topk if self.dynamic_rank else None
        self.workspace = QliRawTopKWorkspace(self.length, topk, merge_only=True)
        self.selector = LdTopKSelector(topk, self.workspace, splits, rank=rank)

    @cbd.jit
    def __call__(self, buffers: _MergeBuffers, rows_config: _MergeRows, options: _MergeOptions):
        partial_indices, partial_bits, indices, bits, metadata = buffers
        rows, cu_seqlens_q, query_tile_rows, workspace_stride, has_cu = rows_config
        output_offset_address, need_values = options
        fd = cbd.dtypes.int64(LD_RECORD_START + cbd.get_block_idx() * 2 + cbd.get_subblock_id())
        if metadata[fd, 0] != 0:
            batch_idx = cbd.dtypes.int64(metadata[fd, 1])
            begin = cbd.dtypes.int64(0)
            if has_cu:
                begin = cbd.dtypes.int64(cu_seqlens_q[batch_idx])
            marker = metadata[METADATA_ROWS - 1, METADATA_FIELDS - 1]
            offset = cbd.dtypes.int64(metadata[fd, 2])
            if marker >= 0:
                width = cbd.dtypes.int64(query_tile_rows)
                if marker > 0:
                    width = cbd.dtypes.int64(marker)
                offset = offset * width
            row_base = begin + offset
            workspace_begin = cbd.dtypes.int64(metadata[fd, 3])
            part_count = cbd.dtypes.int64(metadata[fd, 4])
            m_begin = cbd.dtypes.int64(metadata[fd, 5])
            m_end = m_begin + cbd.dtypes.int64(metadata[fd, 6])
            for m in cbd.range(m_begin, m_end, unroll=1):
                row = row_base + m
                output_offset = cbd.dtypes.int32(0)
                if output_offset_address != 0:
                    offsets = cbd.make_tensor(cbd.tensor.make_pointer(
                                              cbd.dtypes.int32, cbd.dtypes.int64(output_offset_address), cbd.MemLoc.GM),
                                              cbd.make_layout((rows, 1), stride=(1, 1)))
                    output_offset = offsets[row, 0]
                # The first round starts empty. Later rounds reserve one slot for the carry.
                slots = self.length // self.topk
                rounds = max(1, (part_count + slots - 3) // (slots - 1))
                for pass_idx in cbd.range(rounds, unroll=1):
                    carry = cbd.dtypes.int64((1 if pass_idx > 0 else 0))
                    first = pass_idx * (slots - 1) + carry
                    count = min(part_count - first, slots - carry)
                    ld_idx_write = self.selector.ld_indices.next_write()
                    ld_bits_write = self.selector.ld_bits.next_write()
                    if first > 0:
                        # A depth-one carry slot is sized to the static capacity.
                        # The following partial rows overwrite the unused suffix.
                        cbd.mem_copy(cbd.from_tensor(ld_idx_write, layout=cbd.make_layout((1, self.topk_capacity))),
                                     self.selector.output_idx_stage.next_read())
                        cbd.mem_copy(cbd.from_tensor(ld_bits_write, layout=cbd.make_layout((1, self.topk_capacity))),
                                     self.selector.output_value_bits_stage.next_read())
                    if self.topk % 16 == 0:
                        # Parts for one query form a strided matrix of complete TopK rows.
                        source_row = (workspace_begin + first) * workspace_stride + m
                        src_layout = cbd.make_layout((count, self.topk), stride=(workspace_stride * self.topk, 1))
                        dst_layout = cbd.make_layout((count, self.topk), stride=(self.topk, 1))
                        cbd.mem_copy(cbd.from_tensor(ld_idx_write[0:, carry * self.topk:], layout=dst_layout),
                                     cbd.from_tensor(partial_indices[source_row:, 0:], layout=src_layout))
                        cbd.mem_copy(cbd.from_tensor(ld_bits_write[0:, carry * self.topk:], layout=dst_layout),
                                     cbd.from_tensor(partial_bits[source_row:, 0:], layout=src_layout))
                    else:
                        for part in cbd.range(0, count, unroll=1):
                            source_row = (workspace_begin + first + part) * workspace_stride + m
                            # Packed row offsets are not DMA aligned; keep these copies on the scalar unit.
                            for element in cbd.range(self.topk, unroll=1):
                                destination = (part + carry) * self.topk + element
                                ld_idx_write[0, destination] = partial_indices[source_row, element]
                                ld_bits_write[0, destination] = partial_bits[source_row, element]
                    offset = cbd.dtypes.int32((output_offset if first + count == part_count else 0))
                    # Intermediate rounds emit into the UB output stages only;
                    # the final round drains to GM, so no GM write-read ordering
                    # is needed between rounds.
                    self.selector.merge_ld(partial_indices, partial_bits, indices[row:row + 1, 0:self.topk],
                                           bits[row:row + 1, 0:self.topk], (count + carry) * self.topk, offset,
                                           True, cbd.dtypes.int64((need_values if first + count == part_count else 1)),
                                           cbd.dtypes.int64((1 if first + count == part_count else 0)))


# Candidate LD selectors keep their independent 16K merge scratch layout.
CANDIDATE_LD_TRUNK_LEN = 16384


class CandidateQliRawTopKWorkspace(QliRawTopKWorkspace):
    """UB scratch shared by sequential Sparse and Candidate TopK stages."""

    def __init__(self, max_trunk_len: int, max_topk: int, candidate_optimized: bool = False):
        super().__init__(max_trunk_len, max_topk)
        self.candidate_optimized = bool(candidate_optimized)

    def _allocate_buffers(self, merge_only=False):
        self.current_trunk = _ub_ring_buffer(
            self.ub_pool, cbd.MemLoc.UB, (1, self.max_trunk_len), cbd.dtypes.uint16, depth=1)
        self.merge_key = _ub_ring_buffer(
            self.ub_pool, cbd.MemLoc.UB, (1, self.merge_len_pad), cbd.dtypes.uint16, depth=1)
        self._allocate_index_scratch()
        self.history_idx = _ub_buffer(self.ub_pool, cbd.MemLoc.UB, (2, self.topk_pad), cbd.dtypes.int32)
        self.next_idx = _ub_buffer(self.ub_pool, cbd.MemLoc.UB, (self.topk_pad,), cbd.dtypes.int32)


class CandidateQliRawTopKSelector(QliRawTopKSelector):
    """Select candidate blocks using 16K chunks and the candidate radix histogram."""

    def __init__(self, topk: int, workspace: CandidateQliRawTopKWorkspace, rank=None):
        super().__init__(topk, workspace, trunk_len=CANDIDATE_LD_TRUNK_LEN, rank=rank)

    # 读取最终阈值，按大于和等于阈值两轮收集候选块索引。
    @cbd.jit
    def _candidate_collect_indices(self, sort_key, valid_len, tmp_idx, histogram, high_target_carrier):
        with cbd.vf(mode="simd"):
            full16 = reg.update_mask(128, elem_bits=16)[0]
            high_target = reg.vreinterpret_lanes(
                reg.vload_broadcast(high_target_carrier, 0, width="b16"), cbd.dtypes.uint16)
            low_target = reg.vload_broadcast(tmp_idx, 0)
            kth = reg.vbitwise_or(reg.vshl(high_target, 8, mask=full16), low_target, mask=full16)
            self._collect_threshold_indices_vf(sort_key, valid_len, tmp_idx, kth)
            reg.vmem_bar("vst_vld")

    @cbd.jit
    def _prepare_candidate_low_scan_vf(self, valid_len, histogram, tmp_idx, high_target_carrier):
        full16 = reg.update_mask(128, elem_bits=16)[0]
        lane0 = reg.update_mask(1, elem_bits=16)[0]
        zero16 = reg.vdups(0, cbd.dtypes.uint16, mask=full16)
        one16 = reg.vdups(1, cbd.dtypes.uint16, mask=full16)
        bottom_k = valid_len - self.topk + 1
        high_target = reg.vreinterpret_lanes(
            reg.vload_broadcast(high_target_carrier, 0, width="b16"), cbd.dtypes.uint16)
        high_target8 = reg.vreinterpret_lanes(reg.vload_broadcast(high_target_carrier, 0, width="b8"), cbd.dtypes.uint8)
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
        return (full16, high_target8)

    @cbd.jit
    def _candidate_high_threshold(self, sort_key, valid_len, tmp_idx, histogram, high_target_carrier):
        with cbd.vf(mode="simd"):
            full16 = reg.update_mask(128, elem_bits=16)[0]
            lane0 = reg.update_mask(1, elem_bits=16)[0]
            bottom_k = valid_len - self.topk + 1
            all_ones = reg.vdups(UINT16_ALL_BITS, cbd.dtypes.uint16, mask=full16)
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

    @cbd.jit
    def _candidate_low_threshold(self, sort_key, valid_len, tmp_idx, histogram, high_target_carrier):
        with cbd.vf(mode="simd"):
            full16 = reg.update_mask(128, elem_bits=16)[0]
            lane0 = reg.update_mask(1, elem_bits=16)[0]
            next_k = reg.vload_broadcast(tmp_idx, 0)
            all_ones = reg.vdups(UINT16_ALL_BITS, cbd.dtypes.uint16, mask=full16)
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

    # 候选块使用自己的精确选择器，复用父类单 trunk 搬运与输出流程。
    @cbd.jit
    def _find_indices_dispatch(
        self, sort_key, valid_len, tmp_idx, histogram, high_target_carrier, cached_hist=0, hist_row=0):
        self._find_indices(sort_key, valid_len, tmp_idx, histogram, high_target_carrier)

    @cbd.jit
    def _load_merge(self, gm_keys, history, merge, source_offset, history_prefix, length):
        copied = ((length + 127) // 128) * 128
        merge_slot = merge.next_write()
        cbd.mem_copy(cbd.from_tensor(merge_slot[0:, history_prefix:], layout=cbd.make_layout((1, copied))),
                     gm_keys[0:1, source_offset:source_offset + copied])
        with cbd.vf(mode="simd"):
            mask = reg.update_mask(128, elem_bits=16)[0]
            for chunk in cbd.range(history_prefix // 128, unroll=1):
                reg.vstore(merge_slot, chunk * 128, reg.vload(history, chunk * 128), mask)
            reg.vmem_bar("vst_vld")

    @cbd.jit
    def _find_indices(self, sort_key, valid_len, tmp_idx, histogram, high_target_carrier, threshold_out=None):
        if threshold_out is not None:
            QliRawTopKSelector._find_indices(self, sort_key, valid_len, tmp_idx, histogram, high_target_carrier,
                                             threshold_out)
        elif self.workspace.candidate_optimized:
            self._find_indices_optimized(sort_key, valid_len, tmp_idx, histogram, high_target_carrier)
        else:
            self._find_indices_baseline(sort_key, valid_len, tmp_idx, histogram, high_target_carrier)

    @cbd.jit
    def _find_indices_baseline(self, sort_key, valid_len, tmp_idx, histogram, high_target_carrier):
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

        self._candidate_high_threshold(sort_key, valid_len, tmp_idx, histogram, high_target_carrier)

        with cbd.vf(mode="simd"):
            full16, high_target8 = self._prepare_candidate_low_scan_vf(
                valid_len, histogram, tmp_idx, high_target_carrier)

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

        self._candidate_low_threshold(sort_key, valid_len, tmp_idx, histogram, high_target_carrier)

        self._candidate_collect_indices(sort_key, valid_len, tmp_idx, histogram, high_target_carrier)

    @cbd.jit
    def _find_indices_optimized(self, sort_key, valid_len, tmp_idx, histogram, high_target_carrier):
        with cbd.vf(mode="simd"):
            full16 = reg.update_mask(128, elem_bits=16)[0]
            h0a = reg.vdups(0, cbd.dtypes.uint16, mask=full16)
            h1a = reg.vdups(0, cbd.dtypes.uint16, mask=full16)
            h0b = reg.vdups(0, cbd.dtypes.uint16, mask=full16)
            h1b = reg.vdups(0, cbd.dtypes.uint16, mask=full16)
            for chunk in cbd.range(0, (valid_len + 255) // 256, 2, unroll=1):
                valid_count = valid_len - chunk * 256
                mask8 = reg.update_mask(valid_count, elem_bits=8)[0]
                _, high = reg.vload_deinterleave(sort_key, chunk * 256, width="b8")
                h0a = reg.vhistogram_accumulate(h0a, high, mask=mask8, bin=0)
                h1a = reg.vhistogram_accumulate(h1a, high, mask=mask8, bin=1)
            for chunk in cbd.range(1, (valid_len + 255) // 256, 2, unroll=1):
                valid_count = valid_len - chunk * 256
                mask8 = reg.update_mask(valid_count, elem_bits=8)[0]
                _, high = reg.vload_deinterleave(sort_key, chunk * 256, width="b8")
                h0b = reg.vhistogram_accumulate(h0b, high, mask=mask8, bin=0)
                h1b = reg.vhistogram_accumulate(h1b, high, mask=mask8, bin=1)
            histogram_low_reg = reg.vadd(h0a, h0b, mask=full16)
            histogram_high_reg = reg.vadd(h1a, h1b, mask=full16)
            reg.vstore(histogram, 0, histogram_low_reg, full16)
            reg.vstore(histogram, 128, histogram_high_reg, full16)
            reg.vmem_bar("vst_vld")

        self._candidate_high_threshold(sort_key, valid_len, tmp_idx, histogram, high_target_carrier)

        with cbd.vf(mode="simd"):
            full16, high_target8 = self._prepare_candidate_low_scan_vf(
                valid_len, histogram, tmp_idx, high_target_carrier)

            l0a = reg.vdups(0, cbd.dtypes.uint16, mask=full16)
            l1a = reg.vdups(0, cbd.dtypes.uint16, mask=full16)
            l0b = reg.vdups(0, cbd.dtypes.uint16, mask=full16)
            l1b = reg.vdups(0, cbd.dtypes.uint16, mask=full16)
            for chunk in cbd.range(0, (valid_len + 255) // 256, 2, unroll=1):
                valid_count = valid_len - chunk * 256
                mask8 = reg.update_mask(valid_count, elem_bits=8)[0]
                low, high = reg.vload_deinterleave(sort_key, chunk * 256, width="b8")
                eq_high = reg.veq(high, high_target8, mask=mask8)
                l0a = reg.vhistogram_accumulate(l0a, low, mask=eq_high, bin=0)
                l1a = reg.vhistogram_accumulate(l1a, low, mask=eq_high, bin=1)
            for chunk in cbd.range(1, (valid_len + 255) // 256, 2, unroll=1):
                valid_count = valid_len - chunk * 256
                mask8 = reg.update_mask(valid_count, elem_bits=8)[0]
                low, high = reg.vload_deinterleave(sort_key, chunk * 256, width="b8")
                eq_high = reg.veq(high, high_target8, mask=mask8)
                l0b = reg.vhistogram_accumulate(l0b, low, mask=eq_high, bin=0)
                l1b = reg.vhistogram_accumulate(l1b, low, mask=eq_high, bin=1)
            l0 = reg.vadd(l0a, l0b, mask=full16)
            l1 = reg.vadd(l1a, l1b, mask=full16)
            reg.vstore(histogram, 0, l0, full16)
            reg.vstore(histogram, 128, l1, full16)
            reg.vmem_bar("vst_vld")

        self._candidate_low_threshold(sort_key, valid_len, tmp_idx, histogram, high_target_carrier)

        self._candidate_collect_indices(sort_key, valid_len, tmp_idx, histogram, high_target_carrier)

    @cbd.jit
    def select_row(self, gm_sort_key: cbd.Tensor, total_tokens, output_valid_count, gm_sparse_indices: cbd.Tensor,
                   gm_selected_value_bits: cbd.Tensor, index_base, need_values=1, cached_hist=0, hist_row=0):
        single_trunk = total_tokens >= self.topk and total_tokens <= self.trunk_len
        if need_values == 0 and single_trunk:
            merge_key = self.workspace.merge_key
            self._load_merge(gm_sort_key, self.workspace.history_key, merge_key, cbd.dtypes.int64(0),
                             cbd.dtypes.int64(0), total_tokens)
            self._find_indices(merge_key.next_read(), total_tokens, self.workspace.tmp_idx, self.workspace.histogram,
                               self.workspace.high_target_carrier)
            out = self.output_idx_stage.next_write()
            tmp = self.workspace.tmp_idx
            with cbd.vf(mode="simd"):
                self._emit_indices_only_vf(tmp, out, output_valid_count, index_base)
                reg.vmem_bar("vst_vld")
            cbd.mem_copy(gm_sparse_indices,
                         cbd.from_tensor(self.output_idx_stage.next_read(), layout=cbd.make_layout((1, self.topk))))
        elif self.workspace.candidate_optimized and need_values != 0 and single_trunk:
            self._select_row_single_trunk(
                gm_sort_key, total_tokens, output_valid_count, gm_sparse_indices, gm_selected_value_bits, index_base)
        else:
            self._select_row_values(
                gm_sort_key, total_tokens, output_valid_count, gm_sparse_indices, gm_selected_value_bits, index_base)


class CandidateLdTopKSelector(CandidateQliRawTopKSelector):
    def __init__(self, topk, workspace, splits, rank=None):
        self.ub_pool = workspace.ub_pool
        super().__init__(topk, workspace, rank=rank)
        self._init_ld_buffers(splits)

    @cbd.jit
    def merge_ld(self, partial_indices, partial_bits, gm_sparse_indices, gm_selected_value_bits, valid_length,
                 output_offset=0, preloaded=False, need_values=1, emit_gm=1):
        trunk_read, ld_idx_read, ld_bits_read = self._prepare_ld_merge(
            partial_indices, partial_bits, valid_length, preloaded)
        if need_values:
            self._emit_ld_values(trunk_read, ld_idx_read, ld_bits_read, output_offset, gm_sparse_indices,
                                 gm_selected_value_bits, emit_gm)
        else:
            self._emit_ld_indices(trunk_read, ld_idx_read, output_offset, gm_sparse_indices, emit_gm)


class CandidateLdMergeStage(LdMergeStage):
    # 初始化候选块 LD 归并阶段的配置与缓冲区。
    def __init__(self, topk, splits, candidate_optimized=False, rank=None):
        super().__init__(topk, splits, rank=rank)
        self.workspace.candidate_optimized = bool(candidate_optimized)

    def _initialize_selector(self, splits):
        topk = self.topk_capacity
        rank = self.topk if self.dynamic_rank else None
        self.workspace = QliRawTopKWorkspace(CANDIDATE_LD_TRUNK_LEN, topk, merge_only=True)
        self.selector = CandidateLdTopKSelector(topk, self.workspace, splits, rank=rank)


class QliCube:
    """AIC-owned native MXFP4 QK resources."""

    def __init__(self, key_copy_rows, pa_block_size, n1, query_rows, key_tile_columns=QK_COLUMNS):
        self.key_tile_columns = key_tile_columns
        self.n1 = int(n1)
        self.query_m = int(n1) * int(query_rows)
        self.tile_m = ceil_div(self.query_m // 2, 16) * 32
        self.pa_block_size = pa_block_size
        self.copy_rows = min(key_tile_columns, key_copy_rows)
        self._allocate_buffers()

    def _allocate_buffers(self):
        self.q_l1 = cbd.RingBuffer(cbd.MemLoc.L1, cbd.dtypes.fp4x2_e2m1, cbd.make_layout((self.tile_m, LOGICAL_D)),
                                   depth=2, data_format="nz")
        self.k_l1 = cbd.RingBuffer(cbd.MemLoc.L1, cbd.dtypes.fp4x2_e2m1, cbd.make_layout((QK_COLUMNS, LOGICAL_D)),
                                   depth=4, data_format="nz")
        self.q_scale_l1 = cbd.RingBuffer(
            cbd.MemLoc.L1, cbd.dtypes.float8_e8m0, cbd.make_layout((4, self.tile_m)), depth=2, data_format="nz")
        self.k_scale_l1 = cbd.RingBuffer(
            cbd.MemLoc.L1, cbd.dtypes.float8_e8m0, cbd.make_layout((4, QK_COLUMNS)), depth=4, data_format="nz")
        self.l0a0 = cbd.RingBuffer(
            cbd.MemLoc.L0A, cbd.dtypes.fp4x2_e2m1, cbd.make_layout((self.tile_m // 2, LOGICAL_D)), depth=1)
        self.l0a1 = cbd.RingBuffer(
            cbd.MemLoc.L0A, cbd.dtypes.fp4x2_e2m1, cbd.make_layout((self.tile_m // 2, LOGICAL_D)), depth=1)
        self.l0b = cbd.make_ring_buffer([cbd.from_tensor(cbd.L0B.view(65536), dtype=cbd.dtypes.fp4x2_e2m1,
                                        layout=cbd.make_layout((QK_COLUMNS, LOGICAL_D)), offset=i * 16384,
                                        data_format="nz") for i in range(2)])
        self.l0c = cbd.make_ring_buffer([cbd.from_tensor(cbd.L0C.view(262144), dtype=cbd.dtypes.float32,
                                        layout=cbd.make_layout((self.tile_m // 2, QK_COLUMNS)),
                                        offset=i * (self.tile_m // 2) * QK_COLUMNS * 4, data_format="nz")
                                        for i in range(2)])
        self.scale_a = None
        self.scale_b = None

    @cbd.jit
    def _load_query_l1(self, query, query_scale, query_token_start, max_rows):
        source_row = cbd.dtypes.int64(query_token_start) * self.n1
        avail = cbd.dtypes.int64(query.shape[0]) - source_row
        avail = avail if avail > 0 else cbd.dtypes.int64(0)
        rows_to_copy = min(avail, cbd.dtypes.int64(max_rows))
        cbd.mem_copy(cbd.from_tensor(self.q_l1.next_write(), dtype=cbd.dtypes.uint8,
                     layout=cbd.make_layout((self.tile_m, PACKED_D)), data_format="nz"),
                     query[source_row:source_row + rows_to_copy, None])
        cbd.mem_copy(self.q_scale_l1.next_write().permute(1, 0)[:rows_to_copy, None],
                     query_scale[source_row:source_row + rows_to_copy, None, None].flatten(1, 2),
                     options=self.scale_a)
        query_read = self.q_l1.next_read()
        scale_read = self.q_scale_l1.next_read().permute(1, 0)
        return (query_read, scale_read)

    @cbd.jit
    def _load_query_half(self, query, query_scale, query_token_start, half):
        source_row = cbd.dtypes.int64(query_token_start) * self.n1 + half * (self.query_m // 2)
        avail = cbd.dtypes.int64(query.shape[0]) - source_row
        avail = avail if avail > 0 else cbd.dtypes.int64(0)
        rows = avail if avail < self.query_m // 2 else cbd.dtypes.int64(self.query_m // 2)
        source_row = source_row if rows > 0 else cbd.dtypes.int64(0)
        rows = rows if rows > 0 else cbd.dtypes.int64(1)
        cbd.mem_copy(cbd.from_tensor(self.q_l1.next_write(), dtype=cbd.dtypes.uint8,
                     layout=cbd.make_layout((self.tile_m // 2, PACKED_D)), data_format="nz"),
                     query[source_row:source_row + rows, None])
        cbd.mem_copy(cbd.tile_slice(self.q_scale_l1.next_write().permute(1, 0), (self.tile_m // 2, 4), (0, 0)),
                     query_scale[source_row:source_row + rows, 0:, 0:].flatten(1, 2), options=self.scale_a)
        query_read = self.q_l1.next_read()
        scale_read = self.q_scale_l1.next_read().permute(1, 0)
        return (cbd.tile_slice(cbd.from_tensor(query_read, layout=cbd.make_layout((self.tile_m // 2, LOGICAL_D))),
                (self.tile_m // 2, LOGICAL_D), (0, 0)), cbd.tile_slice(scale_read, (self.tile_m // 2, 4), (0, 0)))

    @cbd.jit
    def load_query(self, query, query_scale, query_token_start):
        if cbd.const_expr(self.query_m != self.tile_m):
            query0, scale0 = self._load_query_half(query, query_scale, query_token_start, 0)
            cbd.mem_copy(self.l0a0.next_write(), query0, options=cbd.copy_options(mx_scale=scale0))
            query1, scale1 = self._load_query_half(query, query_scale, query_token_start, 1)
            cbd.mem_copy(self.l0a1.next_write(), query1, options=cbd.copy_options(mx_scale=scale1))
        else:
            query_read, scale_read = self._load_query_l1(query, query_scale, query_token_start, self.tile_m)
            cbd.mem_copy(
                self.l0a0.next_write(),
                cbd.tile_slice(cbd.from_tensor(query_read, layout=cbd.make_layout((self.tile_m, LOGICAL_D))),
                (self.tile_m // 2, LOGICAL_D), (0, 0)), options=cbd.copy_options(mx_scale=cbd.tile_slice(
                cbd.from_tensor(scale_read, layout=cbd.make_layout((self.tile_m, 4))), (self.tile_m // 2, 4), (0, 0))))
            cbd.mem_copy(
                self.l0a1.next_write(),
                cbd.tile_slice(cbd.from_tensor(query_read, layout=cbd.make_layout((self.tile_m, LOGICAL_D))),
                (self.tile_m // 2, LOGICAL_D), (1, 0)), options=cbd.copy_options(mx_scale=cbd.tile_slice(
                cbd.from_tensor(scale_read, layout=cbd.make_layout((self.tile_m, 4))), (self.tile_m // 2, 4), (1, 0))))

    @cbd.jit
    def prefetch_key(self, key, key_scale, block_table, batch_idx, actual_s2, key_stride0, key_dequant_scale_stride0,
                     has_block_table, token_tile, qk_handoff):
        key_write = self.k_l1.next_write()
        scale_write = self.k_scale_l1.next_write()
        for piece in range(self.key_tile_columns // self.copy_rows):
            logical_row = token_tile * TILE_N + piece * self.copy_rows
            safe_row = logical_row
            if logical_row >= cbd.dtypes.int64(actual_s2):
                safe_row = 0
            logical_page = safe_row // self.pa_block_size
            page_offset = safe_row % self.pa_block_size
            physical_page = logical_page
            if has_block_table:
                physical_page = cbd.dtypes.int64(block_table[batch_idx, logical_page])
            source_row = physical_page * (key_stride0 // KEY_STORAGE_ROW_ELEMENTS) + page_offset
            scale_row = physical_page * (key_dequant_scale_stride0 // KEY_SCALE_STORAGE_ROW_ELEMENTS) + page_offset
            cbd.mem_copy(cbd.tile_slice(cbd.from_tensor(key_write, dtype=cbd.dtypes.uint8,
                         layout=cbd.make_layout((self.key_tile_columns, PACKED_D)), data_format="nz"),
                         (self.copy_rows, PACKED_D), (piece, 0)), key[source_row:source_row + self.copy_rows, None],
                         options=cbd.copy_options(l2_cache_ctl=0))
            cbd.mem_copy(cbd.tile_slice(scale_write, (4, self.copy_rows), (0, piece)),
                         key_scale[scale_row:scale_row + self.copy_rows, None, None].flatten(1, 2).permute(1, 0),
                         options=cbd.copy_options(self.scale_b, l2_cache_ctl=0))

    @cbd.jit
    def compute_qk(self, key, key_scale, block_table, batch_idx, actual_s2, key_stride0, key_dequant_scale_stride0,
                   has_block_table, token_tile, qk_handoff):
        cbd.mem_copy(self.l0b.next_write(), self.k_l1.next_read(),
                     options=cbd.copy_options(mx_scale=self.k_scale_l1.next_read()))
        key_read = self.l0b.next_read()
        cbd.matmul(self.l0c.next_write(), self.l0a0.next_read(), key_read, init=True, mx_mode=True, unit_flag=3)
        qk_l0c_read0 = self.l0c.next_read()
        cbd.mem_copy(cbd.from_tensor(qk_handoff, layout=cbd.make_layout((self.tile_m // 2, 128), stride=(256, 1))),
                     cbd.from_tensor(qk_l0c_read0, layout=cbd.make_layout((self.tile_m // 2, 128))).relu(),
                     options=cbd.copy_options(dst_subblock=0, unit_flag=3))
        cbd.mem_copy(cbd.from_tensor(qk_handoff, layout=cbd.make_layout((self.tile_m // 2, 128), stride=(256, 1)),
                     offset=(self.tile_m // 2) * 512), cbd.from_tensor(
                     qk_l0c_read0, layout=cbd.make_layout((self.tile_m // 2, 128)), offset=(self.tile_m // 2) * 128 * 4
                     ).relu(), options=cbd.copy_options(dst_subblock=0, unit_flag=3))
        cbd.matmul(self.l0c.next_write(), self.l0a1.next_read(), key_read, init=True, mx_mode=True, unit_flag=3)
        qk_l0c_read1 = self.l0c.next_read()
        cbd.mem_copy(cbd.from_tensor(qk_handoff, layout=cbd.make_layout((self.tile_m // 2, 128), stride=(256, 1))),
                     cbd.from_tensor(qk_l0c_read1, layout=cbd.make_layout((self.tile_m // 2, 128))).relu(),
                     options=cbd.copy_options(dst_subblock=1, unit_flag=3))
        cbd.mem_copy(cbd.from_tensor(qk_handoff, layout=cbd.make_layout((self.tile_m // 2, 128), stride=(256, 1)),
                     offset=(self.tile_m // 2) * 512), cbd.from_tensor(
                     qk_l0c_read1, layout=cbd.make_layout((self.tile_m // 2, 128)), offset=(self.tile_m // 2) * 128 * 4
                     ).relu(), options=cbd.copy_options(dst_subblock=1, unit_flag=3))


class OwnerCube512(QliCube):
    """AIC-owned native MXFP4 QK resources."""

    # 初始化M64/N512 Cube 计算的配置与缓冲区。
    def __init__(self, key_copy_rows, pa_block_size, n1, query_rows, shared_cube):
        self.shared_cube = shared_cube
        super().__init__(key_copy_rows, pa_block_size, n1, query_rows, key_tile_columns=512)

    def _allocate_buffers(self):
        self.tile_m = OWNER_PACK_ROWS * self.n1
        self.q_l1 = cbd.RingBuffer(cbd.MemLoc.L1, cbd.dtypes.fp4x2_e2m1, cbd.make_layout((self.tile_m, LOGICAL_D)),
                                   depth=1, data_format="nz")
        self.k_l1 = cbd.RingBuffer(
            cbd.MemLoc.L1, cbd.dtypes.fp4x2_e2m1, cbd.make_layout((512, LOGICAL_D)), depth=4, data_format="nz")
        self.q_scale_l1 = cbd.RingBuffer(cbd.MemLoc.L1, cbd.dtypes.float8_e8m0, cbd.make_layout((4, self.tile_m)),
                                         depth=1, data_format="nz")
        self.k_scale_l1 = cbd.RingBuffer(
            cbd.MemLoc.L1, cbd.dtypes.float8_e8m0, cbd.make_layout((4, 512)), depth=4, data_format="nz")
        self.l0b = cbd.make_ring_buffer([cbd.from_tensor(cbd.L0B.view(65536), dtype=cbd.dtypes.fp4x2_e2m1,
                                        layout=cbd.make_layout((512, LOGICAL_D)), offset=i * 32768, data_format="nz")
                                        for i in range(2)])
        self.l0c_root = cbd.L0C.view(262144)
        self.micro_l0c = cbd.make_ring_buffer([cbd.from_tensor(self.l0c_root, dtype=cbd.dtypes.float32,
                                              layout=cbd.make_layout((64, 512)), offset=0, data_format="nz"),
                                              cbd.from_tensor(self.l0c_root, dtype=cbd.dtypes.float32,
                                              layout=cbd.make_layout((64, 512)), offset=131072, data_format="nz")])
        self.scale_a = None
        self.scale_b = None
        self.micro_queries = tuple(cbd.RingBuffer(cbd.MemLoc.L0A, cbd.dtypes.fp4x2_e2m1,
                                   cbd.make_layout((64, LOGICAL_D)), depth=1) for _ in range(OWNER_PACK_ROWS // 2))

    # 每两行 Q 常驻一块 L0A，最多四块共用当前 L0B 中的 K。
    @cbd.jit
    def load_micro_query(self, query, query_scale, query_token_start, span):
        query_read, scale_read = self._load_query_l1(query, query_scale, query_token_start, span * self.n1)
        for pair in cbd.range_constexpr(OWNER_PACK_ROWS // 2):
            if span > 2 * pair:
                cbd.mem_copy(self.micro_queries[pair].next_write(),
                             cbd.tile_slice(query_read, (64, LOGICAL_D), (pair, 0)),
                             options=cbd.copy_options(mx_scale=cbd.tile_slice(scale_read, (64, 4), (pair, 0))))


class QliVector:
    """Each AIV consumes its 64-row split and produces two QLI rows."""

    def __init__(self, subblock_idx, mask_mode, cmp_ratio, candidate_enabled, candidate_topk_count, n1, query_rows,
                 weight_addr, cache_enabled):
        self.ub_pool = _UbPool(weight_addr)
        self.cache_enabled = bool(cache_enabled)
        self.n1 = int(n1)
        self.query_rows = int(query_rows)
        self.vec_rows = int(query_rows) // 2
        self.qk_rows = ceil_div(self.n1 * self.vec_rows, 16) * 16
        self.subblock_idx = subblock_idx
        self.mask_mode = mask_mode
        self.cmp_ratio = cmp_ratio
        self.candidate_enabled = bool(candidate_enabled)
        self.candidate_topk_count = int(candidate_topk_count)
        self.weight_ub = _ub_ring_buffer(
            self.ub_pool, cbd.MemLoc.UB, (self.vec_rows, self.n1), cbd.dtypes.float32, depth=1, addr=weight_addr)
        self.packed_weight = _ub_buffer(self.ub_pool, cbd.MemLoc.UB, (self.vec_rows, 128), cbd.dtypes.bfloat16)
        self.score_ub = _ub_buffer(self.ub_pool, cbd.MemLoc.UB, (self.vec_rows, QK_COLUMNS), cbd.dtypes.bfloat16)
        self.key_ub = _ub_ring_buffer(
            self.ub_pool, cbd.MemLoc.UB, (self.vec_rows, QK_COLUMNS), cbd.dtypes.uint16, depth=2)
        if self.candidate_enabled:
            # Each row is written by VF before one batched DMA reads them;
            # the RingBuffer slots own the V->MTE3 ordering.
            self.candidate_key_ub = _ub_ring_buffer(self.ub_pool, cbd.MemLoc.UB,
                                                    (self.vec_rows, QK_COLUMNS // CANDIDATE_BLOCK_SIZE),
                                                    cbd.dtypes.uint16, depth=1)
        self.candidate_length_ub = _ub_ring_buffer(self.ub_pool, cbd.MemLoc.UB, (1,), cbd.dtypes.int32, depth=1)

        self.byte_enabled = False

    @cbd.jit
    def _accumulate_scores_vf(self, qk_handoff, group_count, mask16, apply_relu):
        bf16_weight0 = reg.vload(self.packed_weight, 0 * 128)
        query0_s2_half0_acc_reg = reg.vdups(0.0, cbd.dtypes.bfloat16, mask=mask16)
        query0_s2_half1_acc_reg = reg.vdups(0.0, cbd.dtypes.bfloat16, mask=mask16)
        bf16_weight1 = reg.vload(self.packed_weight, 1 * 128)
        query1_s2_half0_acc_reg = reg.vdups(0.0, cbd.dtypes.bfloat16, mask=mask16)
        query1_s2_half1_acc_reg = reg.vdups(0.0, cbd.dtypes.bfloat16, mask=mask16)
        if cbd.const_expr(self.vec_rows == 3):
            bf16_weight2 = reg.vload(self.packed_weight, 2 * 128)
        query2_s2_half0_acc_reg = reg.vdups(0.0, cbd.dtypes.bfloat16, mask=mask16)
        query2_s2_half1_acc_reg = reg.vdups(0.0, cbd.dtypes.bfloat16, mask=mask16)
        for group in cbd.range(group_count, unroll=4 if self.n1 % 4 == 0 else 1):
            lane = reg.vdups(group, cbd.dtypes.uint16, mask=mask16)
            w0 = reg.vgather_reg(bf16_weight0, lane)
            w1 = reg.vgather_reg(bf16_weight1, lane)
            if cbd.const_expr(self.vec_rows == 3):
                w2 = reg.vgather_reg(bf16_weight2, lane)
            qk0_0 = reg.vload(qk_handoff, (0 * self.n1 + group) * 256 + 0 * self.qk_rows * 256)
            if cbd.const_expr(apply_relu):
                qk0_0 = reg.vmaxs(qk0_0, 0.0, mask=mask16)
            query0_s2_half0_acc_reg = reg.vmadd(qk0_0, w0, query0_s2_half0_acc_reg, mask=mask16)
            qk0_1 = reg.vload(qk_handoff, (0 * self.n1 + group) * 256 + 1 * self.qk_rows * 256)
            if cbd.const_expr(apply_relu):
                qk0_1 = reg.vmaxs(qk0_1, 0.0, mask=mask16)
            query0_s2_half1_acc_reg = reg.vmadd(qk0_1, w0, query0_s2_half1_acc_reg, mask=mask16)
            qk1_0 = reg.vload(qk_handoff, (1 * self.n1 + group) * 256 + 0 * self.qk_rows * 256)
            if cbd.const_expr(apply_relu):
                qk1_0 = reg.vmaxs(qk1_0, 0.0, mask=mask16)
            query1_s2_half0_acc_reg = reg.vmadd(qk1_0, w1, query1_s2_half0_acc_reg, mask=mask16)
            qk1_1 = reg.vload(qk_handoff, (1 * self.n1 + group) * 256 + 1 * self.qk_rows * 256)
            if cbd.const_expr(apply_relu):
                qk1_1 = reg.vmaxs(qk1_1, 0.0, mask=mask16)
            query1_s2_half1_acc_reg = reg.vmadd(qk1_1, w1, query1_s2_half1_acc_reg, mask=mask16)
            if cbd.const_expr(self.vec_rows == 3):
                qk2_0 = reg.vload(qk_handoff, (2 * self.n1 + group) * 256 + 0 * self.qk_rows * 256)
                if cbd.const_expr(apply_relu):
                    qk2_0 = reg.vmaxs(qk2_0, 0.0, mask=mask16)
                query2_s2_half0_acc_reg = reg.vmadd(qk2_0, w2, query2_s2_half0_acc_reg, mask=mask16)
                qk2_1 = reg.vload(qk_handoff, (2 * self.n1 + group) * 256 + 1 * self.qk_rows * 256)
                if cbd.const_expr(apply_relu):
                    qk2_1 = reg.vmaxs(qk2_1, 0.0, mask=mask16)
                query2_s2_half1_acc_reg = reg.vmadd(qk2_1, w2, query2_s2_half1_acc_reg, mask=mask16)
        return _ScoreAccumulators(query0_s2_half0_acc_reg, query0_s2_half1_acc_reg, query1_s2_half0_acc_reg,
                                  query1_s2_half1_acc_reg, query2_s2_half0_acc_reg, query2_s2_half1_acc_reg)

    @cbd.jit
    def _cache_byte_chunk_vf(self, bucket: _ByteBucket, chunk: _ByteChunk, histogram: _ByteHistogram):
        bucket_key, byte_base, byte_used = bucket
        row, valid_count, byte_cache, cache_offset = chunk
        histogram_low_reg, histogram_high_reg, mask16, zero_hist = histogram
        key_high = reg.vmins(
            reg.vsub(reg.vmax(bucket_key, byte_base, mask=mask16), byte_base, mask=mask16), 255, mask=mask16)
        byte_mask = reg.update_mask(valid_count, elem_bits=16)[0]
        byte_over = reg.veqs(key_high, 255, mask=byte_mask)
        byte_prefix = reg.vunsqueeze(byte_over, cbd.dtypes.uint16)
        byte_pos = reg.vadd(byte_used, byte_prefix, mask=mask16)
        byte_keep = reg.mask_and(byte_over, reg.vlts(byte_pos, 512, mask=mask16), exec_mask=mask16)
        reg.vscatter(self.byte_overflow, bucket_key, reg.vadds(byte_pos, row * 512, mask=mask16), mask=byte_keep)
        byte_one = reg.vselect(reg.vdups(1, cbd.dtypes.uint16, mask=mask16), zero_hist, cond_mask=byte_over)
        byte_used = reg.vadd(
            byte_used,
            reg.vdup(reg.vreduce_max(reg.vadd(byte_prefix, byte_one, mask=mask16), mask=mask16), mask=mask16),
            mask=mask16)
        packed_high = reg.vpack(key_high, cbd.dtypes.uint8, part="lower")
        reg.vstore(byte_cache, cache_offset, packed_high, reg.update_mask(128, elem_bits=8)[0])
        hist_mask = reg.update_mask(valid_count, elem_bits=8)[0]
        histogram_low_reg = reg.vhistogram_accumulate(histogram_low_reg, packed_high, mask=hist_mask, bin=0)
        histogram_high_reg = reg.vhistogram_accumulate(histogram_high_reg, packed_high, mask=hist_mask, bin=1)
        return (byte_used, histogram_low_reg, histogram_high_reg)

    @cbd.jit
    def _store_byte_score_row(self, score: _ScoredRow, cache: _ByteScoreCache, masks: _ScoreMasks):
        score0, score1, row, valid = score
        byte_cache, key_write, hist, workspace_offset = cache
        mask16, zero_hist, reset16 = masks
        score0 = reg.vadds(score0, 0.0, mask=mask16)
        sortable_bits0_0 = _encode_bf16_sort_key(score0, mask16)
        reg.vstore(key_write, row * QK_COLUMNS + 0 * 128, sortable_bits0_0, mask16)
        score1 = reg.vadds(score1, 0.0, mask=mask16)
        sortable_bits0_1 = _encode_bf16_sort_key(score1, mask16)
        reg.vstore(key_write, row * QK_COLUMNS + 1 * 128, sortable_bits0_1, mask16)
        histogram_low_reg = reg.vselect(zero_hist, reg.vload(hist, row * 512 + 0), cond_mask=reset16)
        histogram_high_reg = reg.vselect(zero_hist, reg.vload(hist, row * 512 + 256), cond_mask=reset16)
        if workspace_offset == 0:
            reg.vstore(self.byte_seed, row * 256, sortable_bits0_0, mask16)
            reg.vstore(self.byte_seed, row * 256 + 128, sortable_bits0_1, mask16)
        else:
            byte_meta = reg.vload(self.byte_meta, row * 128)
            byte_base = reg.vdup(byte_meta, mask=mask16)
            byte_used = reg.vgather_reg(byte_meta, reg.vdups(1, cbd.dtypes.uint16, mask=mask16))
            if workspace_offset == 256:
                seed0 = reg.vload(self.byte_seed, row * 256)
                seed1 = reg.vload(self.byte_seed, row * 256 + 128)
                seed2 = sortable_bits0_0
                seed3 = sortable_bits0_1
                best = reg.vdup(reg.vreduce_max(reg.vmax(
                                reg.vmax(seed0, seed1, mask=mask16), reg.vmax(seed2, seed3, mask=mask16), mask=mask16),
                                mask=mask16), mask=mask16)
                for _ in cbd.range_constexpr(7):
                    seed0 = reg.vselect(seed0, zero_hist, cond_mask=reg.vlt(seed0, best, mask=mask16))
                    seed1 = reg.vselect(seed1, zero_hist, cond_mask=reg.vlt(seed1, best, mask=mask16))
                    seed2 = reg.vselect(seed2, zero_hist, cond_mask=reg.vlt(seed2, best, mask=mask16))
                    seed3 = reg.vselect(seed3, zero_hist, cond_mask=reg.vlt(seed3, best, mask=mask16))
                    best = reg.vdup(reg.vreduce_max(reg.vmax(reg.vmax(seed0, seed1, mask=mask16),
                                    reg.vmax(seed2, seed3, mask=mask16), mask=mask16), mask=mask16), mask=mask16)
                byte_base = reg.vmins(reg.vsub(reg.vmaxs(best, 126, mask=mask16),
                                      reg.vdups(126, cbd.dtypes.uint16, mask=mask16), mask=mask16), 65280,
                                      mask=mask16)
                byte_used = zero_hist
                reg.vstore_first(self.byte_meta, row * 128, byte_base)
                bucket_key = reg.vload(self.byte_seed, row * 256 + 0 * 128)
                byte_used, histogram_low_reg, histogram_high_reg = self._cache_byte_chunk_vf(
                    _ByteBucket(bucket_key=bucket_key, byte_base=byte_base, byte_used=byte_used),
                    _ByteChunk(row=row, valid_count=128, byte_cache=byte_cache, cache_offset=0 * 128),
                    _ByteHistogram(histogram_low_reg=histogram_low_reg, histogram_high_reg=histogram_high_reg,
                    mask16=mask16, zero_hist=zero_hist))
                bucket_key = reg.vload(self.byte_seed, row * 256 + 1 * 128)
                byte_used, histogram_low_reg, histogram_high_reg = self._cache_byte_chunk_vf(
                    _ByteBucket(bucket_key=bucket_key, byte_base=byte_base, byte_used=byte_used),
                    _ByteChunk(row=row, valid_count=128, byte_cache=byte_cache, cache_offset=1 * 128),
                    _ByteHistogram(histogram_low_reg=histogram_low_reg, histogram_high_reg=histogram_high_reg,
                    mask16=mask16, zero_hist=zero_hist))
            bucket_key = sortable_bits0_0
            byte_used, histogram_low_reg, histogram_high_reg = self._cache_byte_chunk_vf(
                _ByteBucket(bucket_key=bucket_key, byte_base=byte_base, byte_used=byte_used),
                _ByteChunk(row=row, valid_count=max(0, min(128, valid - 0 * 128)),
                byte_cache=byte_cache, cache_offset=cbd.dtypes.int32(workspace_offset) + 0 * 128),
                _ByteHistogram(histogram_low_reg=histogram_low_reg, histogram_high_reg=histogram_high_reg,
                mask16=mask16, zero_hist=zero_hist))
            bucket_key = sortable_bits0_1
            byte_used, histogram_low_reg, histogram_high_reg = self._cache_byte_chunk_vf(
                _ByteBucket(bucket_key=bucket_key, byte_base=byte_base, byte_used=byte_used),
                _ByteChunk(row=row, valid_count=max(0, min(128, valid - 1 * 128)),
                byte_cache=byte_cache, cache_offset=cbd.dtypes.int32(workspace_offset) + 1 * 128),
                _ByteHistogram(histogram_low_reg=histogram_low_reg, histogram_high_reg=histogram_high_reg,
                mask16=mask16, zero_hist=zero_hist))
            reg.vstore_first(self.byte_meta, row * 128 + 1, byte_used)
        reg.vstore(hist, row * 512 + 0, histogram_low_reg, mask16)
        reg.vstore(hist, row * 512 + 256, histogram_high_reg, mask16)

    @cbd.jit
    def load_weights(self, weights, public_row_base, task_span_count):
        weight_row = cbd.dtypes.int64(public_row_base) + cbd.dtypes.int64(self.subblock_idx) * self.vec_rows
        if cbd.dtypes.int32(self.subblock_idx) * self.vec_rows >= task_span_count:
            weight_row = cbd.dtypes.int64(public_row_base)
        cbd.mem_copy(self.weight_ub.next_write(),
                     cbd.tile_slice(weights[weight_row:, 0:], (self.vec_rows, self.n1), (0, 0)))
        weight_read = self.weight_ub.next_read()
        with cbd.vf(mode="simd"):
            mask32 = reg.update_mask(self.n1, elem_bits=32)[0]
            mask16 = reg.update_mask(self.n1, elem_bits=16)[0]
            for row in cbd.range_constexpr(self.vec_rows):
                if cbd.const_expr(self.n1 % 8 != 0):
                    reg.vload_unalign_init(weight_read, row * self.n1)
                    weight_reg = reg.vload_unalign(weight_read, row * self.n1)
                else:
                    weight_reg = reg.vload(weight_read, row * self.n1)
                weight = reg.vcast(weight_reg, cbd.dtypes.bfloat16, mask=mask32, reg_layout=reg.RegLayout.ZERO)
                packed = reg.vpack(reg.vreinterpret_lanes(weight, cbd.dtypes.uint32), cbd.dtypes.uint16, part="lower")
                reg.vstore(self.packed_weight, row * 128, reg.vreinterpret(packed, cbd.dtypes.bfloat16), mask16)
            reg.vmem_bar("vst_vld")

    @cbd.jit
    def store_empty_candidate_lengths(self, candidate_length_out, public_row_base, task_span_count):
        """Write zero Candidate length for both rows owned by this AIV."""
        for row_in_subblock in cbd.range_constexpr(self.vec_rows):
            local_row = cbd.dtypes.int32(self.subblock_idx * self.vec_rows + row_in_subblock)
            if local_row < task_span_count:
                length_write = self.candidate_length_ub.next_write()
                with cbd.vf(mode="simd"):
                    length_mask = reg.update_mask(1, elem_bits=32)[0]
                    reg.vstore(length_write, 0, reg.vdups(0, cbd.dtypes.int32, mask=length_mask), length_mask)
                    reg.vmem_bar("vst_vld")

                cbd.mem_copy(cbd.tile_slice(candidate_length_out, (1,),
                             (cbd.dtypes.int64(public_row_base) + cbd.dtypes.int64(local_row),)),
                             self.candidate_length_ub.next_read())

    @cbd.jit
    def compute_vector1(self, buffers: _VectorBuffers, rows: _VectorRows, tile: _VectorTile, cache: _VectorCache):
        qk_handoff, weights, key_out, candidate_key_out, candidate_length_out = buffers
        (public_row_base, task_span_count, task_active_count, workspace_task_idx, task_q_offset, task_used_q) = rows
        (token_offset, actual_s2, cmp_residual, total_candidate_tokens, workspace_token_offset, tile_tokens) = tile
        stream_hist, hist, cache_task, stream_task, stream_total = cache
        if stream_task:
            self._score_rows(qk_handoff, cbd.dtypes.int32(self.n1), "plain")
            self.streaming.capture(self.key_ub.next_read(), workspace_token_offset)
            if workspace_token_offset + 256 == stream_total:
                v0 = actual_s2 - token_offset
                v1 = v0
                v2 = v0
                if self.mask_mode == 3:
                    query0 = task_q_offset + cbd.dtypes.int32(self.subblock_idx) * self.vec_rows
                    v0 = (max(0, min(actual_s2, (actual_s2 * self.cmp_ratio + cmp_residual - task_used_q + query0 + 1)
                          // self.cmp_ratio)) - token_offset)
                    v1 = (max(0, min(actual_s2, (actual_s2 * self.cmp_ratio + cmp_residual - task_used_q + query0 + 2)
                          // self.cmp_ratio)) - token_offset)
                    v2 = (max(0, min(actual_s2, (actual_s2 * self.cmp_ratio + cmp_residual - task_used_q + query0 + 3)
                          // self.cmp_ratio)) - token_offset)
                self.streaming.mask_tail(workspace_token_offset, v0, v1, v2)
        else:
            self._compute_vector1_fallback(
                _VectorBuffers(qk_handoff=qk_handoff, weights=weights, key_out=key_out,
                candidate_key_out=candidate_key_out, candidate_length_out=candidate_length_out), _VectorRows(
                public_row_base=public_row_base, task_span_count=task_span_count, task_active_count=task_active_count,
                workspace_task_idx=workspace_task_idx, task_q_offset=task_q_offset, task_used_q=task_used_q),
                _VectorTile(token_offset=token_offset, actual_s2=actual_s2, cmp_residual=cmp_residual,
                total_candidate_tokens=total_candidate_tokens, workspace_token_offset=workspace_token_offset,
                tile_tokens=tile_tokens), _VectorCache(stream_hist=stream_hist, hist=hist, cache_task=cache_task,
                stream_task=0, stream_total=stream_total))

    @cbd.jit
    def _compute_vector1_fallback(self, buffers: _VectorBuffers, rows: _VectorRows, tile: _VectorTile,
                                  cache: _VectorCache):
        qk_handoff, weights, key_out, candidate_key_out, candidate_length_out = buffers
        (public_row_base, task_span_count, task_active_count, workspace_task_idx, task_q_offset, task_used_q) = rows
        (token_offset, actual_s2, cmp_residual, total_candidate_tokens, workspace_token_offset, tile_tokens) = tile
        stream_hist, hist, cache_task, stream_task, stream_total = cache
        group_count = cbd.dtypes.int32(0)
        if cbd.dtypes.int32(self.subblock_idx) * self.vec_rows < task_active_count:
            group_count = cbd.dtypes.int32(self.n1)
        s2_len_v0 = actual_s2
        if self.mask_mode == 3:
            s2_len_v0 = max(0, min(actual_s2, (actual_s2 * self.cmp_ratio + cmp_residual - task_used_q + task_q_offset
                            + cbd.dtypes.int32(self.subblock_idx) * self.vec_rows + 0 + 1) // self.cmp_ratio))
        if cbd.dtypes.int32(self.subblock_idx) * self.vec_rows + 0 >= task_active_count:
            s2_len_v0 = 0
        s2_len_v0 = max(0, min(cbd.dtypes.int32(tile_tokens), s2_len_v0 - cbd.dtypes.int32(token_offset)))
        s2_len_v1 = actual_s2
        if self.mask_mode == 3:
            s2_len_v1 = max(0, min(actual_s2, (actual_s2 * self.cmp_ratio + cmp_residual - task_used_q + task_q_offset
                            + cbd.dtypes.int32(self.subblock_idx) * self.vec_rows + 1 + 1) // self.cmp_ratio))
        if cbd.dtypes.int32(self.subblock_idx) * self.vec_rows + 1 >= task_active_count:
            s2_len_v1 = 0
        s2_len_v1 = max(0, min(cbd.dtypes.int32(tile_tokens), s2_len_v1 - cbd.dtypes.int32(token_offset)))
        s2_len_v2 = actual_s2
        if self.mask_mode == 3:
            s2_len_v2 = max(0, min(actual_s2, (actual_s2 * self.cmp_ratio + cmp_residual - task_used_q + task_q_offset
                            + cbd.dtypes.int32(self.subblock_idx) * self.vec_rows + 2 + 1) // self.cmp_ratio))
        if cbd.dtypes.int32(self.subblock_idx) * self.vec_rows + 2 >= task_active_count:
            s2_len_v2 = 0
        s2_len_v2 = max(0, min(cbd.dtypes.int32(tile_tokens), s2_len_v2 - cbd.dtypes.int32(token_offset)))
        collect_candidate_scores = cbd.dtypes.int32(0)
        if self.cache_enabled and cache_task == 1:
            self._score_rows(
                qk_handoff, group_count, "cache", hist, workspace_token_offset, s2_len_v0, s2_len_v1, s2_len_v2)
        else:
            if self.candidate_enabled:
                self._score_rows(qk_handoff, group_count, "candidate")
            elif self.byte_enabled and cache_task == 2:
                self._score_three_byte(
                    qk_handoff, group_count, hist, workspace_token_offset, s2_len_v0, s2_len_v1, s2_len_v2)
            elif stream_hist == 0:
                self._score_rows(qk_handoff, group_count, "plain")
            else:
                self._score_rows(
                    qk_handoff, group_count, "hist", hist, workspace_token_offset, s2_len_v0, s2_len_v1, s2_len_v2)
            if self.candidate_enabled:
                collect_candidate_scores = cbd.dtypes.int32(
                    actual_s2 > self.candidate_topk_count * CANDIDATE_BLOCK_SIZE)
                cand_key_write = self.candidate_key_ub.next_write()
                for row_in_subblock in cbd.range_constexpr(self.vec_rows):
                    local_row = cbd.dtypes.int32(self.subblock_idx * self.vec_rows + row_in_subblock)
                    public_row = cbd.dtypes.int64(public_row_base) + cbd.dtypes.int64(local_row)
                    valid_s2 = actual_s2
                    if self.mask_mode == 3:
                        query_in_batch = (cbd.dtypes.int32(task_q_offset)
                                          + cbd.dtypes.int32(self.subblock_idx) * self.vec_rows
                                          + cbd.dtypes.int32(row_in_subblock))
                        valid_s2 = (actual_s2 * self.cmp_ratio + cmp_residual - task_used_q + query_in_batch + 1
                                    ) // self.cmp_ratio
                        if valid_s2 < 0:
                            valid_s2 = 0
                        if valid_s2 > actual_s2:
                            valid_s2 = actual_s2
                    if local_row >= task_active_count:
                        valid_s2 = 0
                    if collect_candidate_scores:
                        valid_candidate_count = (valid_s2 + CANDIDATE_BLOCK_SIZE - 1) // CANDIDATE_BLOCK_SIZE
                        local_candidate_count = (
                            valid_candidate_count - cbd.dtypes.int32(token_offset) // CANDIDATE_BLOCK_SIZE)
                        if local_candidate_count < 0:
                            local_candidate_count = 0
                        if local_candidate_count > QK_COLUMNS // CANDIDATE_BLOCK_SIZE:
                            local_candidate_count = QK_COLUMNS // CANDIDATE_BLOCK_SIZE
                        partial_target = cbd.dtypes.int32(QK_COLUMNS // CANDIDATE_BLOCK_SIZE)
                        if valid_s2 % CANDIDATE_BLOCK_SIZE != 0:
                            if valid_s2 > cbd.dtypes.int32(token_offset):
                                if valid_s2 < cbd.dtypes.int32(token_offset) + QK_COLUMNS:
                                    partial_target = (valid_s2 - cbd.dtypes.int32(token_offset)) // CANDIDATE_BLOCK_SIZE
                        with cbd.vf(mode="simd"):
                            candidate_count = QK_COLUMNS // CANDIDATE_BLOCK_SIZE
                            candidate_mask16 = reg.update_mask(candidate_count, elem_bits=16)[0]
                            row_offset = row_in_subblock * QK_COLUMNS
                            candidate_max = _gather_candidate_block_maxima(self.score_ub, row_offset, candidate_mask16)
                            candidate_global_idx = reg.varange(0, cbd.dtypes.uint16)
                            candidate_max = reg.vselect(
                                candidate_max, reg.vreinterpret(
                                reg.vdups(65408, cbd.dtypes.uint16, mask=candidate_mask16), cbd.dtypes.bfloat16),
                                cond_mask=reg.vlts(candidate_global_idx, local_candidate_count, mask=candidate_mask16))
                            candidate_max = reg.vselect(
                                reg.vreinterpret(
                                reg.vdups(32640, cbd.dtypes.uint16, mask=candidate_mask16), cbd.dtypes.bfloat16),
                                candidate_max,
                                cond_mask=reg.veqs(candidate_global_idx, partial_target, mask=candidate_mask16))
                            candidate_key = _encode_bf16_sort_key(candidate_max, candidate_mask16)
                            candidate_key = reg.vselect(
                                candidate_key, reg.vdups(0, cbd.dtypes.uint16, mask=candidate_mask16),
                                cond_mask=reg.vlts(
                                reg.varange(0, cbd.dtypes.uint16), local_candidate_count, mask=candidate_mask16))
                            reg.vstore(cand_key_write, row_in_subblock * (QK_COLUMNS // CANDIDATE_BLOCK_SIZE),
                                       candidate_key, candidate_mask16)
                            reg.vmem_bar("vst_vld")
                    if local_row < task_span_count:
                        if token_offset == 0:
                            length = (valid_s2 + CANDIDATE_BLOCK_SIZE - 1) // CANDIDATE_BLOCK_SIZE
                            if length > self.candidate_topk_count:
                                length = cbd.dtypes.int32(self.candidate_topk_count)
                            length_write = self.candidate_length_ub.next_write()
                            with cbd.vf(mode="simd"):
                                mask = reg.update_mask(1, elem_bits=32)[0]
                                reg.vstore(length_write, 0, reg.vdups(length, cbd.dtypes.int32, mask=mask), mask)
                            cbd.mem_copy(cbd.tile_slice(candidate_length_out, (1,), (public_row,)),
                                         self.candidate_length_ub.next_read())
            rows_to_store = task_span_count - cbd.dtypes.int32(self.subblock_idx) * self.vec_rows
            if rows_to_store < 0:
                rows_to_store = 0
            if rows_to_store > self.vec_rows:
                rows_to_store = self.vec_rows
            first_workspace_row = workspace_task_idx * self.work_rows + self.subblock_idx * self.vec_rows
            key_read = self.key_ub.next_read()
            if stream_task:
                self.streaming.capture(key_read, workspace_token_offset)
            else:
                cbd.mem_copy(cbd.tile_slice(key_out[first_workspace_row:, workspace_token_offset:],
                             (self.vec_rows, QK_COLUMNS), (0, 0)), cbd.from_tensor(key_read,
                             layout=cbd.make_layout((cbd.dtypes.int64(rows_to_store), QK_COLUMNS))))
            if self.candidate_enabled:
                cand_key_read = self.candidate_key_ub.next_read()
                if collect_candidate_scores:
                    cbd.mem_copy(
                        cbd.tile_slice(
                        candidate_key_out[first_workspace_row:, workspace_token_offset // CANDIDATE_BLOCK_SIZE:],
                        (self.vec_rows, QK_COLUMNS // CANDIDATE_BLOCK_SIZE), (0, 0)), cbd.from_tensor(cand_key_read,
                        layout=cbd.make_layout((cbd.dtypes.int64(rows_to_store), QK_COLUMNS // CANDIDATE_BLOCK_SIZE))))

    @cbd.jit
    def _store_scored_row(self, score: _ScoredRow, cache: _RowScoreCache, masks: _ScoreMasks):
        score0, score1, row, valid = score
        mode, key_write, hist, workspace_offset = cache
        mask16, zero_hist, reset16 = masks
        score0 = reg.vadds(score0, 0.0, mask=mask16)
        if cbd.const_expr(mode == "candidate"):
            reg.vstore(self.score_ub, row * QK_COLUMNS + 0 * 128, score0, mask16)
        sortable_bits0_0 = _encode_bf16_sort_key(score0, mask16)
        if cbd.const_expr(mode == "cache"):
            reg.vstore(self.full_key_cache, row * CACHE_TOKENS + cbd.dtypes.int32(workspace_offset) + 0 * 128,
                       sortable_bits0_0, mask16)
        else:
            reg.vstore(key_write, row * QK_COLUMNS + 0 * 128, sortable_bits0_0, mask16)
        score1 = reg.vadds(score1, 0.0, mask=mask16)
        if cbd.const_expr(mode == "candidate"):
            reg.vstore(self.score_ub, row * QK_COLUMNS + 1 * 128, score1, mask16)
        sortable_bits0_1 = _encode_bf16_sort_key(score1, mask16)
        if cbd.const_expr(mode == "cache"):
            reg.vstore(self.full_key_cache, row * CACHE_TOKENS + cbd.dtypes.int32(workspace_offset) + 1 * 128,
                       sortable_bits0_1, mask16)
        else:
            reg.vstore(key_write, row * QK_COLUMNS + 1 * 128, sortable_bits0_1, mask16)
        if cbd.const_expr(mode == "hist" or mode == "cache"):
            histogram_low_reg = reg.vselect(zero_hist, reg.vload(hist, row * 512 + 0), cond_mask=reset16)
            histogram_high_reg = reg.vselect(zero_hist, reg.vload(hist, row * 512 + 256), cond_mask=reset16)
            key_high = reg.vshr(sortable_bits0_0, 8, mask=mask16)
            packed_high = reg.vpack(key_high, cbd.dtypes.uint8, part="lower")
            hist_mask = reg.update_mask(max(0, min(128, valid - 0)), elem_bits=8)[0]
            histogram_low_reg = reg.vhistogram_accumulate(histogram_low_reg, packed_high, mask=hist_mask, bin=0)
            histogram_high_reg = reg.vhistogram_accumulate(histogram_high_reg, packed_high, mask=hist_mask, bin=1)
            key_high = reg.vshr(sortable_bits0_1, 8, mask=mask16)
            packed_high = reg.vpack(key_high, cbd.dtypes.uint8, part="lower")
            hist_mask = reg.update_mask(max(0, min(128, valid - 128)), elem_bits=8)[0]
            histogram_low_reg = reg.vhistogram_accumulate(histogram_low_reg, packed_high, mask=hist_mask, bin=0)
            histogram_high_reg = reg.vhistogram_accumulate(histogram_high_reg, packed_high, mask=hist_mask, bin=1)
            reg.vstore(hist, row * 512 + 0, histogram_low_reg, mask16)
            reg.vstore(hist, row * 512 + 256, histogram_high_reg, mask16)

    @cbd.jit
    def _score_rows(self, qk_handoff, group_count, mode, hist=None, workspace_offset=0, valid0=0, valid1=0, valid2=0):
        key_write = None
        if cbd.const_expr(mode != "cache"):
            key_write = self.key_ub.next_write()
        with cbd.vf(mode="simd"):
            zero_hist = None
            reset16 = None
            mask16 = reg.update_mask(128, elem_bits=16)[0]
            if cbd.const_expr(mode == "hist" or mode == "cache"):
                zero_hist = reg.vdups(0, cbd.dtypes.uint16, mask=mask16)
                reset16 = reg.veqs(reg.vdups(cbd.dtypes.int32(workspace_offset < 512), cbd.dtypes.uint16, mask=mask16),
                                   1, mask=mask16)
            (query0_s2_half0_acc_reg, query0_s2_half1_acc_reg, query1_s2_half0_acc_reg, query1_s2_half1_acc_reg,
             query2_s2_half0_acc_reg, query2_s2_half1_acc_reg,
             ) = self._accumulate_scores_vf(qk_handoff, group_count, mask16, False)
            self._store_scored_row(
                _ScoredRow(score0=query0_s2_half0_acc_reg, score1=query0_s2_half1_acc_reg, row=0, valid=valid0),
                _RowScoreCache(mode=mode, key_write=key_write, hist=hist, workspace_offset=workspace_offset),
                _ScoreMasks(mask16=mask16, zero_hist=zero_hist, reset16=reset16))
            self._store_scored_row(
                _ScoredRow(score0=query1_s2_half0_acc_reg, score1=query1_s2_half1_acc_reg, row=1, valid=valid1),
                _RowScoreCache(mode=mode, key_write=key_write, hist=hist, workspace_offset=workspace_offset),
                _ScoreMasks(mask16=mask16, zero_hist=zero_hist, reset16=reset16))
            if cbd.const_expr(self.vec_rows == 3):
                self._store_scored_row(
                    _ScoredRow(score0=query2_s2_half0_acc_reg, score1=query2_s2_half1_acc_reg, row=2, valid=valid2),
                    _RowScoreCache(mode=mode, key_write=key_write, hist=hist, workspace_offset=workspace_offset),
                    _ScoreMasks(mask16=mask16, zero_hist=zero_hist, reset16=reset16))
            reg.vmem_bar("vst_vld")

    @cbd.jit
    def _score_three_byte(self, qk_handoff, group_count, hist, workspace_offset, valid0, valid1, valid2):
        key_write = self.key_ub.next_write()
        with cbd.vf(mode="simd"):
            mask16 = reg.update_mask(128, elem_bits=16)[0]
            zero_hist = reg.vdups(0, cbd.dtypes.uint16, mask=mask16)
            reset16 = reg.veqs(
                reg.vdups(cbd.dtypes.int32(workspace_offset < 512), cbd.dtypes.uint16, mask=mask16), 1, mask=mask16)
            _weight_mask = reg.update_mask(self.n1, elem_bits=32)[0]
            (query0_s2_half0_acc_reg, query0_s2_half1_acc_reg, query1_s2_half0_acc_reg, query1_s2_half1_acc_reg,
             query2_s2_half0_acc_reg, query2_s2_half1_acc_reg,
             ) = self._accumulate_scores_vf(qk_handoff, group_count, mask16, True)
            self._store_byte_score_row(
                _ScoredRow(score0=query0_s2_half0_acc_reg, score1=query0_s2_half1_acc_reg, row=0, valid=valid0),
                _ByteScoreCache(byte_cache=self.byte_cache0, key_write=key_write, hist=hist,
                workspace_offset=workspace_offset), _ScoreMasks(mask16=mask16, zero_hist=zero_hist, reset16=reset16))

            self._store_byte_score_row(
                _ScoredRow(score0=query1_s2_half0_acc_reg, score1=query1_s2_half1_acc_reg, row=1, valid=valid1),
                _ByteScoreCache(byte_cache=self.byte_cache1, key_write=key_write, hist=hist,
                workspace_offset=workspace_offset), _ScoreMasks(mask16=mask16, zero_hist=zero_hist, reset16=reset16))

            self._store_byte_score_row(
                _ScoredRow(score0=query2_s2_half0_acc_reg, score1=query2_s2_half1_acc_reg, row=2, valid=valid2),
                _ByteScoreCache(byte_cache=self.byte_cache2, key_write=key_write, hist=hist,
                workspace_offset=workspace_offset), _ScoreMasks(mask16=mask16, zero_hist=zero_hist, reset16=reset16))

            reg.vmem_bar("vst_vld")


class DmaTopKSelectExactTopK:
    """DMA 候选池使用的精确 TopK 选择工作区。"""

    pool_capacity = DMA_TOPK_SELECT_POOL_CAPACITY

    def __init__(self, original, pool):
        self.original = original
        self.positions = _ub_buffer(pool, cbd.MemLoc.UB, (self.pool_capacity,), cbd.dtypes.uint16)
        self.histogram = _ub_buffer(pool, cbd.MemLoc.UB, (256,), cbd.dtypes.uint16)
        self.carrier = _ub_buffer(pool, cbd.MemLoc.UB, (64,), cbd.dtypes.int32)


class DmaTopKSelectPreprocessor:
    """Filter to one global candidate pool; exact selection is delegated."""

    def __init__(self, original, prefetch=False):
        self.prefetch = bool(prefetch)
        pool = _UbPool()
        self.values = _ub_buffer(pool, cbd.MemLoc.UB, (DMA_TOPK_SELECT_POOL_CAPACITY,), cbd.dtypes.uint16)
        self.global_indices = _ub_buffer(pool, cbd.MemLoc.UB, (DMA_TOPK_SELECT_POOL_CAPACITY,), cbd.dtypes.int32)
        self.hits_positions = None
        self.page_map = _ub_buffer(pool, cbd.MemLoc.UB, (1024,), cbd.dtypes.int32)
        self.filter_counts = _ub_buffer(pool, cbd.MemLoc.UB, (32,), cbd.dtypes.uint32)
        self.topk = DmaTopKSelectExactTopK(original, pool)
        self.hits_positions = self.topk.positions
        self.selected_indices = _ub_buffer(pool, cbd.MemLoc.UB, (DMA_TOPK_SELECT_TOPK,), cbd.dtypes.uint16)
        self.selected_values = _ub_buffer(pool, cbd.MemLoc.UB, (DMA_TOPK_SELECT_TOPK,), cbd.dtypes.uint16)
        self.selected_global_indices = _ub_buffer(pool, cbd.MemLoc.UB, (DMA_TOPK_SELECT_TOPK,), cbd.dtypes.int32)
        self.threshold = _ub_buffer(pool, cbd.MemLoc.UB, (16,), cbd.dtypes.uint16)
        self.output_indices = _ub_ring_buffer(pool, cbd.MemLoc.UB, (1, DMA_TOPK_SELECT_TOPK), cbd.dtypes.int32)
        depth = 2 if self.prefetch else 1
        input_base = (max((end for _, end in pool.regions)) + 127) // 128 * 128
        self.input_slots = _ub_ring_buffer(
            pool, cbd.MemLoc.UB, (1, DMA_TOPK_SELECT_GROUP_SIZE), cbd.dtypes.uint16, depth=depth, addr=input_base)
        self.output_bits = original.output_value_bits_stage
        self.ub_end = max(end for _, end in pool.regions)
        assert self.ub_end <= 225280, self.ub_end

    # 在当前 VF 内过滤一组输入并压缩相对位置；调用方保留分组和同步边界。
    @cbd.jit
    def _filter_group_vf(self, source, start, count, threshold, position_base):
        cursor = reg.vsqueeze_and_storeunalign_init(self.hits_positions)
        for chunk in cbd.range((count + 127) // 128, unroll=1):
            mask = reg.update_mask(count - chunk * 128, elem_bits=16)[0]
            keep = reg.vgt(reg.vload(source, start + chunk * 128), threshold, mask=mask)
            positions = reg.varange(chunk * 128, cbd.dtypes.uint16)
            reg.vsqueeze_and_storeunalign(self.hits_positions, position_base, positions, cursor, mask=keep)
        reg.vsqueeze_and_storeunalign_finalize(self.hits_positions, position_base, cursor)

    # 将筛选命中值及其原始位置追加到候选池。
    @cbd.jit
    def _append(self, source, start, global_base, selected_count, target, position_base=0):
        with cbd.vf(mode="simd"):
            full16 = reg.update_mask(128, elem_bits=16)[0]
            zero = reg.vdups(0, cbd.dtypes.uint16, mask=full16)
            for chunk in cbd.range((selected_count + 127) // 128, unroll=1):
                mask = reg.update_mask(selected_count - chunk * 128, elem_bits=16)[0]
                positions = reg.vload(self.hits_positions, position_base + chunk * 128)
                values = reg.vgather(source, reg.vadds(positions, start, mask=mask), mask=mask)
                reg.vstore(self.values, target + chunk * 128, reg.vselect(values, zero, cond_mask=mask), full16)
            full32 = reg.update_mask(64, elem_bits=32)[0]
            for chunk in cbd.range((selected_count + 127) // 128 * 2, unroll=1):
                mask = reg.update_mask(selected_count - chunk * 64, elem_bits=32)[0]
                positions = reg.vunpack(
                    reg.vload(self.hits_positions, position_base + chunk * 64), cbd.dtypes.uint32, part="lower")
                indices = reg.vadds(reg.vreinterpret(positions, cbd.dtypes.int32), global_base, mask=mask)
                reg.vstore(self.global_indices, target + chunk * 64,
                           reg.vselect(indices, reg.vdups(-1, cbd.dtypes.int32, mask=full32), cond_mask=mask), full32)
            reg.vmem_bar("vst_vld")

    # 将逻辑页号映射到伪随机访问的物理页号。
    @cbd.jit
    def _physical_page(self, logical_page, length, seed0, seed1):
        """TopKSelect's page permutation; seed is derived from this query's input."""
        num_pages = (length + DMA_TOPK_SELECT_PAGE_SIZE - 1) // DMA_TOPK_SELECT_PAGE_SIZE
        start = logical_page * DMA_TOPK_SELECT_PAGE_SIZE
        count = length - start
        if count > DMA_TOPK_SELECT_PAGE_SIZE:
            count = cbd.dtypes.int64(DMA_TOPK_SELECT_PAGE_SIZE)
        if True:
            if num_pages > 2:
                if logical_page == 1:
                    start = (length - DMA_TOPK_SELECT_PAGE_SIZE + 127) // 128 * 128
                    count = length - start
                elif logical_page == num_pages - 1:
                    start = (num_pages - 2) * DMA_TOPK_SELECT_PAGE_SIZE
                    tail_start = (length - DMA_TOPK_SELECT_PAGE_SIZE + 127) // 128 * 128
                    count = tail_start - start
                else:
                    size = cbd.dtypes.uint32(num_pages - 2)
                    value = cbd.dtypes.uint32(logical_page)
                    if logical_page >= 2:
                        value = cbd.dtypes.uint32(logical_page - 1)
                    if num_pages > 256:
                        value = (value + seed0) % size
                    else:
                        value = (value * cbd.dtypes.uint32(65537) + seed0) % size
                    if value <= seed1:
                        value = seed1 - value
                    else:
                        value = size + seed1 - value
                    page = cbd.dtypes.uint32(0)
                    if num_pages > 256:
                        page = (value + seed1) % size
                    else:
                        page = (value * cbd.dtypes.uint32(65521) + seed1) % size
                    start = cbd.dtypes.int64(page) * DMA_TOPK_SELECT_PAGE_SIZE
                    count = cbd.dtypes.int64(DMA_TOPK_SELECT_PAGE_SIZE)
        return (start, count)

    # 在 VF 内计算页号映射所需的取模。
    @cbd.jit
    def _mod_pages_vf(self, value, size, mask):
        denominator = reg.vdups(size, cbd.dtypes.uint32, mask=mask)
        value_f = reg.vcast(reg.vreinterpret(value, cbd.dtypes.int32), cbd.dtypes.float32, mask=mask)
        denominator_f = reg.vcast(reg.vreinterpret(denominator, cbd.dtypes.int32), cbd.dtypes.float32, mask=mask)
        quotient_i = reg.vcast(reg.vdiv(value_f, denominator_f, mask=mask, precision_mode=True), cbd.dtypes.int32,
                               mask=mask, rounding="rz")
        quotient = reg.vreinterpret(quotient_i, cbd.dtypes.uint32)
        product = reg.vmul(quotient, denominator, mask=mask)
        remainder = reg.vsub(value, product, mask=mask)
        remainder = reg.vselect(
            reg.vadd(remainder, denominator, mask=mask), remainder, cond_mask=reg.vgt(product, value, mask=mask))
        remainder = reg.vselect(reg.vsub(remainder, denominator, mask=mask), remainder,
                                cond_mask=reg.vge(remainder, denominator, mask=mask))
        return remainder

    @cbd.jit
    def _page_offsets_vf(self, logical, length, num_pages, seed0, seed1, mask):
        offsets = reg.vmuls(logical, DMA_TOPK_SELECT_PAGE_SIZE, mask=mask)
        if num_pages > 2:
            value = reg.vselect(
                logical, reg.vadds(logical, 4294967295, mask=mask), cond_mask=reg.veqs(logical, 0, mask=mask))
            if num_pages > 256:
                value = reg.vadds(value, seed0, mask=mask)
            else:
                value = reg.vadds(reg.vmuls(value, 65537, mask=mask), seed0, mask=mask)
            value = self._mod_pages_vf(value, cbd.dtypes.uint32(num_pages - 2), mask)
            pivot = reg.vdups(seed1, cbd.dtypes.uint32, mask=mask)
            reflected = reg.vsub(pivot, value, mask=mask)
            value = reg.vselect(reflected, reg.vadds(reflected, cbd.dtypes.uint32(num_pages - 2), mask=mask),
                                cond_mask=reg.vge(pivot, value, mask=mask))
            if num_pages > 256:
                value = reg.vadds(value, seed1, mask=mask)
            else:
                value = reg.vadds(reg.vmuls(value, 65521, mask=mask), seed1, mask=mask)
            value = self._mod_pages_vf(value, cbd.dtypes.uint32(num_pages - 2), mask)
            offsets = reg.vmuls(value, DMA_TOPK_SELECT_PAGE_SIZE, mask=mask)
            offsets = reg.vselect(reg.vdups(cbd.dtypes.uint32((length - DMA_TOPK_SELECT_PAGE_SIZE + 127) // 128 * 128),
                                  cbd.dtypes.uint32, mask=mask), offsets, cond_mask=reg.veqs(logical, 1, mask=mask))
            offsets = reg.vselect(
                reg.vdups(cbd.dtypes.uint32((num_pages - 2) * DMA_TOPK_SELECT_PAGE_SIZE), cbd.dtypes.uint32, mask=mask),
                offsets, cond_mask=reg.veqs(logical, cbd.dtypes.uint32(num_pages - 1), mask=mask))
        return offsets

    @cbd.jit
    def _init_page_map(self, length, seed0, seed1):
        num_pages = (length + DMA_TOPK_SELECT_PAGE_SIZE - 1) // DMA_TOPK_SELECT_PAGE_SIZE
        with cbd.vf(mode="simd"):
            for chunk in cbd.range((min(num_pages, 1024) + 63) // 64, unroll=1):
                mask = reg.update_mask(min(num_pages, 1024) - chunk * 64, elem_bits=32)[0]
                logical = reg.varange(chunk * 64, cbd.dtypes.uint32)
                offsets = self._page_offsets_vf(logical, length, num_pages, seed0, seed1, mask)
                reg.vstore(self.page_map, chunk * 64, reg.vreinterpret(offsets, cbd.dtypes.int32), mask)
            reg.vmem_bar("vst_vld")

    @cbd.jit
    def _load_pages(self, gm_keys, row, logical_begin, page_limit, length, seed0, seed1):
        """Pack up to four physical pages into one double-buffered scan block."""
        slot = self.input_slots.next_write()
        num_pages = (length + DMA_TOPK_SELECT_PAGE_SIZE - 1) // DMA_TOPK_SELECT_PAGE_SIZE
        for page in cbd.range(page_limit, unroll=1):
            logical_page = logical_begin + page
            if logical_page < num_pages:
                offset = cbd.dtypes.int64(0)
                if logical_page < 1024:
                    offset = cbd.dtypes.int64(self.page_map[logical_page])
                else:
                    offset, _page_count = self._physical_page(logical_page, length, seed0, seed1)
                count = cbd.dtypes.int64(DMA_TOPK_SELECT_PAGE_SIZE)
                if logical_page == 1:
                    count = length - (length - DMA_TOPK_SELECT_PAGE_SIZE + 127) // 128 * 128
                elif logical_page == num_pages - 1:
                    count = (length - DMA_TOPK_SELECT_PAGE_SIZE + 127) // 128 * 128 - (num_pages - 2
                             ) * DMA_TOPK_SELECT_PAGE_SIZE
                if count == DMA_TOPK_SELECT_PAGE_SIZE:
                    cbd.mem_copy(
                        cbd.tile_slice(slot, (1, DMA_TOPK_SELECT_PAGE_SIZE), (0, page)),
                        cbd.tile_slice(gm_keys[row:row + 1, offset:], (1, DMA_TOPK_SELECT_PAGE_SIZE), (0, 0)))
                else:
                    cbd.mem_copy(slot[0:1, page * DMA_TOPK_SELECT_PAGE_SIZE:page * DMA_TOPK_SELECT_PAGE_SIZE + count],
                                 gm_keys[row:row + 1, offset:offset + count])

    @cbd.jit
    def _seed(self, source, start, count, global_base, target):
        with cbd.vf(mode="simd"):
            mask16 = reg.update_mask(128, elem_bits=16)[0]
            for chunk in cbd.range((count + 127) // 128, unroll=1):
                mask16 = reg.update_mask(count - chunk * 128, elem_bits=16)[0]
                reg.vstore(self.values, target + chunk * 128, reg.vload(source, start + chunk * 128), mask16)
            mask32 = reg.update_mask(64, elem_bits=32)[0]
            for chunk in cbd.range((count + 63) // 64, unroll=1):
                mask32 = reg.update_mask(count - chunk * 64, elem_bits=32)[0]
                reg.vstore(self.global_indices, target + chunk * 64,
                           reg.varange(global_base + chunk * 64, cbd.dtypes.int32), mask32)
            reg.vmem_bar("vst_vld")

    @cbd.jit
    def compact(self, count):
        with cbd.vf(mode="simd"):
            self.topk.original._find_indices_vf(
                self.values, count, self.topk.positions, self.topk.histogram, self.topk.carrier, self.threshold)
            reg.vmem_bar("vst_vld")
            mask16 = reg.update_mask(128, elem_bits=16)[0]
            for chunk in cbd.range(DMA_TOPK_SELECT_TOPK // 128, unroll=1):
                positions = reg.vload(self.topk.positions, chunk * 128)
                reg.vstore(self.selected_values, chunk * 128, reg.vgather(self.values, positions, mask=mask16), mask16)
            mask32 = reg.update_mask(64, elem_bits=32)[0]
            for chunk in cbd.range(DMA_TOPK_SELECT_TOPK // 64, unroll=1):
                positions = reg.vunpack(reg.vload(self.topk.positions, chunk * 64), cbd.dtypes.uint32, part="lower")
                reg.vstore(self.selected_global_indices, chunk * 64,
                           reg.vgather(self.global_indices, positions, mask=mask32), mask32)
            reg.vmem_bar("vst_vld")
            for chunk in cbd.range(DMA_TOPK_SELECT_TOPK // 128, unroll=1):
                reg.vstore(self.values, chunk * 128, reg.vload(self.selected_values, chunk * 128), mask16)
            for chunk in cbd.range(DMA_TOPK_SELECT_TOPK // 64, unroll=1):
                reg.vstore(self.global_indices, chunk * 64, reg.vload(self.selected_global_indices, chunk * 64), mask32)
            reg.vmem_bar("vst_vld")

    @cbd.jit
    def finish_indices(self, count, gm_indices, index_base, gm_bits, need_values, length, seed0, seed1):
        out = self.output_indices.next_write()
        with cbd.vf(mode="simd"):
            self.topk.original._find_indices_vf(
                self.values, count, self.topk.positions, self.topk.histogram, self.topk.carrier)
            reg.vmem_bar("vst_vld")
            mask32 = reg.update_mask(64, elem_bits=32)[0]
            for chunk in cbd.range(DMA_TOPK_SELECT_TOPK // 64, unroll=1):
                positions = reg.vunpack(reg.vload(self.topk.positions, chunk * 64), cbd.dtypes.uint32, part="lower")
                virtual = reg.vgather(self.global_indices, positions, mask=mask32)
                page = reg.vshr(reg.vreinterpret(virtual, cbd.dtypes.uint32), DMA_TOPK_SELECT_PAGE_BITS, mask=mask32)
                within = reg.vbitwise_and(
                    virtual, reg.vdups(DMA_TOPK_SELECT_PAGE_SIZE - 1, cbd.dtypes.int32, mask=mask32), mask=mask32)
                num_pages = (length + DMA_TOPK_SELECT_PAGE_SIZE - 1) // DMA_TOPK_SELECT_PAGE_SIZE
                page_offset = reg.vdups(0, cbd.dtypes.int32, mask=mask32)
                if num_pages <= 1024:
                    page_offset = reg.vgather(self.page_map, page, mask=mask32)
                else:
                    page_offset = reg.vreinterpret(
                        self._page_offsets_vf(page, length, num_pages, seed0, seed1, mask32), cbd.dtypes.int32)
                physical = reg.vadd(page_offset, within, mask=mask32)
                reg.vstore(out, chunk * 64, reg.vadds(physical, index_base, mask=mask32), mask32)
            reg.vmem_bar("vst_vld")
        cbd.mem_copy(gm_indices, self.output_indices.next_read())
        if need_values != 0:
            out = self.output_bits.next_write()
            with cbd.vf(mode="simd"):
                mask = reg.update_mask(128, elem_bits=16)[0]
                for chunk in cbd.range(DMA_TOPK_SELECT_TOPK // 128, unroll=1):
                    positions = reg.vload(self.topk.positions, chunk * 128)
                    keys = reg.vgather(self.values, positions, mask=mask)
                    positive = reg.vges(keys, 32768, mask=mask)
                    bits = reg.vselect(
                        reg.vbitwise_xor(keys, reg.vdups(0x8000, cbd.dtypes.uint16, mask=mask), mask=mask),
                        reg.vbitwise_xor(keys, reg.vdups(0xFFFF, cbd.dtypes.uint16, mask=mask), mask=mask),
                        cond_mask=positive)
                    reg.vstore(out, chunk * 128, bits, mask)
                reg.vmem_bar("vst_vld")
            cbd.mem_copy(gm_bits, self.output_bits.next_read())

    # 在同一个 VF 内完成一批四组阈值过滤。
    @cbd.jit
    def _filter_batch(self, source, start, count):
        with cbd.vf(mode="simd"):
            full = reg.update_mask(128, elem_bits=16)[0]
            threshold = reg.vdup(reg.vload(self.threshold, 0), mask=full)
            for group in cbd.range((count + DMA_TOPK_SELECT_GROUP_SIZE - 1) // DMA_TOPK_SELECT_GROUP_SIZE, unroll=1):
                group_count = count - group * DMA_TOPK_SELECT_GROUP_SIZE
                if group_count > DMA_TOPK_SELECT_GROUP_SIZE:
                    group_count = cbd.dtypes.int64(DMA_TOPK_SELECT_GROUP_SIZE)
                self._filter_group_vf(source, start + group * DMA_TOPK_SELECT_GROUP_SIZE, group_count, threshold,
                                      group * DMA_TOPK_SELECT_GROUP_SIZE)
            reg.vmem_bar("vst_vld")

    @cbd.jit
    def preprocess(self, gm_keys, length, row):
        num_pages = (length + DMA_TOPK_SELECT_PAGE_SIZE - 1) // DMA_TOPK_SELECT_PAGE_SIZE
        low = cbd.dtypes.uint32(gm_keys[row, 0])
        high = cbd.dtypes.uint32(gm_keys[row, 1])
        seed0 = (low ^ cbd.dtypes.uint32(length)) % cbd.dtypes.uint32(65536)
        seed1 = ((high ^ cbd.dtypes.uint32(length) // cbd.dtypes.uint32(65536)) % cbd.dtypes.uint32(65536)
                 % cbd.dtypes.uint32(max(num_pages - 2, 1)))
        self._init_page_map(length, seed0, seed1)
        self._load_pages(gm_keys, row, 0, 2, length, seed0, seed1)
        source = self.input_slots.next_read()
        count1 = length - (length - DMA_TOPK_SELECT_PAGE_SIZE + 127) // 128 * 128
        self._seed(source, 0, DMA_TOPK_SELECT_PAGE_SIZE, 0, 0)
        self._seed(source, DMA_TOPK_SELECT_PAGE_SIZE, count1, DMA_TOPK_SELECT_PAGE_SIZE, DMA_TOPK_SELECT_PAGE_SIZE)
        self.compact(DMA_TOPK_SELECT_PAGE_SIZE + count1)
        pool_used_elements = cbd.dtypes.int64(DMA_TOPK_SELECT_TOPK)
        stable_pages = num_pages - 2
        batches = (stable_pages + 3) // 4
        self._load_pages(gm_keys, row, 2, 4, length, seed0, seed1)
        for block in cbd.range(batches, unroll=1):
            logical_begin = 2 + block * 4
            source = self.input_slots.next_read()
            if logical_begin + 4 < num_pages:
                self._load_pages(gm_keys, row, logical_begin + 4, 4, length, seed0, seed1)
            pages = num_pages - logical_begin
            if pages > 4:
                pages = cbd.dtypes.int64(4)
            count = pages * DMA_TOPK_SELECT_PAGE_SIZE
            if logical_begin + pages == num_pages:
                tail = (length - DMA_TOPK_SELECT_PAGE_SIZE + 127) // 128 * 128 - (num_pages - 2
                        ) * DMA_TOPK_SELECT_PAGE_SIZE
                count = (pages - 1) * DMA_TOPK_SELECT_PAGE_SIZE + tail
            self._filter_batch(source, 0, count)
            selected_count = cbd.dtypes.int64(cbd.get_squeeze_status()) // 2
            self._append(source, 0, logical_begin * DMA_TOPK_SELECT_PAGE_SIZE, selected_count, pool_used_elements, 0)
            pool_used_elements += (
                (selected_count + POOL_ALIGNMENT_ELEMENTS - 1) // POOL_ALIGNMENT_ELEMENTS * POOL_ALIGNMENT_ELEMENTS)
            if pool_used_elements > DMA_TOPK_SELECT_COMPACT_LIMIT and block + 1 < batches:
                self.compact(pool_used_elements)
                pool_used_elements = cbd.dtypes.int64(DMA_TOPK_SELECT_TOPK)
        return pool_used_elements, seed0, seed1

    @cbd.jit
    def select_row(self, gm_keys, workspace_row, length, gm_indices, gm_bits, index_base, need_values):
        candidate_count, seed0, seed1 = self.preprocess(gm_keys, length, workspace_row)
        self.finish_indices(candidate_count, gm_indices, index_base, gm_bits, need_values, length, seed0, seed1)


class StreamingLdTopK:
    """Private CV-live workspace: exact local TopK with online filtering."""

    def __init__(self, original):
        self.original = original
        self.root_arena = _ub_buffer(
            _UbPool(), cbd.MemLoc.UB, (STREAM_ARENA_OFFSET + STREAM_ARENA_BYTES,), cbd.dtypes.uint8, addr=0)
        self.arena = cbd.from_tensor(self.root_arena, dtype=cbd.dtypes.uint8, offset=STREAM_ARENA_OFFSET,
                                     layout=cbd.make_layout((STREAM_ARENA_BYTES,)))
        self.values = cbd.from_tensor(
            self.arena, dtype=cbd.dtypes.uint16, offset=0, layout=cbd.make_layout((3, STREAM_POOL_TOKENS)))
        self.indices = cbd.from_tensor(self.arena, dtype=cbd.dtypes.uint16, offset=STREAM_INDICES_OFFSET,
                                       layout=cbd.make_layout((3, STREAM_POOL_TOKENS)))
        self.positions = cbd.from_tensor(self.arena, dtype=cbd.dtypes.uint16, offset=STREAM_POSITIONS_OFFSET,
                                         layout=cbd.make_layout((STREAM_POOL_TOKENS,)))
        self.histogram = cbd.from_tensor(
            self.arena, dtype=cbd.dtypes.uint16, offset=STREAM_HISTOGRAM_OFFSET, layout=cbd.make_layout((256,)))
        self.carrier = cbd.from_tensor(
            self.arena, dtype=cbd.dtypes.int32, offset=STREAM_CARRIER_OFFSET, layout=cbd.make_layout((64,)))
        self.thresholds = cbd.from_tensor(
            self.arena, dtype=cbd.dtypes.uint16, offset=STREAM_THRESHOLDS_OFFSET, layout=cbd.make_layout((3, 16)))
        self.counts = cbd.from_tensor(
            self.arena, dtype=cbd.dtypes.int32, offset=STREAM_COUNTS_OFFSET, layout=cbd.make_layout((3, 8)))
        self.packed = cbd.from_tensor(self.arena, dtype=cbd.dtypes.uint16, offset=STREAM_PACKED_OFFSET,
                                      layout=cbd.make_layout((STREAM_PAGE_TOKENS,)))
        self.tmp_values = cbd.from_tensor(
            self.arena, dtype=cbd.dtypes.uint16, offset=STREAM_TMP_VALUES_OFFSET, layout=cbd.make_layout((512,)))
        self.tmp_indices = cbd.from_tensor(
            self.arena, dtype=cbd.dtypes.uint16, offset=STREAM_TMP_INDICES_OFFSET, layout=cbd.make_layout((512,)))
        self.stage = cbd.from_tensor(self.arena, dtype=cbd.dtypes.uint16, offset=STREAM_STAGE_OFFSET,
                                     layout=cbd.make_layout((3, STREAM_PAGE_TOKENS)))
        self.out_indices = original.output_idx_stage
        self.out_bits = original.output_value_bits_stage

    @cbd.jit
    def reset(self):
        with cbd.vf(mode="simd"):
            m32 = reg.update_mask(24, elem_bits=32)[0]
            reg.vstore(self.counts, 0, reg.vdups(0, cbd.dtypes.int32, mask=m32), m32)
            m16 = reg.update_mask(48, elem_bits=16)[0]
            reg.vstore(self.thresholds, 0, reg.vdups(0, cbd.dtypes.uint16, mask=m16), m16)
            reg.vmem_bar("vst_vld")

    @cbd.jit
    def compact(self, row, count):
        vals = cbd.tile_slice(self.values, (1, STREAM_POOL_TOKENS), (row, 0))
        ids = cbd.tile_slice(self.indices, (1, STREAM_POOL_TOKENS), (row, 0))
        threshold = cbd.tile_slice(self.thresholds, (1, 16), (row, 0))
        self.original._find_indices(vals, count, self.positions, self.histogram, self.carrier, threshold)
        with cbd.vf(mode="simd"):
            m16 = reg.update_mask(128, elem_bits=16)[0]
            for c in cbd.range(4, unroll=1):
                pos = reg.vload(self.positions, c * 128)
                reg.vstore(self.tmp_values, c * 128, reg.vgather(vals, pos, mask=m16), m16)
            for c in cbd.range(4, unroll=1):
                pos = reg.vload(self.positions, c * 128)
                reg.vstore(self.tmp_indices, c * 128, reg.vgather(ids, pos, mask=m16), m16)
            reg.vmem_bar("vst_vld")
        with cbd.vf(mode="simd"):
            m16 = reg.update_mask(128, elem_bits=16)[0]
            for c in cbd.range(4, unroll=1):
                reg.vstore(vals, c * 128, reg.vload(self.tmp_values, c * 128), m16)
            for c in cbd.range(4, unroll=1):
                reg.vstore(ids, c * 128, reg.vload(self.tmp_indices, c * 128), m16)
            reg.vmem_bar("vst_vld")

    @cbd.jit
    def capture(self, source, offset):
        with cbd.vf(mode="simd"):
            mask = reg.update_mask(128, elem_bits=16)[0]
            for row in cbd.range(3, unroll=1):
                for c in cbd.range(2, unroll=1):
                    reg.vstore(self.stage, row * STREAM_PAGE_TOKENS + offset % STREAM_PAGE_TOKENS + c * 128,
                               reg.vload(source, row * 256 + c * 128), mask)
            reg.vmem_bar("vst_vld")

    @cbd.jit
    def mask_tail(self, offset, v0, v1, v2):
        with cbd.vf(mode="simd"):
            mask = reg.update_mask(128, elem_bits=16)[0]
            zero = reg.vdups(0, cbd.dtypes.uint16, mask=mask)
            for row in cbd.range_constexpr(3):
                valid = v0 if row == 0 else v1 if row == 1 else v2
                # Clamp before the uint16 comparison can wrap a full-sequence remainder.
                valid = max(0, min(TILE_N, valid))
                for c in cbd.range(2, unroll=1):
                    pos = row * STREAM_PAGE_TOKENS + offset % STREAM_PAGE_TOKENS + c * 128
                    good = reg.vlts(reg.varange(c * 128, cbd.dtypes.uint16), valid, mask=mask)
                    reg.vstore(self.stage, pos, reg.vselect(reg.vload(self.stage, pos), zero, cond_mask=good), mask)
            reg.vmem_bar("vst_vld")

    @cbd.jit
    def process(self, offset, total, c0, c1, c2):
        if (offset + 256) % STREAM_PAGE_TOKENS == 0:
            c0, c1, c2 = self.consume(self.stage, offset - (STREAM_PAGE_TOKENS - 256), total, c0, c1, c2)
        return (c0, c1, c2)

    @cbd.jit
    def consume(self, source, offset, total, c0, c1, c2):
        for row in cbd.range(3, unroll=1):
            count = c0
            if row == 1:
                count = c1
            elif row == 2:
                count = c2
            selected_count = cbd.dtypes.int64(STREAM_PAGE_TOKENS)
            if offset >= STREAM_POOL_TOKENS:
                with cbd.vf(mode="simd"):
                    mask = reg.update_mask(128, elem_bits=16)[0]
                    threshold = reg.vdup(reg.vload(self.thresholds, row * 16), mask=mask)
                    cursor = reg.vsqueeze_and_storeunalign_init(self.packed)
                    for c in cbd.range(32, unroll=1):
                        keep = reg.vgt(reg.vload(source, row * STREAM_PAGE_TOKENS + c * 128), threshold, mask=mask)
                        reg.vsqueeze_and_storeunalign(
                            self.packed, 0, reg.varange(c * 128, cbd.dtypes.uint16), cursor, mask=keep)
                    reg.vsqueeze_and_storeunalign_finalize(self.packed, 0, cursor)
                    reg.vmem_bar("vst_vld")
                cbd.ops.sync.vec_sync_notify(cbd.PIPE.V, cbd.PIPE.S, 6)
                cbd.ops.sync.vec_sync_wait(cbd.PIPE.V, cbd.PIPE.S, 6)
                selected_count = cbd.dtypes.int64(cbd.get_squeeze_status()) // 2
            else:
                with cbd.vf(mode="simd"):
                    mask = reg.update_mask(128, elem_bits=16)[0]
                    for c in cbd.range(32, unroll=1):
                        reg.vstore(self.packed, c * 128, reg.varange(c * 128, cbd.dtypes.uint16), mask)
                    reg.vmem_bar("vst_vld")
            with cbd.vf(mode="simd"):
                for c in cbd.range((selected_count + 127) // 128, unroll=1):
                    mask = reg.update_mask(selected_count - c * 128, elem_bits=16)[0]
                    pos = reg.vload(self.packed, c * 128)
                    value = reg.vgather(source, reg.vadds(pos, row * STREAM_PAGE_TOKENS, mask=mask), mask=mask)
                    full = reg.update_mask(128, elem_bits=16)[0]
                    reg.vstore(self.values, row * STREAM_POOL_TOKENS + count + c * 128,
                               reg.vselect(value, reg.vdups(0, cbd.dtypes.uint16, mask=full), cond_mask=mask), full)
                for c in cbd.range((selected_count + 127) // 128, unroll=1):
                    mask = reg.update_mask(selected_count - c * 128, elem_bits=16)[0]
                    pos = reg.vload(self.packed, c * 128)
                    ids = reg.vadds(pos, offset, mask=mask)
                    full = reg.update_mask(128, elem_bits=16)[0]
                    reg.vstore(
                        self.indices, row * STREAM_POOL_TOKENS + count + c * 128,
                        reg.vselect(ids, reg.vdups(UINT16_ALL_BITS, cbd.dtypes.uint16, mask=full), cond_mask=mask),
                        full)
                reg.vmem_bar("vst_vld")
            count += (
                (selected_count + POOL_ALIGNMENT_ELEMENTS - 1) // POOL_ALIGNMENT_ELEMENTS * POOL_ALIGNMENT_ELEMENTS)
            pool_needs_compaction = offset >= STREAM_POOL_TOKENS and count >= STREAM_PAGE_TOKENS
            if offset == STREAM_PAGE_TOKENS or pool_needs_compaction or offset + STREAM_PAGE_TOKENS >= total:
                self.compact(row, count)
                count = cbd.dtypes.int64(512)
            if row == 0:
                c0 = count
            elif row == 1:
                c1 = count
            else:
                c2 = count
        return (c0, c1, c2)

    @cbd.jit
    def emit(self, row, gm_indices, gm_bits, base):
        oi = self.out_indices.next_write()
        ov = self.out_bits.next_write()
        with cbd.vf(mode="simd"):
            m32 = reg.update_mask(64, elem_bits=32)[0]
            for c in cbd.range(8, unroll=1):
                reg.vstore(oi, c * 64, reg.vadds(reg.vreinterpret(reg.vunpack(
                           reg.vload(self.indices, row * STREAM_POOL_TOKENS + c * 64), cbd.dtypes.uint32,
                           part="lower"), cbd.dtypes.int32), base, mask=m32), m32)
            m16 = reg.update_mask(128, elem_bits=16)[0]
            for c in cbd.range(4, unroll=1):
                key = reg.vload(self.values, row * STREAM_POOL_TOKENS + c * 128)
                bit = _decode_bf16_sort_key(key, m16)
                reg.vstore(ov, c * 128, bit, m16)
            reg.vmem_bar("vst_vld")
        cbd.mem_copy(gm_indices, self.out_indices.next_read())
        cbd.mem_copy(gm_bits, self.out_bits.next_read())


class QliFusedKernel:
    def __init__(self, topk, candidate_enabled, candidate_topk, mask_mode, cmp_ratio, has_cu_seqlens_q, has_seqused_q,
                 has_seqused_k, has_block_table, key_copy_rows, pa_block_size, n1, query_rows, metadata,
                 output_offset_address, return_values, streaming_mode=False, tnd_layout=False, rank=None):
        self.streaming_mode = bool(streaming_mode)
        self.tnd_layout = bool(tnd_layout)
        self.ub_pool = _UbPool()
        self.output_offset_address = output_offset_address
        self.metadata = metadata
        self.return_values = return_values
        self.need_topk_values = _need_topk_values(metadata, return_values)
        self.n1 = int(n1)
        self.query_rows = int(query_rows)
        self.vec_rows = int(query_rows) // 2
        self.tile_m = ceil_div(int(n1) * int(query_rows) // 2, 16) * 32
        self.topk_count = topk if rank is None else rank
        self.topk_capacity = topk
        self.cache_enabled = not candidate_enabled and topk == CACHED_TOPK_COUNT and rank is None and self.tile_m <= 192
        self.candidate_enabled = bool(candidate_enabled)
        self.candidate_topk_count = int(candidate_topk)
        self.mask_mode = mask_mode
        self.cmp_ratio = cmp_ratio
        self.has_cu_seqlens_q = has_cu_seqlens_q
        self.has_seqused_q = has_seqused_q
        self.has_seqused_k = has_seqused_k
        self.has_block_table = has_block_table
        self.qk_slot0 = _ub_buffer(
            self.ub_pool, cbd.MemLoc.UB, (self.tile_m, 128), cbd.dtypes.bfloat16, stride=(256, 1), addr=0)
        self.qk_slot1 = _ub_buffer(
            self.ub_pool, cbd.MemLoc.UB, (self.tile_m, 128), cbd.dtypes.bfloat16, stride=(256, 1), addr=256)
        self.cube = (QliTndCube if self.tnd_layout else QliCube)(key_copy_rows, pa_block_size, n1, query_rows)
        topk_trunk_len = TOPK_TRUNK_LEN if self.cache_enabled else STREAM_TOPK_TRUNK_LEN
        # Leave room for independent Candidate output stages with 8K Sparse history.
        if self.candidate_enabled and ceil_div(topk, 256) * 256 == 8192:
            topk_trunk_len = STREAM_TOPK_TRUNK_LEN // 2
        if self.candidate_enabled:
            # A single radix pass avoids materializing and reselecting a TopK
            # history. Both uint16 arrays must fit around the live CV histogram.
            history = ceil_div(max(self.topk_capacity, self.candidate_topk_count), 256) * 256
            hist_start = self.tile_m * QK_ROW_BYTES + HISTOGRAM_AFTER_QK_BYTES
            hist_end = hist_start + self.query_rows * QK_ROW_BYTES
            history_bytes = 2 * history * (2 + 4)
            output_bytes = (self.topk_capacity + self.candidate_topk_count) * (2 + 4) + 4 * UB_ALIGNMENT_BYTES
            available = min(hist_start, TOPK_HISTOGRAM_UB_OFFSET - hist_end - history_bytes - output_bytes)
            if 2 * (history + 2 * STREAM_TOPK_TRUNK_LEN) <= available:
                topk_trunk_len = 2 * STREAM_TOPK_TRUNK_LEN
        self.topk_workspace = QliRawTopKWorkspace(
            topk_trunk_len, max(topk, self.candidate_topk_count if self.candidate_enabled else 1),
            pipelined=self.cache_enabled, live_histogram=(CACHED_HISTOGRAM_UB_OFFSET
            if self.cache_enabled else self.tile_m * QK_ROW_BYTES + HISTOGRAM_AFTER_QK_BYTES,
            (CACHED_HISTOGRAM_UB_OFFSET if self.cache_enabled
            else self.tile_m * QK_ROW_BYTES + HISTOGRAM_AFTER_QK_BYTES) + self.query_rows * QK_ROW_BYTES))
        self.topk = QliRawTopKSelector(topk, self.topk_workspace, rank=rank)
        if self.candidate_enabled:
            self.candidate_topk = QliRawTopKSelector(self.candidate_topk_count, self.topk_workspace)

        self.vector = QliVector(
            cbd.get_subblock_id(), self.mask_mode, self.cmp_ratio, self.candidate_enabled, self.candidate_topk_count,
            n1, query_rows,
            CACHED_VECTOR_UB_OFFSET if self.cache_enabled else self.tile_m * QK_ROW_BYTES + VECTOR_AFTER_QK_BYTES,
            self.cache_enabled)
        self.vector.metadata = metadata
        self.stream_supported = int(n1) == 32 and int(query_rows) == 6 and int(topk) == 512 and rank is None
        self.streaming = StreamingLdTopK(self.topk)
        self.vector.work_rows = OWNER_PACK_ROWS if self.n1 == 32 else self.query_rows
        self.vector.streaming = self.streaming
        # Dedicated 512B-strided bank-separated histogram slots, main phase only.
        self.hist_slot0 = _ub_buffer(self.ub_pool, cbd.MemLoc.UB, (self.vec_rows * 2, 128), cbd.dtypes.uint16,
                                     stride=(256, 1), addr=CACHED_HISTOGRAM_UB_OFFSET if self.cache_enabled
                                     else self.tile_m * QK_ROW_BYTES + HISTOGRAM_AFTER_QK_BYTES)
        self.hist_slot1 = _ub_buffer(
            self.ub_pool, cbd.MemLoc.UB, (self.vec_rows * 2, 128), cbd.dtypes.uint16, stride=(256, 1),
            addr=CACHED_HISTOGRAM_UB_OFFSET + HISTOGRAM_SLOT_OFFSET if self.cache_enabled
            else self.tile_m * QK_ROW_BYTES + HISTOGRAM_AFTER_QK_BYTES + HISTOGRAM_SLOT_OFFSET)
        # Partition-local pruning adds threshold/packing work without reducing
        # the final LD merge. Keep exact local TopK; whole-row TopKSelect remains.
        self.topkselect_enabled = (self.n1 == 32 and self.topk_capacity == DMA_TOPK_SELECT_TOPK
                                   and (self.cache_enabled or (self.candidate_enabled and self.query_rows == 6)))
        if self.topkselect_enabled:
            self.dma_topkselect = DmaTopKSelectPreprocessor(self.topk, prefetch=True)
        self.topk.hist_slot0 = self.hist_slot0
        self.topk.hist_slot1 = self.hist_slot1
        # Main phase: QK [0,98304), cached keys [98304,251904),
        # histogram [251904,254976), weights and fallback key stages above255488.
        # Cached TopK phase: temporary/output buffers reuse the drained QK area.
        if self.cache_enabled:
            self.full_key_cache = _ub_buffer(self.ub_pool, cbd.MemLoc.UB, (self.vec_rows, CACHE_TOKENS),
                                             cbd.dtypes.uint16, addr=CACHED_QK_UB_BYTES)
            self.vector.full_key_cache = self.full_key_cache
            self.topk.cache_tmp = _ub_buffer(self.ub_pool, cbd.MemLoc.UB, (CACHE_TOKENS,), cbd.dtypes.uint16, addr=0)
            self.topk.cache_output_idx_stage = _ub_ring_buffer(
                self.ub_pool, cbd.MemLoc.UB, (1, self.topk_count), cbd.dtypes.int32, depth=1, addr=256000)
            self.topk.cache_output_value_bits_stage = _ub_ring_buffer(
                self.ub_pool, cbd.MemLoc.UB, (1, self.topk_count), cbd.dtypes.uint16, depth=1, addr=258048)
        self.work_rows = OWNER_PACK_ROWS if self.n1 == 32 else self.query_rows
        self.owner_supported = int(n1) == 32 and int(query_rows) == 6
        if self.owner_supported:
            owner_type = OwnerTndCube512 if self.tnd_layout else OwnerCube512
            self.owner_cube = owner_type(key_copy_rows, pa_block_size, n1, query_rows, self.cube)
            self.owner64_vector = Owner64Vector(n1)
            if self.candidate_enabled:
                self.owner_candidate_ub = _ub_ring_buffer(self.owner64_vector.ub_pool, cbd.MemLoc.UB, (128,),
                                                          cbd.dtypes.uint16, depth=1)
                self.owner_length_ub = _ub_ring_buffer(self.owner64_vector.ub_pool, cbd.MemLoc.UB, (1,),
                                                       cbd.dtypes.int32, depth=1)
            self.owner64_slot0 = _ub_buffer(self.ub_pool, cbd.MemLoc.UB, (64, 512), cbd.dtypes.bfloat16, addr=0)
            self.owner64_slot1 = _ub_buffer(self.ub_pool, cbd.MemLoc.UB, (64, 512), cbd.dtypes.bfloat16, addr=65536)
            self.owner64_slot2 = _ub_buffer(self.ub_pool, cbd.MemLoc.UB, (64, 512), cbd.dtypes.bfloat16, addr=131072)

            self.owner_slots = (self.owner64_slot0, self.owner64_slot1, self.owner64_slot2, self.owner64_slot1)

        # Byte-cache and streaming pools alias UB and execute exclusively.
        # One arena keeps aliased byte buffers within the hardware buf_id limit.
        self.byte_arena = self.streaming.arena
        self.byte_cache0 = cbd.from_tensor(
            self.byte_arena, dtype=cbd.dtypes.uint8, offset=0, layout=cbd.make_layout((BYTE_CACHE_TOKENS,)))
        self.byte_cache1 = cbd.from_tensor(self.byte_arena, dtype=cbd.dtypes.uint8, offset=BYTE_CACHE_TOKENS,
                                           layout=cbd.make_layout((BYTE_CACHE_TOKENS,)))
        self.byte_cache2 = cbd.from_tensor(self.byte_arena, dtype=cbd.dtypes.uint8, offset=BYTE_ROW2_OFFSET,
                                           layout=cbd.make_layout((BYTE_CACHE_TOKENS,)))
        self.byte_overflow = cbd.from_tensor(self.byte_arena, dtype=cbd.dtypes.uint16, offset=BYTE_OVERFLOW_OFFSET,
                                             layout=cbd.make_layout((STREAM_ROWS, CACHED_TOPK_COUNT)))
        self.byte_meta = cbd.from_tensor(self.byte_arena, dtype=cbd.dtypes.uint16, offset=BYTE_META_OFFSET,
                                         layout=cbd.make_layout((STREAM_ROWS, 128)))
        self.vector.byte_cache0 = self.byte_cache0
        self.vector.byte_cache1 = self.byte_cache1
        self.vector.byte_cache2 = self.byte_cache2
        self.vector.byte_overflow = self.byte_overflow
        self.vector.byte_meta = self.byte_meta
        self.topk.byte_fallback_keys = cbd.from_tensor(self.streaming.root_arena, dtype=cbd.dtypes.uint16, offset=0,
                                                       layout=cbd.make_layout((1, BYTE_CACHE_TOKENS)))
        # Fallback keys occupy [0, 99328); scratch must start after them.
        self.topk.byte_fallback_tmp = cbd.from_tensor(self.byte_arena, dtype=cbd.dtypes.uint16,
                                                      offset=BYTE_FALLBACK_SCRATCH_OFFSET,
                                                      layout=cbd.make_layout((BYTE_CACHE_TOKENS,)))
        self.topk.byte_tmp = cbd.from_tensor(self.topk.byte_fallback_keys, layout=cbd.make_layout((49152,)))
        self.vector.byte_seed = cbd.from_tensor(self.byte_arena, dtype=cbd.dtypes.uint16, offset=BYTE_SEED_OFFSET,
                                                layout=cbd.make_layout((STREAM_ROWS, TILE_N)))

        self.vector.byte_enabled = self.streaming_mode and self.stream_supported

    @cbd.jit
    def _use_owner(self, group_rows, row_ld, span, used_k):
        return group_rows != 0 or (group_rows == 0 and not self.candidate_enabled and not self.tnd_layout
                                   and row_ld == 0 and span == 6 and used_k >= OWNER_MIN_TOKENS
                                   and used_k <= OWNER_MAX_TOKENS)

    @cbd.jit
    def _compute_six_row_tile(self, inputs: _QliInputs, outputs: _TaskOutputs, schedule: _TaskSchedule,
                              tile: _SixRowTile, event: cbd.Constexpr):
        (token_tile, qk_slot, hist_slot, stream_hist, cache_task, stream_task, tokens, c0, c1, c2) = tile
        logical_start = token_tile * TILE_N
        cbd.cube_sync_intra_wait(cbd.PIPE.FIXPIPE, event)
        cbd.cube_sync_intra_wait(cbd.PIPE.FIXPIPE, event + 16)
        self.cube.compute_qk(inputs.key, inputs.key_scale, inputs.block_table, schedule.batch_idx, schedule.actual_s2,
                             inputs.key_stride0, inputs.key_dequant_scale_stride0, self.has_block_table, token_tile,
                             qk_slot)
        cbd.cube_sync_intra_arrive(cbd.PIPE.FIXPIPE, event)
        cbd.cube_sync_intra_arrive(cbd.PIPE.FIXPIPE, event + 16)
        cbd.vec_sync_intra_wait(cbd.PIPE.V, event)
        buffers = _VectorBuffers(qk_slot, inputs.weights, outputs.key_out, outputs.candidate_key_out,
                                 outputs.candidate_length)
        rows = _VectorRows(schedule.public_row_base, schedule.task_span_count, schedule.task_active_count,
                           schedule.workspace_task_idx, schedule.query_offset, schedule.used_q)
        tile = _VectorTile(logical_start, schedule.actual_s2, schedule.cmp_residual,
                           tokens // CANDIDATE_BLOCK_SIZE, logical_start - schedule.tile_begin * TILE_N,
                           min(QK_COLUMNS, (schedule.tile_end - token_tile) * TILE_N))
        if self.streaming_mode:
            self.vector.compute_vector1(buffers, rows, tile,
                                        _VectorCache(stream_hist, hist_slot, cache_task, stream_task, tokens))
        else:
            self.vector._compute_vector1_fallback(buffers, rows, tile,
                                                  _VectorCache(stream_hist, hist_slot, cache_task, 0, 0))
        cbd.vec_sync_intra_arrive(cbd.PIPE.V, event)
        if self.streaming_mode:
            if stream_task:
                c0, c1, c2 = self.streaming.process(logical_start - schedule.tile_begin * TILE_N, tokens, c0, c1, c2)
        return (c0, c1, c2)

    @cbd.jit
    def _use_dma_topk(self, uncached_li, valid_s2, owner_cv):
        return (self.topkselect_enabled and self.topk_count == DMA_TOPK_SELECT_TOPK and uncached_li
                and valid_s2 >= 32768 and (self.streaming_mode or not self.candidate_enabled or owner_cv))

    @cbd.jit
    def _compute_nonempty_task(self, inputs: _QliInputs, outputs: _TaskOutputs, schedule: _TaskSchedule, previous_owner,
                               owner_cv):
        # 完整任务只按公开返回值需求保留分数；LD 分片仍保留归并值。
        (query, key, weights, query_scale, key_scale, key_stride0, key_dequant_scale_stride0, block_table) = inputs
        (key_out, candidate_key_out, sparse_indices, sparse_value_bits, candidate_indices, candidate_value_bits,
         candidate_length) = outputs
        (batch_idx, public_row_base, query_offset, task_span_count, task_active_count, used_q, actual_s2, cmp_residual,
         workspace_task_idx, tokens, tile_begin, tile_end, row_ld) = schedule
        task_need_values = cbd.dtypes.int64(1 if row_ld != 0 else self.return_values)
        tokens = (tile_end - tile_begin) * TILE_N
        candidate_tokens = tokens // CANDIDATE_BLOCK_SIZE
        stream_hist = cbd.dtypes.int32(0)
        cache_task = cbd.dtypes.int32(0)
        c0 = cbd.dtypes.int64(0)
        c1 = cbd.dtypes.int64(0)
        c2 = cbd.dtypes.int64(0)
        stream_task = cbd.dtypes.int32(0)
        if previous_owner >= 0 and (previous_owner != 0 or owner_cv != 0):
            cbd.cube_sync_all()
            cbd.cube_sync_intra_arrive(cbd.PIPE.FIXPIPE, 14)
            cbd.cube_sync_intra_arrive(cbd.PIPE.FIXPIPE, 30)
            cbd.vec_sync_intra_wait(cbd.PIPE.MTE3, 14)
            cbd.vec_sync_all()
            cbd.vec_sync_intra_arrive(cbd.PIPE.MTE3, 14)
            cbd.cube_sync_intra_wait(cbd.PIPE.FIXPIPE, 14)
            cbd.cube_sync_intra_wait(cbd.PIPE.FIXPIPE, 30)
        if owner_cv:
            if self.owner_supported:
                self._compute_cv_owner64(
                    inputs, outputs,
                    _TaskSchedule(batch_idx=batch_idx, public_row_base=public_row_base, query_offset=query_offset,
                    task_span_count=task_span_count, task_active_count=task_active_count, used_q=used_q,
                    actual_s2=actual_s2, cmp_residual=cmp_residual, workspace_task_idx=workspace_task_idx,
                    tokens=tokens, tile_begin=tile_begin, tile_end=tile_end, row_ld=row_ld))
        else:
            cbd.vec_sync_all()
            self.cube.load_query(query, query_scale, public_row_base)
            self.vector.load_weights(weights, public_row_base, task_span_count)
            # PA TopK above one tile resets both histogram slots in its first two score tiles.
            if cbd.const_expr(self.candidate_enabled or self.tnd_layout or self.topk_capacity <= TILE_N):
                with cbd.vf(mode="simd"):
                    zero_mask16 = reg.update_mask(128, elem_bits=16)[0]
                    zero_hist16 = reg.vdups(0, cbd.dtypes.uint16, mask=zero_mask16)
                    for hist_row in cbd.range_constexpr(self.vector.vec_rows * 2):
                        reg.vstore(self.hist_slot0, hist_row * 256, zero_hist16, zero_mask16)
                        reg.vstore(self.hist_slot1, hist_row * 256, zero_hist16, zero_mask16)
                    reg.vmem_bar("vst_vld")
            tokens = (tile_end - tile_begin) * TILE_N
            stream_hist = cbd.dtypes.int32(0)
            if not self.candidate_enabled:
                stream_hist = cbd.dtypes.int32(
                    tokens >= self.topk_count and tokens <= self.topk_workspace.max_trunk_len)
            cache_min_valid = actual_s2
            if self.mask_mode == 3:
                cache_min_valid = max(
                    0, min(actual_s2,
                    (actual_s2 * self.cmp_ratio + cmp_residual - used_q + query_offset + 1) // self.cmp_ratio))
            cache_task = cbd.dtypes.int32(0)
            if self.cache_enabled:
                cache_task = cbd.dtypes.int32(
                    self.topk_count == CACHED_TOPK_COUNT and tokens >= self.topk_count and (tokens <= CACHE_TOKENS)
                    and (task_active_count == self.query_rows) and (task_span_count == self.query_rows)
                    and row_ld != LD_FROM_WHOLE_ROW and (task_need_values != 0)
                    and (cbd.dtypes.int64(cache_min_valid) - tile_begin * TILE_N >= self.topk_count))
            if self.streaming_mode:
                if self.stream_supported:
                    cached_ld = row_ld != 0 and tokens > CACHE_TOKENS and tokens <= BYTE_CACHE_TOKENS
                    full_task = task_active_count == 6 and task_span_count == 6 and task_need_values != 0
                    cache_has_topk = cbd.dtypes.int64(cache_min_valid) - tile_begin * TILE_N >= 512
                    if cached_ld and full_task and cache_has_topk:
                        cache_task = cbd.dtypes.int32(2)
                        with cbd.vf(mode="simd"):
                            byte_mask = reg.update_mask(128, elem_bits=16)[0]
                            byte_zero = reg.vdups(0, cbd.dtypes.uint16, mask=byte_mask)
                            for row in cbd.range_constexpr(3):
                                reg.vstore(self.byte_meta, row * 128, byte_zero, byte_mask)
                                reg.vstore(self.vector.byte_seed, row * 256, byte_zero, byte_mask)
                                reg.vstore(self.vector.byte_seed, row * 256 + 128, byte_zero, byte_mask)
                            reg.vmem_bar("vst_vld")
                if self.stream_supported:
                    stream_task = cbd.dtypes.int32(cache_task != 2 and row_ld != 0 and (task_active_count == 6)
                                                   and (task_span_count == 6) and (tokens >= 32768)
                                                   and (tokens <= 65536) and (tokens % 4096 == 0)
                                                   and (cbd.dtypes.int64(cache_min_valid) >= (tile_end - 1) * TILE_N))
                    if stream_task:
                        stream_hist = cbd.dtypes.int32(0)
                        cache_task = cbd.dtypes.int32(0)
                        self.streaming.reset()
            candidate_tokens = tokens // CANDIDATE_BLOCK_SIZE
            cbd.vec_sync_intra_arrive(cbd.PIPE.V, 8)
            cbd.vec_sync_intra_arrive(cbd.PIPE.V, 9)
            for preload in cbd.range(tile_begin, min(tile_end, tile_begin + 3), unroll=1):
                self.cube.prefetch_key(key, key_scale, block_table, batch_idx, actual_s2, key_stride0,
                                       key_dequant_scale_stride0, self.has_block_table, preload, self.qk_slot0)
            for token_tile in cbd.range(tile_begin, tile_end, unroll=1):
                if token_tile + 3 < tile_end:
                    self.cube.prefetch_key(key, key_scale, block_table, batch_idx, actual_s2, key_stride0,
                                           key_dequant_scale_stride0, self.has_block_table, token_tile + 3,
                                           self.qk_slot0)
                if (token_tile - tile_begin) % 2 == 0:
                    c0, c1, c2 = self._compute_six_row_tile(
                        inputs, outputs, schedule, _SixRowTile(token_tile, self.qk_slot0, self.hist_slot0, stream_hist,
                        cache_task, stream_task, tokens, c0, c1, c2), 8)
                else:
                    c0, c1, c2 = self._compute_six_row_tile(
                        inputs, outputs, schedule, _SixRowTile(token_tile, self.qk_slot1, self.hist_slot1, stream_hist,
                        cache_task, stream_task, tokens, c0, c1, c2), 9)
            cbd.cube_sync_intra_wait(cbd.PIPE.FIXPIPE, 8)
            cbd.cube_sync_intra_wait(cbd.PIPE.FIXPIPE, 24)
            cbd.cube_sync_intra_wait(cbd.PIPE.FIXPIPE, 9)
            cbd.cube_sync_intra_wait(cbd.PIPE.FIXPIPE, 25)
        if owner_cv:
            cbd.vec_sync_block_arrive(cbd.PIPE.MTE3, 10, mode=1)
            cbd.vec_sync_block_wait(cbd.PIPE.MTE2, 10, mode=1)
        cbd.ops.sync.vec_sync_notify(cbd.PIPE.MTE3, cbd.PIPE.MTE2, 0)
        cbd.ops.sync.vec_sync_wait(cbd.PIPE.MTE3, cbd.PIPE.MTE2, 0)
        cbd.ops.sync.vec_sync_notify(cbd.PIPE.MTE3, cbd.PIPE.V, 0)
        cbd.ops.sync.vec_sync_wait(cbd.PIPE.MTE3, cbd.PIPE.V, 0)
        if self.streaming_mode:
            if cache_task == 2:
                cbd.vec_sync_all()
                with cbd.vf(mode="simd"):
                    mask = reg.update_mask(1, elem_bits=32)[0]
                    reg.vstore_first(
                        self.topk_workspace.high_target_carrier, 30, reg.vdups(0, cbd.dtypes.int32, mask=mask))
                    for row in cbd.range_constexpr(3):
                        base = reg.vload(self.byte_meta, row * 128)
                        reg.vstore_first(
                            self.topk_workspace.high_target_carrier, 32 + row * 8,
                            reg.vreinterpret(reg.vunpack(base, cbd.dtypes.uint32, part="lower"), cbd.dtypes.int32))
                    reg.vmem_bar("vst_vld")
        topk_rows = cbd.dtypes.int32(self.query_rows // 2)
        if owner_cv and self.metadata[METADATA_ROWS - 1, METADATA_FIELDS - 1] != 0:
            topk_rows = cbd.dtypes.int32((task_span_count + 1) // 2)
        for row_in_subblock in cbd.range(topk_rows, unroll=1):
            local_row = cbd.dtypes.int32(cbd.get_subblock_id() * topk_rows + row_in_subblock)
            owner_tail_sync = local_row == task_active_count and row_in_subblock != 0 and self.return_values
            if owner_cv and (self.metadata[LD_RECORD_START, 0] != 0 or owner_tail_sync):
                cbd.vec_sync_all()
            uncached_li = row_ld == 0 and cache_task == 0
            public_row = cbd.dtypes.int64(local_row)
            workspace_row = workspace_task_idx * self.work_rows + local_row
            valid_s2 = actual_s2
            if self.mask_mode == 3:
                query_in_batch = query_offset + local_row
                valid_s2 = (actual_s2 * self.cmp_ratio + cmp_residual - used_q + query_in_batch + 1) // self.cmp_ratio
                if valid_s2 < 0:
                    valid_s2 = 0
                if valid_s2 > actual_s2:
                    valid_s2 = actual_s2
            if local_row >= task_active_count:
                valid_s2 = 0
            full_row_visible = valid_s2
            valid_s2 = valid_s2 - cbd.dtypes.int32(tile_begin * TILE_N)
            if valid_s2 < 0:
                valid_s2 = cbd.dtypes.int32(0)
            if valid_s2 > cbd.dtypes.int32(tokens):
                valid_s2 = cbd.dtypes.int32(tokens)
            if local_row < task_span_count:
                output_offset = cbd.dtypes.int32(0)
                if self.output_offset_address != 0 and row_ld == 0:
                    offsets = cbd.make_tensor(
                        cbd.tensor.make_pointer(
                        cbd.dtypes.int32, cbd.dtypes.int64(self.output_offset_address), cbd.MemLoc.GM),
                        cbd.make_layout((weights.shape[0], 1), stride=(1, 1)))
                    output_offset = offsets[cbd.dtypes.int64(public_row_base) + public_row, 0]
                if row_ld != LD_FROM_WHOLE_ROW:
                    if cbd.const_expr(self.topk.dynamic_rank):
                        row_indices = sparse_indices[public_row:public_row + 1, 0:self.topk_count]
                        row_bits = sparse_value_bits[public_row:public_row + 1, 0:self.topk_count]
                    else:
                        row_indices = cbd.tile_slice(sparse_indices, (1, self.topk_capacity), (public_row, 0))
                        row_bits = cbd.tile_slice(sparse_value_bits, (1, self.topk_capacity), (public_row, 0))
                    index_base = cbd.dtypes.int32(tile_begin * TILE_N) + output_offset
                    if self.streaming_mode and cache_task == 2:
                        self.topk._select_row_byte(
                            key_out[workspace_row:, 0:], cbd.from_tensor(self.byte_cache0,
                            offset=row_in_subblock * BYTE_CACHE_TOKENS, layout=cbd.make_layout((BYTE_CACHE_TOKENS,))),
                            cbd.tile_slice(self.byte_overflow, (1, 512), (row_in_subblock, 0)).view(512),
                            cbd.dtypes.int64(valid_s2), row_indices, row_bits, index_base, row_in_subblock)
                    elif self.streaming_mode and stream_task:
                        self.streaming.emit(row_in_subblock, row_indices, row_bits, index_base)
                    elif self._use_dma_topk(uncached_li, valid_s2, owner_cv):
                        causal_topk_boundary = self.mask_mode == 3 and valid_s2 == 32768
                        if not owner_cv or row_in_subblock == 0 or causal_topk_boundary:
                            cbd.vec_sync_all()
                        if cbd.is_aiv():
                            self.dma_topkselect.select_row(key_out, workspace_row, cbd.dtypes.int64(valid_s2),
                                                           row_indices, row_bits, index_base, task_need_values)
                        if self.candidate_enabled and not self.streaming_mode:
                            cbd.vec_sync_all()
                    elif self.cache_enabled and cache_task:
                        self.topk._select_row_cached_ub(
                            cbd.tile_slice(self.full_key_cache, (1, CACHE_TOKENS), (row_in_subblock, 0)),
                            cbd.dtypes.int64(valid_s2), valid_s2, row_indices, row_bits, index_base, 1, row_in_subblock)
                    else:
                        self.topk.select_row(key_out[workspace_row:, 0:], cbd.dtypes.int64(valid_s2), valid_s2,
                                             row_indices, row_bits, index_base, task_need_values, stream_hist,
                                             row_in_subblock)
                if self.candidate_enabled:
                    all_blocks_fit = actual_s2 <= self.candidate_topk_count * CANDIDATE_BLOCK_SIZE
                    # The first K shard can emit the complete public block list directly.
                    select_candidates = (not all_blocks_fit and row_ld != LD_FROM_BLOCK_SCORES) or (all_blocks_fit
                                         and tile_begin == 0)
                    if select_candidates:
                        visible_for_candidate = valid_s2
                        candidate_ld = row_ld != 0
                        if all_blocks_fit:
                            visible_for_candidate = full_row_visible
                            candidate_ld = False
                        valid_candidate_count = (
                            visible_for_candidate + CANDIDATE_BLOCK_SIZE - 1) // CANDIDATE_BLOCK_SIZE
                        self.candidate_topk.select_candidate_row(
                            candidate_key_out[workspace_row:, 0:], candidate_tokens, valid_candidate_count,
                            cbd.tile_slice(candidate_indices, (1, self.candidate_topk_count), (public_row, 0)),
                            cbd.tile_slice(candidate_value_bits, (1, self.candidate_topk_count), (public_row, 0)),
                            cbd.dtypes.int32(tile_begin * TILE_N // CANDIDATE_BLOCK_SIZE),
                            cbd.dtypes.int64(candidate_ld))
        if owner_cv:
            cbd.vec_sync_block_arrive(cbd.PIPE.MTE2, 11, mode=1)
            cbd.vec_sync_block_wait(cbd.PIPE.MTE3, 11, mode=1)

    @cbd.jit
    def _compute_cv_owner_group(self, buffers: _OwnerBuffers, tile: _OwnerTile, outputs: _TaskOutputs,
                                schedule: _TaskSchedule):
        query_ring, qk_slot, key_read, key_out = buffers
        (query_start, owner, task_span_count, workspace_task_idx, token_tile, tile_begin, tokens) = tile
        cbd.matmul(cbd.from_tensor(self.owner_cube.micro_l0c.next_write(), layout=cbd.make_layout((64, 512))),
                   query_ring.next_read(), key_read, init=True, mx_mode=True, unit_flag=3)
        cbd.mem_copy(qk_slot,
                     cbd.from_tensor(self.owner_cube.micro_l0c.next_read(), layout=cbd.make_layout((64, 512))).relu(),
                     options=cbd.copy_options(dst_subblock=owner, unit_flag=3))
        if cbd.dtypes.int32(cbd.get_subblock_id()) == owner:
            rows_to_store = min(2, task_span_count - query_start)
            if rows_to_store == 2:
                self.owner64_vector.score(qk_slot, query_start, True)
            else:
                self.owner64_vector.score(qk_slot, query_start, False)
            row_base = workspace_task_idx * self.work_rows + query_start
            col = (token_tile - tile_begin) * TILE_N
            keys = self.owner64_vector.key_ub.next_read()
            cbd.mem_copy(key_out[row_base:row_base + rows_to_store, col:min(col + 512, tokens)],
                         keys[None, : min(512, tokens - col)])

            if self.candidate_enabled:
                collect_scores = schedule.actual_s2 > self.candidate_topk_count * CANDIDATE_BLOCK_SIZE
                # Full selection only needs its length, written by the first tile.
                first_visible = schedule.actual_s2
                if self.mask_mode == 3:
                    first_visible = min(first_visible, (schedule.actual_s2 * self.cmp_ratio + schedule.cmp_residual
                                        - schedule.used_q + schedule.query_offset + query_start + 1) // self.cmp_ratio)
                # Both rows in an interior tile have 64 full candidate blocks.
                # Emit their scores in one VF and one strided transfer.
                store_pair_scores = (collect_scores and token_tile > 0 and rows_to_store == 2
                                     and query_start + 2 <= schedule.task_active_count
                                     and col + OWNER_SCORE_COLUMNS <= tokens
                                     and token_tile * TILE_N + OWNER_SCORE_COLUMNS <= first_visible)
                if store_pair_scores:
                    dst = self.owner_candidate_ub.next_write()
                    with cbd.vf(mode="simd"):
                        mask = reg.update_mask(64, elem_bits=16)[0]
                        for i in cbd.range_constexpr(2):
                            maximum = _candidate_block_maxima(keys, i * OWNER_SCORE_COLUMNS, mask)
                            reg.vstore(dst, i * 64, maximum, mask)
                    offset = col // CANDIDATE_BLOCK_SIZE
                    cbd.mem_copy(outputs.candidate_key_out[row_base:row_base + 2, offset:offset + 64],
                                 cbd.from_tensor(self.owner_candidate_ub.next_read(), layout=cbd.make_layout((2, 64))))
                elif collect_scores or token_tile == 0:
                    for local in cbd.range(rows_to_store, unroll=1):
                        row = query_start + local
                        visible = schedule.actual_s2
                        if self.mask_mode == 3:
                            visible = min(visible, max(cbd.dtypes.int32(0),
                                          (schedule.actual_s2 * self.cmp_ratio + schedule.cmp_residual - schedule.used_q
                                          + schedule.query_offset + row + 1) // self.cmp_ratio))
                        if row >= schedule.task_active_count:
                            visible = cbd.dtypes.int32(0)
                        blocks = (visible + CANDIDATE_BLOCK_SIZE - 1) // CANDIDATE_BLOCK_SIZE
                        if collect_scores:
                            start_block = cbd.dtypes.int32(token_tile * TILE_N // CANDIDATE_BLOCK_SIZE)
                            count = max(cbd.dtypes.int32(0), min(cbd.dtypes.int32(64), blocks - start_block))
                            partial = cbd.dtypes.int32(-1)
                            if (visible % CANDIDATE_BLOCK_SIZE and start_block < blocks
                                and blocks <= start_block + 512 // CANDIDATE_BLOCK_SIZE):
                                # The lane compare is uint16; only the owning tile may promote its tail.
                                partial = cbd.dtypes.int32(blocks - 1 - start_block)
                            dst = self.owner_candidate_ub.next_write()
                            with cbd.vf(mode="simd"):
                                mask = reg.update_mask(64, elem_bits=16)[0]
                                lanes = reg.varange(0, cbd.dtypes.uint16)
                                maximum = _candidate_block_maxima(keys, local * 512, mask)
                                maximum = reg.vselect(reg.vdups(65408, cbd.dtypes.uint16, mask=mask), maximum,
                                                      cond_mask=reg.veqs(lanes, partial, mask=mask))
                                maximum = reg.vselect(maximum, reg.vdups(0, cbd.dtypes.uint16, mask=mask),
                                                      cond_mask=reg.vlts(lanes, count, mask=mask))
                                reg.vstore(dst, 0, maximum, mask)
                            offset = col // CANDIDATE_BLOCK_SIZE
                            store_count = min(64, (tokens - col) // CANDIDATE_BLOCK_SIZE)
                            cbd.mem_copy(cbd.from_tensor(outputs.candidate_key_out[row_base + local:, offset:],
                                         layout=cbd.make_layout((store_count,), stride=(1,))),
                                         self.owner_candidate_ub.next_read()[:store_count])
                        if token_tile == 0:
                            length = min(cbd.dtypes.int32(self.candidate_topk_count), blocks)
                            length_ub = self.owner_length_ub.next_write()
                            with cbd.vf(mode="simd"):
                                mask = reg.update_mask(1, elem_bits=32)[0]
                                reg.vstore(length_ub, 0, reg.vdups(length, cbd.dtypes.int32, mask=mask), mask)
                            cbd.mem_copy(cbd.tile_slice(outputs.candidate_length, (1,),
                                         (schedule.public_row_base + row,)), self.owner_length_ub.next_read())

    @cbd.jit
    def _compute_cv_owner64(self, inputs: _QliInputs, outputs: _TaskOutputs, schedule: _TaskSchedule):
        cbd.vec_sync_all()
        self.owner_cube.load_micro_query(inputs.query, inputs.query_scale, schedule.public_row_base,
                                         schedule.task_span_count)
        self.owner64_vector.load_weights(inputs.weights, schedule.public_row_base, schedule.task_span_count)
        for preload in cbd.range(schedule.tile_begin, min(schedule.tile_end, schedule.tile_begin + 6), 2, unroll=1):
            self.owner_cube.prefetch_key(inputs.key, inputs.key_scale, inputs.block_table, schedule.batch_idx,
                                         schedule.actual_s2, inputs.key_stride0, inputs.key_dequant_scale_stride0,
                                         self.has_block_table, preload, self.owner64_slot0)
        for token_tile in cbd.range(schedule.tile_begin, schedule.tile_end, 2, unroll=1):
            if token_tile + 6 < schedule.tile_end:
                self.owner_cube.prefetch_key(inputs.key, inputs.key_scale, inputs.block_table, schedule.batch_idx,
                                             schedule.actual_s2, inputs.key_stride0, inputs.key_dequant_scale_stride0,
                                             self.has_block_table, token_tile + 6, self.owner64_slot0)
            cbd.mem_copy(self.owner_cube.l0b.next_write(), self.owner_cube.k_l1.next_read(),
                         options=cbd.copy_options(mx_scale=self.owner_cube.k_scale_l1.next_read()))
            key_read = self.owner_cube.l0b.next_read()
            num_pairs = (schedule.task_span_count + 1) // 2
            # 两个 Vector 均分成对的微块；奇数组交替承担多出的一个。
            rotate = (num_pairs % 2) * (((token_tile - schedule.tile_begin) // 2) % 2)
            for pair in cbd.range_constexpr(OWNER_PACK_ROWS // 2):
                if schedule.task_span_count > 2 * pair:
                    self._compute_cv_owner_group(
                        _OwnerBuffers(query_ring=self.owner_cube.micro_queries[pair],
                        qk_slot=self.owner_slots[pair], key_read=key_read, key_out=outputs.key_out),
                        _OwnerTile(query_start=2 * pair, owner=cbd.dtypes.int32((pair + rotate) % 2),
                        task_span_count=schedule.task_span_count, workspace_task_idx=schedule.workspace_task_idx,
                        token_tile=token_tile, tile_begin=schedule.tile_begin, tokens=schedule.tokens), outputs,
                        schedule)

    @cbd.jit
    def _compute_task(self, inputs: _QliInputs, outputs: _TaskOutputs, schedule: _TaskSchedule, task_valid_s2,
                      previous_owner, marker):
        if task_valid_s2 > cbd.dtypes.int32(schedule.tile_begin * TILE_N) and schedule.tile_end > schedule.tile_begin:
            owner_cv = cbd.dtypes.int32(0)
            if self.owner_supported:
                owner_cv = cbd.dtypes.int32(
                    self._use_owner(marker, schedule.row_ld, schedule.task_span_count, schedule.actual_s2))
            self._compute_nonempty_task(inputs, outputs, schedule, previous_owner, owner_cv)
            previous_owner = owner_cv
        else:
            self._store_empty_rows(outputs.sparse_indices, outputs.sparse_value_bits, outputs.candidate_indices,
                                   outputs.candidate_value_bits, outputs.candidate_length, schedule.public_row_base,
                                   schedule.task_span_count, schedule.row_ld)
        return previous_owner

    @cbd.jit
    def _store_empty_rows(self, sparse_indices, sparse_value_bits, candidate_indices, candidate_value_bits,
                          candidate_length, public_row_base, task_span_count, initialize_candidate_values):
        for row_in_subblock in cbd.range_constexpr(self.work_rows // 2):
            local_row = cbd.dtypes.int32(cbd.get_subblock_id() * (self.work_rows // 2) + row_in_subblock)
            public_row = cbd.dtypes.int64(local_row)
            if local_row < task_span_count:
                self.topk.store_empty_row(sparse_indices[public_row:public_row + 1, 0:self.topk_count],
                                          sparse_value_bits[public_row:public_row + 1, 0:self.topk_count])
                if self.candidate_enabled:
                    candidate_row = cbd.tile_slice(candidate_indices, (1, self.candidate_topk_count), (public_row, 0))
                    if initialize_candidate_values:
                        self.candidate_topk.store_empty_row(candidate_row, cbd.tile_slice(candidate_value_bits,
                                                            (1, self.candidate_topk_count), (public_row, 0)))
                    else:
                        self.candidate_topk.store_empty_indices(candidate_row)
        if self.candidate_enabled:
            cbd.vec_sync_all()
            self.vector.store_empty_candidate_lengths(candidate_length, public_row_base, task_span_count)
            if task_span_count > self.query_rows:
                self.vector.store_empty_candidate_lengths(candidate_length, public_row_base + self.query_rows,
                                                          task_span_count - self.query_rows)
            cbd.vec_sync_all()

    @cbd.jit
    def _batch_geometry(self, sequences, block_table, batch_idx, total_q, tokens):
        cu_seqlens_q, seqused_q, seqused_k, cmp_residual_k = sequences
        begin = cbd.dtypes.int64(0)
        end = cbd.dtypes.int64(total_q)
        if self.has_cu_seqlens_q:
            begin = cbd.dtypes.int64(cu_seqlens_q[batch_idx])
            end = cbd.dtypes.int64(cu_seqlens_q[batch_idx + 1])
        used_q = cbd.dtypes.int32(end - begin)
        if self.has_seqused_q:
            used_q = seqused_q[batch_idx]
        actual_s2 = cbd.dtypes.int32(tokens)
        if self.has_seqused_k:
            actual_s2 = seqused_k[batch_idx]
        elif self.tnd_layout and self.has_block_table:
            actual_s2 = block_table[batch_idx + 1] - block_table[batch_idx]
        remainder = cbd.dtypes.int32(0)
        if self.mask_mode == 3 and self.cmp_ratio != 1:
            remainder = cmp_residual_k[batch_idx]
        return (begin, end, used_q, actual_s2, remainder)

    @cbd.jit
    def _scheduled_rows(self, used_q, marker):
        width = cbd.dtypes.int32(self.query_rows)
        if marker < 0:
            width = _packed_query_rows(used_q, -cbd.dtypes.int32(marker))
        elif marker > 0:
            width = cbd.dtypes.int32(marker)
        return width

    @cbd.jit
    def _empty_query_groups(self, used_q, actual_s2, remainder, active_groups, width):
        empty_groups = cbd.dtypes.int64(0)
        if actual_s2 == 0:
            empty_groups = active_groups
        elif self.mask_mode == 3:
            empty_rows = max(cbd.dtypes.int64(0), cbd.dtypes.int64(used_q) - cbd.dtypes.int64(
                             actual_s2) * self.cmp_ratio - remainder + self.cmp_ratio - 1)
            empty_groups = min(active_groups, empty_rows // width)
        return empty_groups

    @cbd.jit
    def _initialize_empty_groups(self, sequences: _QliSequences, schedule: _EmptyGroupSchedule,
                                 final_outputs: _FinalOutputs, block_table, candidate_length):
        total_q, batch_count, tokens = schedule
        indices, bits, candidates, candidate_bits = final_outputs
        worker = cbd.dtypes.int64(cbd.get_block_idx())
        worker_count = cbd.dtypes.int64(cbd.ops.arch.get_block_num())
        batch_workers = min(cbd.dtypes.int64(batch_count), worker_count)
        batch_lane = worker % batch_workers
        row_worker = worker // batch_workers
        row_workers = (worker_count - 1 - batch_lane) // batch_workers + 1
        row_offset = row_worker * self.query_rows
        row_step = row_workers * self.query_rows
        marker = self.metadata[METADATA_ROWS - 1, METADATA_FIELDS - 1]
        batch_idx = batch_lane
        while batch_idx < batch_count:
            begin, end, used_q, actual_s2, remainder = self._batch_geometry(
                sequences, block_table, batch_idx, total_q, tokens)
            width = self._scheduled_rows(used_q, marker)
            active_groups = (cbd.dtypes.int64(used_q) + width - 1) // width
            empty_groups = self._empty_query_groups(used_q, actual_s2, remainder, active_groups, width)
            # These two spans exclude the mixed group handled by the compute path.
            offset = row_offset
            while offset < min(empty_groups * width, end - begin):
                self._store_empty_rows(
                    indices[begin + offset:, 0:], bits[begin + offset:, 0:], candidates[begin + offset:, 0:],
                    candidate_bits[begin + offset:, 0:], candidate_length, begin + offset,
                    cbd.dtypes.int32(min(self.query_rows, min(empty_groups * width, end - begin) - offset)), False)
                offset += row_step
            offset = active_groups * width + row_offset
            while offset < end - begin:
                self._store_empty_rows(indices[begin + offset:, 0:], bits[begin + offset:, 0:],
                                       candidates[begin + offset:, 0:],
                                       candidate_bits[begin + offset:, 0:], candidate_length, begin + offset,
                                       cbd.dtypes.int32(min(self.query_rows, end - begin - offset)), False)
                offset += row_step
            batch_idx += batch_workers

    @cbd.jit
    def __call__(self, inputs: _QliInputs, outputs: _TaskOutputs, sequences: _QliSequences, schedule: _KernelSchedule,
                 merge_outputs: _KernelMergeOutputs):
        (query, key, weights, query_scale, key_scale, key_stride0, key_dequant_scale_stride0, block_table) = inputs
        (key_out, candidate_key_out, sparse_indices, sparse_value_bits, candidate_indices, candidate_value_bits,
         candidate_length) = outputs
        total_q, batch_count, tokens, metadata = schedule
        final_indices, final_bits, final_candidates, final_candidate_bits = merge_outputs
        marker = self.metadata[METADATA_ROWS - 1, METADATA_FIELDS - 1]
        # A zero in the reserved word also supports metadata from earlier producers.
        scan_empty_groups = metadata[METADATA_ROWS - 1, METADATA_FIELDS - 2] == 0
        previous_owner = cbd.dtypes.int32(-1)
        worker = cbd.dtypes.int64(cbd.get_block_idx())
        shared_scores = _whole_score_layout(total_q, key_out.shape[0], self.work_rows, tokens, metadata,
                                            self.return_values, self.output_offset_address, not self.streaming_mode
                                            and self.topk_capacity <= 2048 and self.candidate_topk_count <= 2048,
                                            CANDIDATE_BLOCK_SIZE if self.candidate_enabled else 1, self.tnd_layout)
        paired_ends = metadata[METADATA_ROWS - 1, METADATA_FIELDS - 3] == 1
        workspace_cursor = cbd.dtypes.int64(metadata[worker, 7])
        if metadata[worker, 0] != 0:
            first_b = cbd.dtypes.int64(metadata[worker, 1])
            last_b = cbd.dtypes.int64(metadata[worker, 4])
            start_query = metadata[worker, 2]
            start_tile = metadata[worker, 3]
            end_query = metadata[worker, 5]
            end_tile = metadata[worker, 6]
            # A zero-length prefix at the end belongs to the next worker.
            stop_batch = min(last_b + cbd.dtypes.int64(end_query != 0 or end_tile != 0), batch_count)
            for batch_idx in cbd.range(first_b, stop_batch, unroll=1):
                (query_begin, query_end, used_q, actual_s2, remainder) = self._batch_geometry(sequences, block_table,
                 batch_idx, total_q, tokens)
                public_tile_rows = self._scheduled_rows(used_q, marker)
                active_groups = (cbd.dtypes.int64(used_q) + public_tile_rows - 1) // public_tile_rows
                empty_groups = cbd.dtypes.int64(0)
                if scan_empty_groups:
                    empty_groups = self._empty_query_groups(used_q, actual_s2, remainder, active_groups,
                                                            public_tile_rows)
                first_m = cbd.dtypes.int64(0)
                last_m = active_groups
                last_boundary = cbd.dtypes.int64(end_query)
                if batch_idx == first_b:
                    first_m = cbd.dtypes.int64(start_query)
                    if marker < 0:
                        first_m = first_m // public_tile_rows
                if batch_idx == last_b:
                    if marker < 0:
                        last_boundary = last_boundary // public_tile_rows
                    last_m = min(active_groups, last_boundary + cbd.dtypes.int64((1 if end_tile > 0 else 0)))
                for ordinal in cbd.range(max(first_m, empty_groups), last_m, unroll=1):
                    m_idx = ordinal
                    if paired_ends:
                        # Adjacent tasks cover opposite ends of the causal sequence.
                        m_idx = ordinal // 2
                        if ordinal % 2 != 0:
                            m_idx = active_groups - 1 - m_idx
                    query_offset = cbd.dtypes.int32(m_idx * public_tile_rows)
                    public_row = cbd.dtypes.int32(query_begin + cbd.dtypes.int64(query_offset))
                    span = cbd.dtypes.int32(min(public_tile_rows, query_end - cbd.dtypes.int64(public_row)))
                    active = min(span, max(cbd.dtypes.int32(0), used_q - query_offset))
                    visible = actual_s2
                    if self.mask_mode == 3:
                        visible = min(actual_s2, max(cbd.dtypes.int32(0),
                                      (actual_s2 * self.cmp_ratio + remainder - used_q + query_offset + active)
                                      // self.cmp_ratio))
                    if active == 0:
                        visible = cbd.dtypes.int32(0)
                    tile_begin = cbd.dtypes.int64(0)
                    tile_end = (cbd.dtypes.int64(visible) + TILE_N - 1) // TILE_N
                    if batch_idx == first_b and ordinal == first_m:
                        tile_begin = cbd.dtypes.int64(start_tile)
                    if batch_idx == last_b and ordinal == last_boundary:
                        tile_end = min(tile_end, cbd.dtypes.int64(end_tile))
                    row_ld = tile_begin > 0 or tile_end < (cbd.dtypes.int64(visible) + TILE_N - 1) // TILE_N
                    row_indices = final_indices[public_row:public_row + self.work_rows, 0:self.topk_count]
                    row_bits = final_bits[public_row:public_row + self.work_rows, 0:self.topk_count]
                    row_candidates = cbd.tile_slice(final_candidates[public_row:, 0:],
                                                    (self.work_rows, self.candidate_topk_count), (0, 0))
                    row_candidate_bits = cbd.tile_slice(final_candidate_bits[public_row:, 0:],
                                                        (self.work_rows, self.candidate_topk_count), (0, 0))
                    if row_ld:
                        workspace_row = workspace_cursor * self.work_rows
                        if cbd.const_expr(self.topk.dynamic_rank):
                            row_indices = sparse_indices[workspace_row:workspace_row + self.work_rows,
                                                         0:self.topk_count]
                            row_bits = sparse_value_bits[workspace_row:workspace_row + self.work_rows,
                                                         0:self.topk_count]
                        else:
                            row_indices = cbd.tile_slice(sparse_indices[workspace_row:, 0:],
                                                         (self.work_rows, self.topk_capacity), (0, 0))
                            row_bits = cbd.tile_slice(sparse_value_bits[workspace_row:, 0:],
                                                      (self.work_rows, self.topk_capacity), (0, 0))
                        if self.candidate_enabled and actual_s2 > self.candidate_topk_count * CANDIDATE_BLOCK_SIZE:
                            row_candidates = cbd.tile_slice(candidate_indices[workspace_cursor * self.work_rows:, 0:],
                                                            (self.work_rows, self.candidate_topk_count), (0, 0))
                            row_candidate_bits = cbd.tile_slice(
                                candidate_value_bits[workspace_cursor * self.work_rows:, 0:],
                                (self.work_rows, self.candidate_topk_count), (0, 0))
                    task_keys = key_out
                    task_blocks = candidate_key_out
                    score_worker = worker
                    merge_mode = cbd.dtypes.int32(row_ld)
                    if shared_scores:
                        score_worker = cbd.dtypes.int64(0)
                        if self.candidate_enabled:
                            task_blocks = candidate_key_out[2 * public_row:,
                                                            tile_begin * TILE_N // CANDIDATE_BLOCK_SIZE:]
                        if self.candidate_enabled and marker >= 0:
                            task_keys = key_out[worker * self.work_rows:, 0:]
                        else:
                            task_keys = key_out[2 * public_row:, tile_begin * TILE_N:]
                        if row_ld:
                            if self.candidate_enabled:
                                if actual_s2 <= _whole_score_limit(CANDIDATE_BLOCK_SIZE):
                                    merge_mode = cbd.dtypes.int32(LD_FROM_BLOCK_SCORES)
                                if (marker < 0 and actual_s2 <= WHOLE_TOKEN_TRUNK
                                    and actual_s2 <= self.candidate_topk_count * CANDIDATE_BLOCK_SIZE):
                                    # Every candidate fits. Only token scores need a final selection.
                                    merge_mode = cbd.dtypes.int32(LD_FROM_WHOLE_ROW)
                            elif actual_s2 <= WHOLE_TOKEN_TRUNK:
                                merge_mode = cbd.dtypes.int32(LD_FROM_WHOLE_ROW)
                    previous_owner = self._compute_task(
                        _QliInputs(query=query, key=key, weights=weights, query_scale=query_scale, key_scale=key_scale,
                        key_stride0=key_stride0, key_dequant_scale_stride0=key_dequant_scale_stride0,
                        block_table=block_table), _TaskOutputs(key_out=task_keys, candidate_key_out=task_blocks,
                        sparse_indices=row_indices, sparse_value_bits=row_bits, candidate_indices=row_candidates,
                        candidate_value_bits=row_candidate_bits, candidate_length=candidate_length),
                        _TaskSchedule(batch_idx=batch_idx, public_row_base=public_row, query_offset=query_offset,
                        task_span_count=span, task_active_count=active, used_q=used_q, actual_s2=actual_s2,
                        cmp_residual=remainder, workspace_task_idx=score_worker, tokens=tokens, tile_begin=tile_begin,
                        tile_end=tile_end, row_ld=merge_mode), visible, previous_owner, marker)
                    # FD tasks cover active rows only. The first partial owner
                    # initializes inactive public rows directly in the final output.
                    if row_ld and tile_begin == 0:
                        for local in cbd.range_constexpr(self.work_rows // 2):
                            r = cbd.dtypes.int32(cbd.get_subblock_id() * (self.work_rows // 2) + local)
                            if r >= active and r < span:
                                self.topk.store_empty_row(
                                    final_indices[cbd.dtypes.int64(public_row) + cbd.dtypes.int64(
                                    r):cbd.dtypes.int64(public_row) + cbd.dtypes.int64(r) + 1, 0:self.topk_count],
                                    final_bits[cbd.dtypes.int64(public_row) + cbd.dtypes.int64(r):cbd.dtypes.int64(
                                    public_row) + cbd.dtypes.int64(r) + 1, 0:self.topk_count])
                                if self.candidate_enabled:
                                    self.candidate_topk.store_empty_row(cbd.tile_slice(final_candidates,
                                        (1, self.candidate_topk_count),
                                        (cbd.dtypes.int64(public_row) + cbd.dtypes.int64(r), 0)), cbd.tile_slice(
                                        final_candidate_bits, (1, self.candidate_topk_count),
                                        (cbd.dtypes.int64(public_row) + cbd.dtypes.int64(r), 0)))
                    if row_ld:
                        workspace_cursor += 1

        if scan_empty_groups:
            self._initialize_empty_groups(
                sequences, _EmptyGroupSchedule(total_q=total_q, batch_count=batch_count, tokens=tokens),
                _FinalOutputs(final_indices=final_indices, final_bits=final_bits, final_candidates=final_candidates,
                final_candidate_bits=final_candidate_bits), block_table, candidate_length)


_COMPILED_KERNEL: dict[tuple[object, ...], object] = {}
_COMPILED_KERNEL_LOCK = threading.Lock()


def _build_compiled_fused_runner(config: _RunnerConfig):
    """Compile the dynamic TensorSpec contract using the standard DSL entry."""
    (topk_capacity, candidate_enabled, candidate_topk, key_copy_rows, split_count, n1, query_tile_rows, streaming_mode,
     tnd_layout) = config
    query_head_count = int(n1)
    work_rows = OWNER_PACK_ROWS if query_head_count == 32 else int(query_tile_rows)
    dynamic_topk = bool(candidate_enabled) and int(candidate_topk) == 2048
    topk_capacity = int(topk_capacity)
    candidate_enabled = bool(candidate_enabled)
    candidate_topk = int(candidate_topk)

    @cbd.kernel(profile=cbd.ProfileSpec(name="QuantLightningIndexer", op_type="QuantLightningIndexer", inputs=(
                "query_data", "profile_key", "weights", "query_scale_data", "profile_key_scale", "cu_seqlens_q",
                "seqused_q", "seqused_k", "cmp_residual_k", "block_table",),
                outputs=("final_sparse_indices_data", "profile_sparse_values")
                + (("final_candidate_indices_data", "profile_candidate_length") if candidate_enabled else ())))
    def qli_kernel(query_data: cbd.Tensor, key_data: cbd.Tensor, weights: cbd.Tensor,
                   query_scale_data: cbd.Tensor, key_scale_data: cbd.Tensor, key_stride0,
                   key_dequant_scale_stride0, cu_seqlens_q: cbd.Tensor, seqused_q: cbd.Tensor,
                   seqused_k: cbd.Tensor, cmp_residual_k: cbd.Tensor, cmp_ratio, mask_mode,
                   block_table: cbd.Tensor, key_out: cbd.Tensor, candidate_key_out: cbd.Tensor,
                   sparse_indices_address, sparse_value_bits_address, candidate_indices_address,
                   candidate_value_bits_address, candidate_length: cbd.Tensor, worker_count, total_q,
                   batch_count, tokens, max_tasks_per_batch, key_rows, scale_rows, metadata: cbd.Tensor,
                   task_count, final_sparse_indices_data: cbd.Tensor, final_sparse_values_data: cbd.Tensor,
                   final_candidate_indices_data: cbd.Tensor, final_candidate_bits_data: cbd.Tensor,
                   return_values, merge_workers, output_offset_address, profile_key: cbd.Tensor,
                   profile_key_scale: cbd.Tensor, profile_sparse_values: cbd.Tensor,
                   profile_candidate_length: cbd.Tensor):
        ld_enabled = metadata[LD_RECORD_START, 0] != 0
        topk = cbd.dtypes.int32(final_sparse_indices_data.shape[2]) if dynamic_topk else topk_capacity
        final_sparse_indices = final_sparse_indices_data.view(total_q, topk)
        sparse_indices = cbd.make_tensor(
            cbd.tensor.make_pointer(cbd.dtypes.int32, cbd.dtypes.int64(sparse_indices_address), cbd.MemLoc.GM),
            cbd.make_layout((worker_count * 2 * work_rows, topk), stride=(topk, 1)))
        sparse_value_bits = cbd.make_tensor(
            cbd.tensor.make_pointer(cbd.dtypes.uint16, cbd.dtypes.int64(sparse_value_bits_address), cbd.MemLoc.GM),
            cbd.make_layout((worker_count * 2 * work_rows, topk), stride=(topk, 1)))
        final_sparse_bits = final_sparse_values_data.view(total_q, topk).view(dtype=cbd.dtypes.uint16)
        final_candidate_indices = final_candidate_indices_data.view(total_q, candidate_topk)
        final_candidate_bits = final_candidate_bits_data
        candidate_indices = cbd.make_tensor(
            cbd.tensor.make_pointer(cbd.dtypes.int32, cbd.dtypes.int64(candidate_indices_address), cbd.MemLoc.GM),
            cbd.make_layout((worker_count * 2 * work_rows, candidate_topk), stride=(candidate_topk, 1)))
        candidate_value_bits = cbd.make_tensor(
            cbd.tensor.make_pointer(cbd.dtypes.uint16, cbd.dtypes.int64(candidate_value_bits_address), cbd.MemLoc.GM),
            cbd.make_layout((worker_count * 2 * work_rows, candidate_topk), stride=(candidate_topk, 1)))
        query = query_data.flatten(0, 1)
        query_scale = query_scale_data.flatten(0, 1)
        key = key_data
        key_scale = key_scale_data
        sequences = _QliSequences(cu_seqlens_q, seqused_q, seqused_k, cmp_residual_k)
        QliFusedKernel(
            topk_capacity, candidate_enabled, candidate_topk, mask_mode, cmp_ratio, cu_seqlens_q.shape[0] > 0,
            seqused_q.shape[0] > 0, seqused_k.shape[0] > 0, block_table.shape[0] > 0, key_copy_rows,
            TILE_N if tnd_layout else profile_key.shape[1], query_head_count, query_tile_rows, metadata,
            output_offset_address, return_values, streaming_mode, tnd_layout, rank=topk if dynamic_topk else None)(
            _QliInputs(query=query, key=key, weights=weights, query_scale=query_scale, key_scale=key_scale,
            key_stride0=key_stride0, key_dequant_scale_stride0=key_dequant_scale_stride0, block_table=block_table),
            _TaskOutputs(key_out=key_out, candidate_key_out=candidate_key_out, sparse_indices=sparse_indices,
            sparse_value_bits=sparse_value_bits, candidate_indices=candidate_indices,
            candidate_value_bits=candidate_value_bits, candidate_length=candidate_length), sequences,
            _KernelSchedule(total_q=total_q, batch_count=batch_count, tokens=tokens, metadata=metadata),
            _KernelMergeOutputs(final_indices=final_sparse_indices, final_bits=final_sparse_bits,
            final_candidates=final_candidate_indices, final_candidate_bits=final_candidate_bits))
        if ld_enabled:
            cbd.global_sync_all()
            # 显式 UB 视图复用已排空的阶段空间，不重置 RingBuffer 编译期资源。
            merge_rows = _MergeRows(rows=total_q, cu_seqlens_q=cu_seqlens_q, query_tile_rows=query_tile_rows,
                                    workspace_stride=work_rows, has_cu=cu_seqlens_q.shape[0] > 0)
            fd_row = LD_RECORD_START + cbd.get_block_idx() * 2 + cbd.get_subblock_id()
            fd_tokens = cbd.dtypes.int64(tokens)
            if metadata[fd_row, 0] != 0:
                fd_batch = metadata[fd_row, 1]
                if seqused_k.shape[0] > 0:
                    fd_tokens = cbd.dtypes.int64(seqused_k[fd_batch])
                elif cbd.const_expr(tnd_layout) and block_table.shape[0] > 0:
                    fd_tokens = cbd.dtypes.int64(block_table[fd_batch + 1] - block_table[fd_batch])
            whole_scores = _whole_score_layout(total_q, key_out.shape[0], work_rows, tokens,
                                               metadata, return_values, output_offset_address,
                                               not streaming_mode and topk_capacity <= 2048 and candidate_topk <= 2048,
                                               CANDIDATE_BLOCK_SIZE if candidate_enabled else 1, tnd_layout)
            blocks_fit = fd_tokens <= candidate_topk * CANDIDATE_BLOCK_SIZE
            native_rows = metadata[METADATA_ROWS - 1, METADATA_FIELDS - 1] < 0
            select_whole_row = (whole_scores and fd_tokens <= WHOLE_TOKEN_TRUNK
                                and (not candidate_enabled or (native_rows and blocks_fit)))
            if select_whole_row:
                WholeRowTopK(topk_capacity, WHOLE_TOKEN_TRUNK, rank=topk if dynamic_topk else None)(key_out,
                             final_sparse_indices, final_sparse_bits, metadata, merge_rows, sequences, fd_tokens,
                             mask_mode, cmp_ratio, 1)
            else:
                token_buffers = _MergeBuffers(partial_indices=sparse_indices, partial_bits=sparse_value_bits,
                                              indices=final_sparse_indices, bits=final_sparse_bits, metadata=metadata)
                token_options = _MergeOptions(output_offset_address=output_offset_address, need_values=return_values)
                if candidate_enabled:
                    CandidateLdMergeStage(topk_capacity, split_count, candidate_optimized=True,
                                          rank=topk if dynamic_topk else None)(token_buffers, merge_rows, token_options)
                else:
                    LdMergeStage(topk, split_count)(token_buffers, merge_rows, token_options)

            if candidate_enabled:
                cbd.vec_sync_all()
                if metadata[fd_row, 0] != 0 and fd_tokens > candidate_topk * CANDIDATE_BLOCK_SIZE:
                    if whole_scores and fd_tokens <= WHOLE_CANDIDATE_TRUNK * CANDIDATE_BLOCK_SIZE:
                        WholeRowTopK(candidate_topk, WHOLE_CANDIDATE_TRUNK)(candidate_key_out, final_candidate_indices,
                                     final_candidate_bits, metadata, merge_rows, sequences, fd_tokens, mask_mode,
                                     cmp_ratio, CANDIDATE_BLOCK_SIZE)
                    else:
                        CandidateLdMergeStage(
                            candidate_topk, split_count, candidate_optimized=True)(
                            _MergeBuffers(partial_indices=candidate_indices, partial_bits=candidate_value_bits,
                            indices=final_candidate_indices, bits=final_candidate_bits, metadata=metadata), merge_rows,
                            _MergeOptions(output_offset_address=0, need_values=0))

    @cbd.host
    def run_fused_cv(query_data: cbd.Tensor, weights: cbd.Tensor, query_scale_bytes: cbd.Tensor,
                     cu_seqlens_q: cbd.Tensor, seqused_q: cbd.Tensor, seqused_k: cbd.Tensor,
                     cmp_residual_k: cbd.Tensor, cmp_ratio, mask_mode, block_table: cbd.Tensor,
                     workspace: cbd.Tensor, workspace_address, candidate_length_buffer: cbd.Tensor,
                     metadata_flat: cbd.Tensor, final_sparse_indices_data: cbd.Tensor, value_buffer: cbd.Tensor,
                     candidate_indices_output: cbd.Tensor, return_values, output_offset_address,
                     profile_key: cbd.Tensor, key_scale_bytes: cbd.Tensor, tnd_key_rows: cbd.Tensor,
                     tnd_scale_rows: cbd.Tensor, specialization: cbd.Constexpr[str]):
        worker_count = workspace.shape[0]
        batch_count = max(1, cu_seqlens_q.shape[0] - 1)
        if cbd.const_expr(tnd_layout):
            tokens = profile_key.shape[0]
        else:
            pa_block_size = profile_key.shape[1]
            tokens = block_table.shape[1] * pa_block_size
        topk = final_sparse_indices_data.shape[2]
        total_q = query_data.shape[0]
        # 原始张量保留 profiling 形状，计算别名显式沿用物理页跨度。
        key_stride0 = profile_key.stride[0]
        key_dequant_scale_stride0 = key_scale_bytes.stride[0]
        query_scale_data = query_scale_bytes.view(dtype=cbd.dtypes.float8_e8m0)
        profile_key_scale = key_scale_bytes.view(dtype=cbd.dtypes.float8_e8m0)
        if cbd.const_expr(tnd_layout):
            key_rows = profile_key.shape[0]
            scale_rows = key_scale_bytes.shape[0]
            key_data = tnd_key_rows
            key_scale_data = tnd_scale_rows.view(dtype=cbd.dtypes.float8_e8m0)
        else:
            key_rows = (profile_key.shape[0] - 1) * (key_stride0 // PACKED_D) + pa_block_size
            scale_rows = (key_scale_bytes.shape[0] - 1) * (key_dequant_scale_stride0 // 4) + pa_block_size
            key_data = profile_key.view(key_rows, PACKED_D)
            key_scale_data = profile_key_scale.view(scale_rows, 2, 2)

        # 一个 workspace 同时持有 CV 临时张量和 LD 原始地址区域。
        rows = worker_count * work_rows
        padded_tokens = (tokens + TILE_N - 1) // TILE_N * TILE_N
        candidate_columns = padded_tokens // CANDIDATE_BLOCK_SIZE if candidate_enabled else 1
        offsets = _workspace_offsets(rows, padded_tokens, candidate_columns, total_q, candidate_topk, topk)
        # AscendC host lowering in 0.8.4 supports pointer + layout here.
        key_out = cbd.make_tensor(cbd.tensor.make_pointer(cbd.dtypes.uint16, workspace_address, cbd.MemLoc.GM),
                                  cbd.make_layout((rows, padded_tokens), stride=(padded_tokens, 1)))
        candidate_key_out = cbd.make_tensor(
            cbd.tensor.make_pointer(cbd.dtypes.uint16, workspace_address + offsets.candidate_key, cbd.MemLoc.GM),
            cbd.make_layout((rows, candidate_columns), stride=(candidate_columns, 1)))
        final_candidate_bits_data = cbd.make_tensor(
            cbd.tensor.make_pointer(cbd.dtypes.uint16, workspace_address + offsets.candidate_bits, cbd.MemLoc.GM),
            cbd.make_layout((total_q, candidate_topk), stride=(candidate_topk, 1)))
        if cbd.const_expr(candidate_enabled):
            candidate_length = candidate_length_buffer.view(candidate_length_buffer.shape[0])
            final_candidate_indices_data = candidate_indices_output
        else:
            candidate_length = cbd.make_tensor(
                cbd.tensor.make_pointer(cbd.dtypes.int32, workspace_address + offsets.disabled_length, cbd.MemLoc.GM),
                cbd.make_layout((total_q * split_count,), stride=(1,)))
            # 候选关闭时仍保持设备入参形状；专用区域随工作区释放。
            final_candidate_indices_data = cbd.make_tensor(
                cbd.tensor.make_pointer(cbd.dtypes.int32, workspace_address + offsets.candidate_output, cbd.MemLoc.GM),
                cbd.make_layout((total_q, N2, 1), stride=(N2, 1, 1)))
        final_sparse_values_data = value_buffer
        sparse_indices_address = workspace_address + offsets.partial_indices
        sparse_value_bits_address = workspace_address + offsets.partial_values
        candidate_indices_address = workspace_address + offsets.partial_candidates
        candidate_value_bits_address = workspace_address + offsets.partial_candidate_bits
        profile_sparse_values = final_sparse_values_data.view(total_q * return_values, N2, topk)
        profile_candidate_length = candidate_length.view(total_q, N2)
        metadata = metadata_flat.view(METADATA_ROWS, METADATA_FIELDS)
        task_count = METADATA_ROWS
        qli_kernel[worker_count](
            query_data, key_data, weights, query_scale_data, key_scale_data, key_stride0,
            key_dequant_scale_stride0, cu_seqlens_q, seqused_q, seqused_k, cmp_residual_k,
            cmp_ratio, mask_mode, block_table, key_out, candidate_key_out, sparse_indices_address,
            sparse_value_bits_address, candidate_indices_address, candidate_value_bits_address,
            candidate_length, worker_count, total_q, batch_count, tokens, 0,  # Reserved device ABI slot.
            key_rows, scale_rows, metadata, task_count, final_sparse_indices_data, final_sparse_values_data,
            final_candidate_indices_data, final_candidate_bits_data, return_values, 0,  # Unused device ABI slot.
            output_offset_address, profile_key, profile_key_scale, profile_sparse_values, profile_candidate_length)

    query_rows_dim = cbd.Dim("T1")
    topk_dim = cbd.Dim("TOPK", min=1, max=topk_capacity) if dynamic_topk else topk_capacity
    block_table_width_dim = cbd.Dim("MAX_BLOCKS")
    partial_rows = cbd.Dim("PARTIAL_ROWS")
    fake = cbd.TensorSpec
    cu_spec = fake((cbd.Dim("CU_LENGTH", min=0),), cbd.dtypes.int32)
    seqused_q_spec = fake((cbd.Dim("SEQUSED_Q_LENGTH", min=0),), cbd.dtypes.int32)
    seqused_k_spec = fake((cbd.Dim("SEQUSED_K_LENGTH", min=0),), cbd.dtypes.int32)
    residual_spec = fake((cbd.Dim("RESIDUAL_LENGTH", min=0),), cbd.dtypes.int32)
    block_table_rows = cbd.Dim("BLOCK_TABLE_ROWS", min=0)
    block_table_spec = fake(
        (block_table_rows,) if tnd_layout else (block_table_rows, block_table_width_dim), cbd.dtypes.int32)
    # Public views retain the original tensor shapes for profiling.
    key_profile_rows = cbd.Dim("PROFILE_KEY_ROWS")
    page_dim = cbd.Dim("PAGE_SIZE", min=16, max=MAX_PA_BLOCK_SIZE)
    key_profile_stride = cbd.Dim("PROFILE_KEY_STRIDE")
    scale_profile_stride = cbd.Dim("PROFILE_SCALE_STRIDE")
    key_profile_shape = (key_profile_rows, N2, PACKED_D) if tnd_layout else (key_profile_rows, page_dim, N2, PACKED_D)
    key_profile_strides = (
        (key_profile_stride, PACKED_D, 1) if tnd_layout else (key_profile_stride, PACKED_D, PACKED_D, 1))
    scale_profile_shape = (key_profile_rows, N2, 2, 2) if tnd_layout else (key_profile_rows, page_dim, N2, 2, 2)
    scale_profile_strides = (scale_profile_stride, 4, 2, 1) if tnd_layout else (scale_profile_stride, 4, 4, 2, 1)
    compiled = cbd.compile(
        run_fused_cv, fake((query_rows_dim, query_head_count, PACKED_D), cbd.dtypes.uint8),
        fake((query_rows_dim, query_head_count), cbd.dtypes.float32),
        fake((query_rows_dim, query_head_count, 2, 2), cbd.dtypes.uint8), cu_spec, seqused_q_spec,
        seqused_k_spec, residual_spec, cbd.dtypes.int32, cbd.dtypes.int32, block_table_spec,
        fake((cbd.Dim("WORKER_COUNT", min=1, max=MAX_CUBE_WORKERS), cbd.Dim("WORKSPACE_PER_CORE")), cbd.dtypes.uint16),
        cbd.dtypes.int64, fake((partial_rows, N2), cbd.dtypes.int32) if candidate_enabled else None,
        fake((METADATA_ELEMENTS,), cbd.dtypes.int32), fake((query_rows_dim, N2, topk_dim), cbd.dtypes.int32),
        fake((query_rows_dim, N2, topk_dim), cbd.dtypes.bfloat16),
        fake((query_rows_dim, N2, candidate_topk), cbd.dtypes.int32) if candidate_enabled else None,
        cbd.dtypes.int64, cbd.dtypes.int64, fake(key_profile_shape, cbd.dtypes.uint8, stride=key_profile_strides),
        fake(scale_profile_shape, cbd.dtypes.uint8, stride=scale_profile_strides),
        fake((key_profile_rows, PACKED_D), cbd.dtypes.uint8, stride=(key_profile_stride, 1)) if tnd_layout else None,
        fake((key_profile_rows, 2, 2), cbd.dtypes.uint8, stride=(scale_profile_stride, 2, 1)) if tnd_layout else None,
        repr(tuple(config)))
    return compiled


def clear_caches():
    """Close cached dynamic executables before and after native export."""
    with _COMPILED_KERNEL_LOCK:
        for compiled in _COMPILED_KERNEL.values():
            compiled.close()
        _COMPILED_KERNEL.clear()


def _get_compiled_fused_runner(config: _RunnerConfig):
    """Cache the dynamic QLI executable, independently of B/T/S2."""
    # DSL native policy is process-wide; never compile a missing runtime binary.
    cache_key = config
    with _COMPILED_KERNEL_LOCK:
        compiled = _COMPILED_KERNEL.get(cache_key)
        if compiled is None:
            compiled = _build_compiled_fused_runner(config)
            _COMPILED_KERNEL[cache_key] = compiled
        return compiled


def _validate_sequence_tensor(name, tensor, shape, device):
    if tensor is None:
        return
    if tuple(tensor.shape) != tuple(shape):
        raise ValueError(f"{name} must have shape {tuple(shape)}")
    if tensor.dtype != torch.int32:
        raise TypeError(f"{name} must be int32")
    if tensor.device != device:
        raise ValueError(f"{name} must be on the same NPU as q")
    if not tensor.is_contiguous():
        raise ValueError(f"{name} must be contiguous")


def _validate_qli_pa_sequences(
    query, cu_seqlens_q, seqused_q, seqused_k, cmp_residual_k, block_table, output_idx_offset, mask_mode, cmp_ratio):
    """校验 PA 分页路径的序列边界、输出偏移与页表元信息。"""
    t = int(query.shape[0])
    if t <= 0:
        raise ValueError("Q must contain at least one T1 row")
    has_cu_seqlens_q = cu_seqlens_q is not None
    batch = int(cu_seqlens_q.numel()) - 1 if has_cu_seqlens_q else 1
    if batch <= 0:
        raise ValueError("Cu_seqlens_q must have shape (B+1,)")

    if has_cu_seqlens_q:
        _validate_sequence_tensor("cu_seqlens_q", cu_seqlens_q, (batch + 1,), query.device)
    _validate_sequence_tensor("output_idx_offset", output_idx_offset, (t, 1), query.device)
    _validate_sequence_tensor("seqused_q", seqused_q, (batch,), query.device)
    _validate_sequence_tensor("seqused_k", seqused_k, (batch,), query.device)
    if int(mask_mode) == 3 and int(cmp_ratio) != 1:
        if cmp_residual_k is None:
            raise ValueError("Cmp_residual_k is required for mask_mode=3 and cmp_ratio!=1")
        _validate_sequence_tensor("cmp_residual_k", cmp_residual_k, (batch,), query.device)
    elif cmp_residual_k is not None:
        raise ValueError("Cmp_residual_k must be None unless mask_mode=3 and cmp_ratio!=1")
    if block_table is not None:
        if block_table.ndim != 2 or int(block_table.shape[0]) != batch:
            raise ValueError("Block_table must have shape (B,max_num_blocks_per_seq)")
        if block_table.dtype != torch.int32:
            raise TypeError("Block_table must be int32")
        if block_table.device != query.device:
            raise ValueError("Block_table must be on the same NPU as q")
        if not block_table.is_contiguous():
            raise ValueError("Block_table must be contiguous")

    return t, batch, has_cu_seqlens_q


def _validate_qli_candidate(candidate_topk_blocks, candidate_block_size):
    """Candidate 关闭与开启时分别校验配套属性。"""
    if candidate_topk_blocks == -1:
        if candidate_block_size != -1:
            raise ValueError("Candidate_block_size must be -1 when candidate is disabled")
    elif candidate_topk_blocks <= 0 or candidate_block_size != CANDIDATE_BLOCK_SIZE:
        raise ValueError("Candidate requires positive topk_blocks and block_size=8")


def _validate_qli_compute_attributes(topk, mask_mode, cmp_ratio):
    """校验选择容量、掩码模式与压缩比例的支持范围。"""
    if int(topk) < 1 or int(topk) > 8192:
        raise ValueError(f"topk must be in [1, 8192], got {topk}")
    if int(mask_mode) not in (0, 3):
        raise ValueError("Mask_mode must be 0 or 3")
    if int(cmp_ratio) < 1 or int(cmp_ratio) > 128:
        raise ValueError("Cmp_ratio must be in [1,128]")


def _prepare_key_storage(key, key_dequant_scale, block_table, tnd_layout):
    if tnd_layout:
        if block_table is not None:
            raise ValueError("Block_table must be None for TND K")
        _tnd_axis0_stride(key, "k", (PACKED_D, 1), PACKED_D)
        _tnd_axis0_stride(key_dequant_scale, "descale_k", (4, 2, 1), 4)
        key_storage_rows = int(key.shape[0])
    else:
        if key.stride(0) % KEY_STORAGE_ROW_ELEMENTS:
            if tuple(key.stride()[1:]) != (PACKED_D, PACKED_D, 1):
                raise ValueError("K only supports non-contiguous storage on axis 0")
            if key.stride(0) < key.shape[1] * PACKED_D or key.stride(0) % 32:
                raise ValueError("K page stride must be non-overlapping and 32B aligned")
            key = key.contiguous()
        _, key_storage_rows = _pa_axis0_storage_rows(key, "k", (PACKED_D, PACKED_D, 1), KEY_STORAGE_ROW_ELEMENTS)
        _pa_axis0_storage_rows(key_dequant_scale, "descale_k", (KEY_SCALE_STORAGE_ROW_ELEMENTS, 2 * 2, 2, 1),
                               KEY_SCALE_STORAGE_ROW_ELEMENTS)
    return key, key_storage_rows


def _validate_public_tensor_contract(
    query, key, weights, query_dequant_scale, key_dequant_scale, quant_mode, layout_q, layout_k, tnd_layout):
    if int(quant_mode) != 1:
        raise ValueError("Quant_lightning_indexer supports MXFP4 quant_mode=1 only")
    if layout_q != "TND":
        raise ValueError("Expected a normalized TND query layout")
    if layout_k not in ("PA_BBND", "TND"):
        raise ValueError("Expected TND or PA_BBND key storage")
    if query.device.type != "npu" or key.device.type != "npu":
        raise ValueError("Quant_lightning_indexer requires NPU q/k tensors")
    if query.dtype != torch.uint8 or key.dtype != torch.uint8:
        raise TypeError("Public q/k storage must be uint8 packed MXFP4")
    if key.ndim != (3 if tnd_layout else 4):
        expected_rank = 3 if tnd_layout else 4
        raise ValueError(f"{layout_k} key must have rank {expected_rank}, got shape {tuple(key.shape)}")
    if key.shape[-2] != N2 or key.shape[-1] != PACKED_D:
        raise ValueError(
            f"Parameter key requires one head and {PACKED_D} packed MXFP4 bytes per token, got shape {tuple(key.shape)}"
        )
    if tuple(weights.shape) != tuple(query.shape[:2]) or weights.dtype != torch.float32:
        raise ValueError("W must be FP32 with shape (T1,N1)")
    if query_dequant_scale is None:
        raise ValueError("Parameter query_dequant_scale is required")
    expected_q_scale = (*query.shape[:2], LOGICAL_D // 64, 2)
    if tuple(query_dequant_scale.shape) != expected_q_scale:
        raise ValueError(
            f"Parameter query_dequant_scale must have shape {expected_q_scale}, got {tuple(query_dequant_scale.shape)}")
    if key_dequant_scale is None:
        raise ValueError("Parameter key_dequant_scale is required")
    expected_k_scale = tuple(key.shape[:-1]) + (2, 2)
    if tuple(key_dequant_scale.shape) != expected_k_scale:
        raise ValueError(
            f"{layout_k} key_dequant_scale must have shape {expected_k_scale}, got {tuple(key_dequant_scale.shape)}")
    if key.device != query.device or key_dequant_scale.device != query.device:
        raise ValueError("Q, k and descale_k must share an NPU device")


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


# 临时缓冲区保持独立的 512 字节对齐起点；仅合并分配，不改变 Kernel 布局。
_WORKSPACE_ALIGNMENT = 512


def _workspace_aligned(size):
    return (size + _WORKSPACE_ALIGNMENT - 1) // _WORKSPACE_ALIGNMENT * _WORKSPACE_ALIGNMENT


def _workspace_offsets(rows, tokens, candidate_columns, total_q, candidates, topk, candidate_length_elements=None):
    """共享工作区字节布局。指定候选长度元素数时直接返回分配大小。"""
    candidate_key = _workspace_aligned(rows * tokens * 2)
    candidate_bits = candidate_key + _workspace_aligned(rows * candidate_columns * 2)
    partial_indices = candidate_bits + _workspace_aligned(total_q * candidates * 2)
    partial_values = partial_indices + _workspace_aligned(rows * 2 * topk * 4)
    partial_candidates = partial_values + _workspace_aligned(rows * 2 * topk * 2)
    partial_candidate_bits = partial_candidates + _workspace_aligned(rows * 2 * candidates * 4)
    candidate_output = partial_candidate_bits + _workspace_aligned(rows * 2 * candidates * 2)
    if candidate_length_elements == 0:
        return candidate_output
    disabled_length = candidate_output + _workspace_aligned(total_q * 4)
    if candidate_length_elements is not None:
        return disabled_length + _workspace_aligned(candidate_length_elements * 4)
    return _WorkspaceOffsets(candidate_key=candidate_key, candidate_bits=candidate_bits,
                             partial_indices=partial_indices, partial_values=partial_values,
                             partial_candidates=partial_candidates, partial_candidate_bits=partial_candidate_bits,
                             candidate_output=candidate_output, disabled_length=disabled_length)


def _construct_workspace(device, rows, tokens, topk, candidate_enabled, candidates, total_q, split_count, worker_count):
    columns = tokens // CANDIDATE_BLOCK_SIZE if candidate_enabled else 1
    candidate_length_elements = 0 if candidate_enabled else total_q * split_count
    size = _workspace_offsets(rows, tokens, columns, total_q, candidates, topk, candidate_length_elements)
    elements_per_core = (size // 2 + worker_count - 1) // worker_count
    return torch.empty((worker_count, elements_per_core), dtype=torch.uint16, device=device)


def quant_lightning_indexer(q: torch.Tensor, k: torch.Tensor, w: torch.Tensor, descale_q: torch.Tensor,
                            descale_k: torch.Tensor, cu_seqlens_q: Optional[torch.Tensor] = None,
                            cu_seqlens_k: Optional[torch.Tensor] = None, seqused_q: Optional[torch.Tensor] = None,
                            seqused_k: Optional[torch.Tensor] = None, cmp_residual_k: Optional[torch.Tensor] = None,
                            block_table: Optional[torch.Tensor] = None,
                            output_idx_offset: Optional[torch.Tensor] = None, metadata: Optional[torch.Tensor] = None,
                            *, topk: int, quant_mode: int, max_seqlen_q: int = -1, mask_mode: int = 0,
                            cmp_ratio: int = 1, layout_q: str = "TND", layout_k: str = "TND",
                            return_value: bool = False, candidate_topk_blocks: int = -1, candidate_block_size: int = -1
                            ) -> tuple[torch.Tensor, ...]:
    """在 NPU 上执行公开的 N1=1..32、MXFP4 QLI 接口。

    cu_seqlens_q 描述 TND 查询边界；seqused_k 给出每个 batch 的有效 K 长度。
    PA_BBND 通过 block_table 映射物理页，TND K 使用序列边界。
    metadata 决定完整任务及 LD 分片，具体 CV 切块由编译配置选择。
    """
    if q is None:
        raise TypeError("q must be a Tensor, got None")
    if k is None:
        raise TypeError("k must be a Tensor, got None")
    if w is None:
        raise TypeError("w (weights) must be a Tensor, got None")
    if descale_q is None:
        raise TypeError("descale_q (Q scale) must be a Tensor, got None")
    if descale_k is None:
        raise TypeError("descale_k (K scale) must be a Tensor, got None")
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
        for name, tensor, shape in (("q", q, (batch_size, query_length, query_heads, PACKED_D)),
                                    ("w", w, (batch_size, query_length, query_heads)),
                                    ("descale_q", descale_q, (batch_size, query_length, query_heads, 2, 2))):
            if tensor is None or tuple(tensor.shape) != shape or not tensor.is_contiguous():
                raise ValueError(f"BSND {name} must be contiguous with shape {shape}")
        q = q.view(-1, query_heads, PACKED_D)
        w = w.view(-1, query_heads)
        descale_q = descale_q.view(-1, query_heads, 2, 2)
        cu_seqlens_q = torch.arange(batch_size + 1, dtype=torch.int32, device=q.device) * query_length
        if output_idx_offset is not None:
            if tuple(output_idx_offset.shape) != (batch_size, query_length, 1):
                raise ValueError("BSND output_idx_offset must have shape (B,S1,1)")
            output_idx_offset = output_idx_offset.view(-1, 1)
        if int(max_seqlen_q) == -1:
            max_seqlen_q = query_length
        if layout_k == "BSND":
            if k.ndim != 4 or int(k.shape[0]) != batch_size or tuple(k.shape[2:]) != (N2, PACKED_D):
                raise ValueError("BSND K must have shape (B,S2,1,64)")
            if descale_k is None or tuple(descale_k.shape) != (*k.shape[:-1], 2, 2):
                raise ValueError("BSND descale_k must have shape (B,S2,1,2,2)")
            if not k.is_contiguous() or not descale_k.is_contiguous():
                raise ValueError("BSND K and descale_k must be contiguous")
            key_length = int(k.shape[1])
            if key_length <= 0 or batch_size * key_length >= 2**31:
                raise ValueError("BSND key capacity must be positive and fit int32")
            k = k.view(-1, N2, PACKED_D)
            descale_k = descale_k.view(-1, N2, 2, 2)
            cu_seqlens_k = torch.arange(batch_size + 1, dtype=torch.int32, device=q.device) * key_length
            layout_k = "TND"
        layout_q = "TND"
    if descale_q is not None and descale_q.dtype == torch.float8_e8m0fnu:
        descale_q = descale_q.view(torch.uint8)
    if descale_k is not None and descale_k.dtype == torch.float8_e8m0fnu:
        descale_k = descale_k.view(torch.uint8)
    if q.ndim != 3 or tuple(q.shape[1:]) != (query_heads, PACKED_D):
        raise ValueError("QLI requires N1=1..32 and logical D=128")
    tnd_layout = layout_k == "TND"
    if not -1 <= int(max_seqlen_q) < 2**31:
        raise ValueError("Max_seqlen_q must be in [-1, 2147483647]")
    if metadata is None:
        raise ValueError("Metadata is required; call quant_lightning_indexer_metadata before this operator")
    query_heads = int(q.shape[1])
    query_tile_rows = min(QUERY_TILE_ROWS, 256 // query_heads)
    work_rows = OWNER_PACK_ROWS if query_heads == 32 else query_tile_rows
    query, key, weights = q, k, w
    query_dequant_scale, key_dequant_scale = descale_q, descale_k
    _validate_public_tensor_contract(
        query, key, weights, query_dequant_scale, key_dequant_scale, quant_mode, layout_q, layout_k, tnd_layout)
    key, key_storage_rows = _prepare_key_storage(key, key_dequant_scale, block_table, tnd_layout)
    _validate_qli_candidate(candidate_topk_blocks, candidate_block_size)
    # Keep this as a Python/JIT specialization constant. Disabled launches
    # compile out Candidate block-max, key generation, TopK and UB resources.
    candidate_enabled = int(candidate_topk_blocks) > 0
    use_native_capacity = int(candidate_topk_blocks) == 2048
    if use_native_capacity and query_heads < 32:
        # Zero-contribution heads reuse the 32-head device layout while
        # metadata continues to describe the caller's actual query and heads.
        padding = 32 - query_heads
        query = torch.nn.functional.pad(query, (0, 0, 0, padding))
        weights = torch.nn.functional.pad(weights, (0, padding))
        query_dequant_scale = torch.nn.functional.pad(query_dequant_scale, (0, 0, 0, 0, 0, padding), value=127)
        query_heads = 32
        work_rows = OWNER_PACK_ROWS
    pa_block_size = TILE_N if tnd_layout else int(key.shape[1])
    if pa_block_size <= 0 or pa_block_size > MAX_PA_BLOCK_SIZE or pa_block_size % PA_BLOCK_ALIGNMENT != 0:
        raise ValueError("PA block_size must be a multiple of 16 in (0, 1024]")
    _validate_qli_compute_attributes(topk, mask_mode, cmp_ratio)
    if query_dequant_scale.dtype != torch.uint8:
        raise TypeError("Descale_q must use uint8 E8M0 storage")
    if key_dequant_scale.dtype != torch.uint8:
        raise TypeError("Descale_k must use uint8 E8M0 storage")
    for name, tensor in (("w", weights), ("descale_q", query_dequant_scale)):
        if tensor.device != query.device:
            raise ValueError(f"{name} must be on the same NPU as q")
        if not tensor.is_contiguous():
            raise ValueError(f"{name} must be contiguous")
    if not query.is_contiguous():
        raise ValueError("Q must be contiguous")

    t, batch, has_cu_seqlens_q = _validate_qli_pa_sequences(query, cu_seqlens_q, seqused_q, seqused_k, cmp_residual_k,
        block_table, output_idx_offset, mask_mode, cmp_ratio)
    has_seqused_q = seqused_q is not None
    has_seqused_k = seqused_k is not None
    if tnd_layout:
        if cu_seqlens_k is None:
            if batch != 1:
                raise ValueError("Cu_seqlens_k is required for multiple TND batches")
        else:
            _validate_sequence_tensor("cu_seqlens_k", cu_seqlens_k, (batch + 1,), query.device)
    has_block_table = cu_seqlens_k is not None if tnd_layout else block_table is not None
    logical_k_capacity = (key_storage_rows if tnd_layout
                          else (int(block_table.shape[1]) if has_block_table else int(key.shape[0])) * pa_block_size)
    tokens_pad = ceil_div(logical_k_capacity, TILE_N) * TILE_N
    if tokens_pad <= 0:
        raise ValueError("K storage must expose at least one PA page")
    invalid_type = metadata.dtype != torch.int32 or metadata.ndim != 1
    invalid_layout = metadata.numel() != METADATA_ELEMENTS or not metadata.is_contiguous()
    if invalid_type or invalid_layout:
        raise ValueError("Metadata must be contiguous int32 [1024] in ASC LI/LD boundary format")
    if metadata.device != q.device:
        raise ValueError("Metadata must be on the same device as q")

    # Reuse the metadata allocation for absent dynamic inputs. Zero-length
    # axes guard their loads, and metadata stays alive across the launch.
    empty_sequence = (metadata[:0] if not (has_cu_seqlens_q and has_seqused_q and has_seqused_k and has_block_table
                      and cmp_residual_k is not None) else None)
    cu_kernel = cu_seqlens_q if has_cu_seqlens_q else empty_sequence
    seqused_q_kernel = seqused_q if has_seqused_q else empty_sequence
    seqused_k_kernel = seqused_k if has_seqused_k else empty_sequence
    cmp_residual_kernel = cmp_residual_k if cmp_residual_k is not None else empty_sequence
    block_table_kernel = ((cu_seqlens_k if tnd_layout else block_table) if has_block_table
                          else (empty_sequence if tnd_layout else empty_sequence.view(0, 1)))

    # Workspace capacity; AICPU metadata owns the actual shard boundaries.
    split_count = _merge_part_capacity(topk)
    device_index = q.device.index
    stream = torch.npu.current_stream(device_index)
    worker_count = int(cbd.get_platform_info(stream=stream).cube_core_num)
    if not 1 <= worker_count <= LD_RECORD_START:
        raise RuntimeError(f"Unsupported Cube core count {worker_count}; LI metadata supports 1..{LD_RECORD_START}")
    workspace_row_count = worker_count * work_rows
    shard_pad = tokens_pad
    # Public outputs and GM scratch are allocation-only Torch calls.  The
    # fused kernel writes every public row, including invalid/padded rows.
    candidate_count = max(0, int(candidate_topk_blocks))
    kernel_candidate_count = max(1, candidate_count)
    workspace = _construct_workspace(query.device, workspace_row_count, shard_pad, int(topk), candidate_enabled,
                                     kernel_candidate_count, t, split_count, worker_count)
    # 输出不与大型临时工作区共享存储，避免调用方持有结果时延长工作区寿命。
    if candidate_enabled:
        candidate_length = torch.empty((t * split_count, N2), dtype=torch.int32, device=query.device)
        candidate_length_output = candidate_length[:t]
        final_candidate_indices = torch.empty((t, N2, kernel_candidate_count), dtype=torch.int32, device=query.device)
    else:
        candidate_length_output = torch.empty(0, dtype=torch.int32, device=query.device)
        final_candidate_indices = torch.empty(0, dtype=torch.int32, device=query.device)
    final_sparse_indices = torch.empty((t, N2, int(topk)), dtype=torch.int32, device=query.device)
    value_buffer = torch.empty((t, N2, int(topk)), dtype=torch.bfloat16, device=query.device)
    sparse_values_output = value_buffer if return_value else torch.empty(0, dtype=torch.bfloat16, device=query.device)
    topk_capacity = _topk_capacity(topk) if use_native_capacity else int(topk)
    _get_compiled_fused_runner(
        _RunnerConfig(topk=topk_capacity, candidate_enabled=candidate_enabled,
        candidate_topk=kernel_candidate_count, key_copy_rows=_key_copy_rows(pa_block_size, tnd_layout),
        split_count=_merge_part_capacity(topk_capacity), n1=query_heads, query_tile_rows=query_tile_rows,
        streaming_mode=bool(not candidate_enabled and int(topk) == 512 and query_heads == 32 and query_tile_rows == 6
        # Byte-cache and streaming producers require a complete query tile.
        and t >= query_tile_rows and (int(max_seqlen_q) < 0 or int(max_seqlen_q) >= query_tile_rows)
        and logical_k_capacity > 65536 and batch < worker_count and t <= worker_count * query_tile_rows
        and not tnd_layout), tnd_layout=tnd_layout))(query, weights, query_dequant_scale, cu_kernel, seqused_q_kernel,
        seqused_k_kernel, cmp_residual_kernel, int(cmp_ratio), int(mask_mode), block_table_kernel, workspace,
        workspace.data_ptr(), *((candidate_length,) if candidate_enabled else ()), metadata, final_sparse_indices,
        value_buffer, *((final_candidate_indices,) if candidate_enabled else ()), int(bool(return_value)),
        0 if output_idx_offset is None else output_idx_offset.data_ptr(), key, key_dequant_scale,
        *((key.squeeze(1), key_dequant_scale.squeeze(1)) if tnd_layout else ()))

    if output_idx_offset is not None:
        output_idx_offset.record_stream(stream)

    return (final_sparse_indices.view(*output_prefix, N2, int(topk)), sparse_values_output.view(*output_prefix,
            N2, int(topk)) if return_value else sparse_values_output.reshape(-1),
            final_candidate_indices.view(*output_prefix, N2, candidate_count) if candidate_enabled
            else final_candidate_indices.reshape(-1), candidate_length_output.view(*output_prefix, N2)
            if candidate_enabled else candidate_length_output.reshape(-1))


_TOPK_CAPACITIES = (512, 2048, 8192)


def _topk_capacity(topk):
    return next(capacity for capacity in _TOPK_CAPACITIES if topk <= capacity)


def _merge_part_capacity(topk):
    return max(1, min(MAX_MERGE_PARTS, STREAM_TOPK_TRUNK_LEN // int(topk)))


def _key_copy_rows(page_size, tnd_layout):
    # Keep the existing wide DMA for common page sizes. Every other legal page
    # is aligned to at least 16 rows, so the same 16-row copy never crosses it.
    if tnd_layout:
        return TILE_N
    if page_size % 128 == 0:
        return 128
    if page_size % 64 == 0:
        return 64
    return PA_BLOCK_ALIGNMENT


def _export_variants():
    """Enumerate export profiles with dynamic tensor axes."""
    import json

    defaults = {"topk": 512, "candidate_enabled": True, "candidate_topk": 2048, "mask_mode": 3, "cmp_ratio": 1,
                "has_cu_seqlens_q": True, "has_seqused_q": True, "has_seqused_k": True, "has_block_table": True,
                "pa_block_size": 128, "split_count": 8, "n1": 32, "query_tile_rows": 6, "tnd_layout": False}
    profiles = []
    for enabled in (False, True):
        capacities = _TOPK_CAPACITIES if enabled else (CACHED_TOPK_COUNT,)
        candidate_topk = 2048 if enabled else 1
        for capacity in capacities:
            for tnd, page in ((False, 16), (False, 64), (False, 128), (True, TILE_N)):
                profiles.append(dict(topk=capacity, candidate_enabled=enabled, candidate_topk=candidate_topk,
                                pa_block_size=page, tnd_layout=tnd))
    profile_path = os.environ.get("CANNBOTDSL_DS41_PROFILES")
    if profile_path:
        with open(profile_path, encoding="utf-8") as stream:
            profiles = json.load(stream).get("qli", profiles)
    exported = set()
    for profile in profiles:
        unknown = set(profile) - set(defaults)
        if unknown:
            raise ValueError(f"Unknown export profile fields: {sorted(unknown)}")
        config = dict(defaults, **profile)
        if config["candidate_enabled"] and config["candidate_topk"] == 2048:
            config["n1"] = 32
            config["topk"] = _topk_capacity(config["topk"])
            config["split_count"] = _merge_part_capacity(config["topk"])
        config["key_copy_rows"] = _key_copy_rows(config["pa_block_size"], config["tnd_layout"])
        runner_config = _RunnerConfig(
            **{name: config[name] for name in _RunnerConfig._fields if name != "streaming_mode"}, streaming_mode=False)
        if runner_config in exported:
            continue
        exported.add(runner_config)
        yield runner_config
        standard_tile = config["topk"] == 512 and config["n1"] == 32 and config["query_tile_rows"] == 6
        sparse_pa = not config["tnd_layout"] and not config["candidate_enabled"]
        if sparse_pa and standard_tile:
            yield runner_config._replace(streaming_mode=True, tnd_layout=False)


@cbd.aot.compile_cache
def _compile_export_variant(topk, candidate_enabled, candidate_topk, key_copy_rows, split_count, n1, query_tile_rows,
                            streaming_mode, tnd_layout):
    return _build_compiled_fused_runner(_RunnerConfig(topk, candidate_enabled, candidate_topk, key_copy_rows,
                                        split_count, n1, query_tile_rows, streaming_mode, tnd_layout))


@cbd.aot.export("qli")
def export_qli():
    """Collect the configured variants for Native AOT."""
    for variant in _export_variants():
        _compile_export_variant(*variant)


class QliTndCube(QliCube):
    @cbd.jit
    def prefetch_key(self, key, key_scale, block_table, batch_idx, actual_s2, key_stride0, key_dequant_scale_stride0,
                     has_block_table, token_tile, qk_handoff):
        key_write = self.k_l1.next_write()
        scale_write = self.k_scale_l1.next_write()
        base = cbd.dtypes.int64(0)
        if has_block_table:
            base = cbd.dtypes.int64(block_table[batch_idx])
        logical_row = token_tile * TILE_N
        count = min(cbd.dtypes.int64(self.key_tile_columns), cbd.dtypes.int64(actual_s2) - logical_row)
        source_row = base + logical_row
        # Tile windows pin the full NZ frame while the dynamic source slice
        # keeps the copy height clamped to the available key rows.
        cbd.mem_copy(cbd.from_tensor(key_write, dtype=cbd.dtypes.uint8,
                     layout=cbd.make_layout((self.key_tile_columns, PACKED_D)), data_format="nz"),
                     key[source_row:source_row + count, None])
        cbd.mem_copy(cbd.tile_slice(scale_write, (4, self.key_tile_columns), (0, 0)),
                     key_scale[source_row:source_row + count, None, None].flatten(1, 2).permute(1, 0),
                     options=self.scale_b)


class OwnerTndCube512(OwnerCube512):
    prefetch_key = QliTndCube.prefetch_key


def _tnd_axis0_stride(tensor, name, inner_strides, row_bytes):
    if tensor.shape[0] <= 0 or tuple(tensor.stride()[1:]) != inner_strides:
        raise ValueError(f"{name} requires positive T2 and contiguous inner axes")
    stride = int(tensor.stride(0))
    if stride != row_bytes:
        raise ValueError(f"{name} must be contiguous in TND layout")
    return stride
