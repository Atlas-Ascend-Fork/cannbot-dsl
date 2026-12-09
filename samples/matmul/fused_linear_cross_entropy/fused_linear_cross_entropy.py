# Copyright (c) 2026 CANN Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Ascend 950 BF16 projection and row-wise CE with Cube-to-Vector handoff."""

__all__ = ["fused_linear_ce_forward", "fused_linear_ce_backward"]

from functools import lru_cache
from operator import index
import threading

import torch
import torch_npu  # noqa: F401

from cannbotdsl import (
    Buffer,
    MemLoc,
    Tensor,
    TensorSpec,
    compile as dsl_compile,
    const_expr,
    dtypes,
    from_tensor,
    make_layout,
)
from cannbotdsl.lang.host import host
from cannbotdsl.lang.jit import jit
from cannbotdsl.lang.kernel import kernel
from cannbotdsl.lang.vf import vf
from cannbotdsl.ops import reg as rr
from cannbotdsl.ops.arch import get_block_idx, get_block_num, get_subblock_id
from cannbotdsl.ops.info import get_mem_size, get_platform_info
from cannbotdsl.ops.matmul import matmul
from cannbotdsl.ops.memcpy import copy_options, mem_copy
from cannbotdsl.ops.scalar import load_bypass
from cannbotdsl.ring_buffer import RingBuffer

_BM = 32
_BN = 256
_BK = 64
_VL = 64
_STATE_STRIDE = 16
_LARGE_BM = 128
_LARGE_BK = 128
_MAX_SHARDS = 32
_COMPILE_LOCK = threading.Lock()

_TARGET_DTYPES = {torch.int32: dtypes.int32, torch.int64: dtypes.int64}
_MASK_DTYPES = (torch.bool, torch.uint8)


class _FusedLinearCEKernel:
    """Project each row/vocabulary shard with one AIC and two AIVs."""

    def __init__(
        self, m, h, v, input_dtype, ignore_index, has_mask, backward, blocks, geometry
    ):
        self.m, self.h, self.v = m, h, v
        self.input_dtype, self.ignore_index = input_dtype, ignore_index
        self.has_mask, self.backward, self.blocks = has_mask, backward, blocks
        self.bm, self.bk, self.shards, self.cache_x = geometry
        self.half_bm = self.bm // 2
        self.final_blocks = min(m, blocks * 2)
        self.m_tiles, self.n_tiles, self.k_tiles = m // self.bm, v // _BN, h // self.bk
        self.work_tiles = self.m_tiles * self.shards

    @jit
    def _project(
        self,
        x,
        x_l1,
        weight,
        m_idx,
        n_idx,
        l1_a,
        l1_b,
        l0a,
        l0b,
        l0c,
        cv_ub,
    ):
        n_start = n_idx * _BN
        n_end = n_start + _BN
        bm = self.bm
        result = from_tensor(l0c.next_write(), layout=make_layout((self.bm, _BN)))
        for k_idx in range(self.k_tiles):
            k_start = k_idx * self.bk
            k_end = k_start + self.bk
            mem_copy(
                l1_b.next_write(),
                weight[n_start:n_end, k_start:k_end],
            )
            a_tile = from_tensor(
                l0a.next_write(), layout=make_layout((self.bm, self.bk))
            )
            b_tile = from_tensor(l0b.next_write(), layout=make_layout((_BN, self.bk)))
            if const_expr(self.cache_x):
                mem_copy(a_tile, x_l1[0:bm, k_start:k_end])
            else:
                m_start = m_idx * bm
                m_end = m_start + bm
                mem_copy(l1_a.next_write(), x[m_start:m_end, k_start:k_end])
                mem_copy(a_tile, l1_a.next_read())
            mem_copy(b_tile, l1_b.next_read())
            matmul(
                result,
                a_tile,
                b_tile,
                init=(k_idx == 0),
                unit_flag=3 if k_idx + 1 == self.k_tiles else 2,
            )
        # Two AIVs consume the Fixpipe output while Cube starts the next tile.
        mem_copy(
            cv_ub.next_write(),
            result.partition(dim=0),
            copy_options(unit_flag=3),
        )

    @jit
    def _forward_partial(self, tile, state, selected, row, column, label, first):
        with vf(mode="simd"):
            full = rr.full_mask()
            negative_inf = rr.vreinterpret(
                rr.vdups(0xFF800000, dtypes.uint32, mask=full), dtypes.float32
            )
            maximum = negative_inf
            for offset in range(0, _BN, _VL):
                value = rr.vload(tile, row * _BN + offset)
                maximum = rr.vmax(maximum, value, mask=full)
            maximum = rr.vdup(rr.vreduce_max(maximum, mask=full), mask=full)
            zero = rr.vdups(0.0, dtypes.float32, mask=full)
            old_max = negative_inf
            old_sum = zero
            if not first:
                old_max = rr.vload_broadcast(state, row * _STATE_STRIDE)
                old_sum = rr.vload_broadcast(state, row * _STATE_STRIDE + 8)
            new_max = rr.vmax(old_max, maximum, mask=full)
            # Avoid -inf - -inf for an empty prefix.
            shift = rr.vselect(
                zero, new_max, cond_mask=rr.veq(new_max, negative_inf, mask=full)
            )
            total = rr.vdups(0.0, dtypes.float32, mask=full)
            for offset in range(0, _BN, _VL):
                value = rr.vload(tile, row * _BN + offset)
                total = rr.vadd(
                    total,
                    rr.vexp(rr.vsub(value, shift, mask=full), mask=full),
                    mask=full,
                )
            lane0 = rr.update_mask(1, elem_bits=32)[0]
            scale = rr.vexp(rr.vsub(old_max, shift, mask=full), mask=full)
            previous = rr.vmul(old_sum, scale, mask=full)
            total = rr.vadd(rr.vreduce_sum(total, mask=full), previous, mask=lane0)
            rr.vstore_first(state, row * _STATE_STRIDE, new_max)
            rr.vstore_first(state, row * _STATE_STRIDE + 8, total)
            if column <= label < column + _BN:
                target_logit = rr.vload_broadcast(tile, row * _BN + label - column)
                rr.vstore_first(selected, row * _STATE_STRIDE, target_logit)

    @jit
    def _forward_finish(self, state, selected, result, row, label, enabled):
        with vf(mode="simd"):
            lane0 = rr.update_mask(1, elem_bits=32)[0]
            maximum = rr.vload_broadcast(state, row * _STATE_STRIDE)
            total = rr.vload_broadcast(state, row * _STATE_STRIDE + 8)
            log_total = rr.vlog(total, mask=lane0)
            lse = rr.vadd(maximum, log_total, mask=lane0)
            loss = rr.vdups(0.0, dtypes.float32, mask=lane0)
            if not enabled or label == self.ignore_index:
                loss = rr.vdups(0.0, dtypes.float32, mask=lane0)
            elif label < 0 or label >= self.v:
                loss = rr.vreinterpret(
                    rr.vdups(0x7FC00000, dtypes.uint32, mask=lane0), dtypes.float32
                )
            else:
                target_logit = rr.vload_broadcast(selected, row * _STATE_STRIDE)
                loss = rr.vadd(
                    rr.vsub(maximum, target_logit, mask=lane0),
                    log_total,
                    mask=lane0,
                )
            rr.vstore_first(result, 0, loss)
            rr.vstore_first(result, 8, lse)

    @jit
    def _backward_row(
        self, tile, output, normalizers, upstreams, row, column, label, enabled
    ):
        with vf(mode="simd"):
            full = rr.full_mask()
            normalizer = rr.vload_broadcast(normalizers, row)
            upstream = rr.vload_broadcast(upstreams, row)
            for offset in range(0, _BN, _VL):
                value = rr.vdups(0.0, dtypes.float32, mask=full)
                if not enabled or label == self.ignore_index:
                    value = rr.vdups(0.0, dtypes.float32, mask=full)
                elif label < 0 or label >= self.v:
                    value = rr.vreinterpret(
                        rr.vdups(0x7FC00000, dtypes.uint32, mask=full),
                        dtypes.float32,
                    )
                else:
                    logit = rr.vload(tile, row * _BN + offset)
                    probability = rr.vexp(
                        rr.vsub(logit, normalizer, mask=full), mask=full
                    )
                    indices = rr.varange(dtypes.int32(column + offset), dtypes.int32)
                    selected = rr.veqs(indices, dtypes.int32(label), mask=full)
                    indicator = rr.vselect(
                        rr.vdups(1.0, dtypes.float32, mask=full),
                        rr.vdups(0.0, dtypes.float32, mask=full),
                        cond_mask=selected,
                    )
                    value = rr.vmul(
                        rr.vsub(probability, indicator, mask=full),
                        upstream,
                        mask=full,
                    )
                rounded = rr.vcast(
                    value, dtypes.bfloat16, rounding=rr.RoundingMode.RN, mask=full
                )
                rr.vstore_pack(
                    output,
                    row * _BN + offset,
                    rounded,
                    mask=full,
                    pack_mode=rr.PackMode.B32_TO_B16,
                )

    @jit
    def _consume_forward(
        self,
        target,
        mask,
        loss,
        lse,
        partial_max,
        partial_sum,
        selected_gm,
        cv_ub,
    ):
        state = Buffer(
            MemLoc.UB, dtypes.float32, make_layout((self.half_bm * _STATE_STRIDE,))
        )
        selected = Buffer(
            MemLoc.UB, dtypes.float32, make_layout((self.half_bm * _STATE_STRIDE,))
        )
        result = Buffer(MemLoc.UB, dtypes.float32, make_layout((_STATE_STRIDE,)))
        labels = Buffer(MemLoc.UB, target.dtype, make_layout((self.half_bm,)))
        if const_expr(self.has_mask and self.shards == 1):
            masks = Buffer(MemLoc.UB, dtypes.uint8, make_layout((self.half_bm,)))
        else:
            masks = labels  # Unused when the finalize kernel handles the mask.
        subblock = get_subblock_id()
        block_idx, block_num = get_block_idx(), get_block_num()
        for work_idx in range(block_idx, self.work_tiles, block_num):
            shard_idx = work_idx // self.m_tiles
            m_idx = work_idx % self.m_tiles
            n_begin = self.n_tiles * shard_idx // self.shards
            n_end = self.n_tiles * (shard_idx + 1) // self.shards
            row_start = m_idx * self.bm + subblock * self.half_bm
            row_end = row_start + self.half_bm
            mem_copy(labels, target[row_start:row_end])
            if const_expr(self.has_mask and self.shards == 1):
                mem_copy(masks, mask[row_start:row_end])
            for n_idx in range(n_begin, n_end):
                tile = from_tensor(
                    cv_ub.next_read(),
                    layout=make_layout((self.half_bm, _BN), stride=(_BN, 1)),
                )
                column = n_idx * _BN
                for row in range(self.half_bm):
                    label = labels[row]
                    self._forward_partial(
                        tile, state, selected, row, column, label, n_idx == n_begin
                    )
            for row in range(self.half_bm):
                global_row = row_start + row
                next_global_row = global_row + 1
                label = labels[row]
                if const_expr(self.shards == 1):
                    if const_expr(self.has_mask):
                        enabled = masks[row] != 0
                    else:
                        enabled = True
                    self._forward_finish(state, selected, result, row, label, enabled)
                    mem_copy(loss[global_row:next_global_row], result[0:1,])
                    mem_copy(lse[global_row:next_global_row], result[8:9,])
                else:
                    state_offset = row * _STATE_STRIDE
                    next_state_offset = state_offset + 1
                    sum_offset = state_offset + 8
                    next_sum_offset = sum_offset + 1
                    partial_idx = global_row * self.shards + shard_idx
                    next_partial_idx = partial_idx + 1
                    mem_copy(
                        partial_max[partial_idx:next_partial_idx],
                        state[state_offset:next_state_offset],
                    )
                    mem_copy(
                        partial_sum[partial_idx:next_partial_idx],
                        state[sum_offset:next_sum_offset],
                    )
                    if n_begin * _BN <= label < n_end * _BN:
                        mem_copy(
                            selected_gm[global_row:next_global_row],
                            selected[state_offset:next_state_offset],
                        )

    @jit
    def _consume_backward(self, target, mask, upstream, lse, dlogits, cv_ub):
        normalizers = Buffer(MemLoc.UB, dtypes.float32, make_layout((self.half_bm,)))
        upstreams = Buffer(MemLoc.UB, dtypes.float32, make_layout((self.half_bm,)))
        labels = Buffer(MemLoc.UB, target.dtype, make_layout((self.half_bm,)))
        if const_expr(self.has_mask):
            masks = Buffer(MemLoc.UB, dtypes.uint8, make_layout((self.half_bm,)))
        else:
            masks = labels  # Compile-time-disabled branch never reads it.
        output = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((self.half_bm, _BN)))
        subblock = get_subblock_id()
        block_idx, block_num = get_block_idx(), get_block_num()
        for work_idx in range(block_idx, self.work_tiles, block_num):
            shard_idx = work_idx // self.m_tiles
            m_idx = work_idx % self.m_tiles
            n_begin = self.n_tiles * shard_idx // self.shards
            n_end = self.n_tiles * (shard_idx + 1) // self.shards
            row_start = m_idx * self.bm + subblock * self.half_bm
            row_end = row_start + self.half_bm
            mem_copy(normalizers, lse[row_start:row_end])
            mem_copy(upstreams, upstream[row_start:row_end])
            mem_copy(labels, target[row_start:row_end])
            if const_expr(self.has_mask):
                mem_copy(masks, mask[row_start:row_end])
            for n_idx in range(n_begin, n_end):
                tile = from_tensor(
                    cv_ub.next_read(),
                    layout=make_layout((self.half_bm, _BN), stride=(_BN, 1)),
                )
                column = n_idx * _BN
                column_end = column + _BN
                for row in range(self.half_bm):
                    label = labels[row]
                    if const_expr(self.has_mask):
                        enabled = masks[row] != 0
                    else:
                        enabled = True
                    self._backward_row(
                        tile,
                        output,
                        normalizers,
                        upstreams,
                        row,
                        column,
                        label,
                        enabled,
                    )
                mem_copy(
                    dlogits[row_start:row_end, column:column_end],
                    output,
                )

    @kernel
    def fused_kernel(
        self,
        x: Tensor,
        weight: Tensor,
        target: Tensor,
        mask: Tensor,
        upstream: Tensor,
        lse: Tensor,
        loss: Tensor,
        dlogits: Tensor,
        partial_max: Tensor,
        partial_sum: Tensor,
        selected_gm: Tensor,
    ):
        l1_b = RingBuffer(
            MemLoc.L1, self.input_dtype, make_layout((_BN, self.bk)), depth=2
        )
        if const_expr(self.cache_x):
            x_l1 = Buffer(MemLoc.L1, self.input_dtype, make_layout((self.bm, self.h)))
            l1_a = l1_b  # Compile-time-disabled streaming branch does not read it.
        else:
            l1_a = RingBuffer(
                MemLoc.L1,
                self.input_dtype,
                make_layout((self.bm, self.bk)),
                depth=2,
            )
            x_l1 = l1_b  # Compile-time-disabled cache branch does not read it.
        l0a = RingBuffer(
            MemLoc.L0A,
            self.input_dtype,
            make_layout((self.bm, self.bk)),
            depth=2,
            data_format="nz",
        )
        l0b = RingBuffer(
            MemLoc.L0B,
            self.input_dtype,
            make_layout((_BN, self.bk)),
            depth=1 if self.bk == 128 else 2,
            data_format="nz",
        )
        l0c = RingBuffer(
            MemLoc.L0C, dtypes.float32, make_layout((self.bm, _BN)), depth=2
        )
        cv_ub = RingBuffer(
            MemLoc.UB,
            dtypes.float32,
            make_layout((self.half_bm, _BN)),
            depth=2,
        )
        block_idx, block_num = get_block_idx(), get_block_num()
        for work_idx in range(block_idx, self.work_tiles, block_num):
            shard_idx = work_idx // self.m_tiles
            m_idx = work_idx % self.m_tiles
            n_begin = self.n_tiles * shard_idx // self.shards
            n_end = self.n_tiles * (shard_idx + 1) // self.shards
            m_begin = m_idx * self.bm
            m_end = m_begin + self.bm
            h_end = self.h
            if const_expr(self.cache_x):
                mem_copy(x_l1, x[m_begin:m_end, 0:h_end])
            for n_idx in range(n_begin, n_end):
                self._project(
                    x,
                    x_l1,
                    weight,
                    m_idx,
                    n_idx,
                    l1_a,
                    l1_b,
                    l0a,
                    l0b,
                    l0c,
                    cv_ub,
                )
        if const_expr(self.has_mask):
            mask_arg = mask
        else:
            mask_arg = target
        if const_expr(self.backward):
            self._consume_backward(target, mask_arg, upstream, lse, dlogits, cv_ub)
        else:
            self._consume_forward(
                target,
                mask_arg,
                loss,
                lse,
                partial_max,
                partial_sum,
                selected_gm,
                cv_ub,
            )

    @host
    def run(
        self,
        x: Tensor,
        weight: Tensor,
        target: Tensor,
        mask: Tensor,
        upstream: Tensor,
        lse: Tensor,
        loss: Tensor,
        dlogits: Tensor,
        partial_max: Tensor,
        partial_sum: Tensor,
        selected_gm: Tensor,
    ):
        self.fused_kernel[self.blocks](
            x,
            weight,
            target,
            mask,
            upstream,
            lse,
            loss,
            dlogits,
            partial_max,
            partial_sum,
            selected_gm,
        )

    @host
    def run_sharded_forward(
        self,
        x: Tensor,
        weight: Tensor,
        target: Tensor,
        mask: Tensor,
        loss: Tensor,
        lse: Tensor,
        partial_max: Tensor,
        partial_sum: Tensor,
        selected_gm: Tensor,
    ):
        self.fused_kernel[self.blocks](
            x,
            weight,
            target,
            mask,
            loss,
            lse,
            loss,
            x,
            partial_max,
            partial_sum,
            selected_gm,
        )
        _FinalizeShardsKernel(
            self.m, self.v, self.shards, self.ignore_index, self.has_mask
        )[self.final_blocks](
            target, mask, partial_max, partial_sum, selected_gm, loss, lse
        )


@kernel
class _FinalizeShardsKernel:
    """Combine tiny FP32 row/shard statistics after the mixed projection kernel."""

    def __init__(self, m, v, shards, ignore_index, has_mask):
        self.m, self.v, self.shards = m, v, shards
        self.ignore_index, self.has_mask = ignore_index, has_mask

    @jit
    def _finish(self, maxima, sums, selected, result, label, enabled):
        with vf(mode="simd"):
            full = rr.full_mask()
            valid = rr.update_mask(self.shards, elem_bits=32)[0]
            lane0 = rr.update_mask(1, elem_bits=32)[0]
            negative_inf = rr.vreinterpret(
                rr.vdups(0xFF800000, dtypes.uint32, mask=full), dtypes.float32
            )
            zero = rr.vdups(0.0, dtypes.float32, mask=full)
            partial_max = rr.vselect(rr.vload(maxima, 0), negative_inf, cond_mask=valid)
            maximum = rr.vdup(rr.vreduce_max(partial_max, mask=full), mask=full)
            shift = rr.vselect(
                zero,
                maximum,
                cond_mask=rr.veq(maximum, negative_inf, mask=full),
            )
            partial_sum = rr.vselect(rr.vload(sums, 0), zero, cond_mask=valid)
            scaled_sum = rr.vmul(
                partial_sum,
                rr.vexp(rr.vsub(partial_max, shift, mask=valid), mask=valid),
                mask=valid,
            )
            total = rr.vreduce_sum(scaled_sum, mask=valid)
            log_total = rr.vlog(total, mask=lane0)
            lse = rr.vadd(maximum, log_total, mask=lane0)
            loss = rr.vdups(0.0, dtypes.float32, mask=lane0)
            if not enabled or label == self.ignore_index:
                loss = rr.vdups(0.0, dtypes.float32, mask=lane0)
            elif label < 0 or label >= self.v:
                loss = rr.vreinterpret(
                    rr.vdups(0x7FC00000, dtypes.uint32, mask=lane0), dtypes.float32
                )
            else:
                target_logit = rr.vload_broadcast(selected, 0)
                loss = rr.vadd(
                    rr.vsub(maximum, target_logit, mask=lane0),
                    log_total,
                    mask=lane0,
                )
            rr.vstore_first(result, 0, loss)
            rr.vstore_first(result, 8, lse)

    def __call__(
        self,
        target: Tensor,
        mask: Tensor,
        partial_max: Tensor,
        partial_sum: Tensor,
        selected_gm: Tensor,
        loss: Tensor,
        lse: Tensor,
    ):
        maxima = Buffer(MemLoc.UB, dtypes.float32, make_layout((_VL,)))
        sums = Buffer(MemLoc.UB, dtypes.float32, make_layout((_VL,)))
        selected = Buffer(MemLoc.UB, dtypes.float32, make_layout((_STATE_STRIDE,)))
        result = Buffer(MemLoc.UB, dtypes.float32, make_layout((_STATE_STRIDE,)))
        for row in range(get_block_idx(), self.m, get_block_num()):
            row_end = row + 1
            partial_begin = row * self.shards
            partial_end = partial_begin + self.shards
            shard_count = self.shards
            mem_copy(maxima[0:shard_count], partial_max[partial_begin:partial_end])
            mem_copy(sums[0:shard_count], partial_sum[partial_begin:partial_end])
            label = load_bypass(target.ptr(row))
            if const_expr(self.has_mask):
                enabled = load_bypass(mask.ptr(row)) != 0
            else:
                enabled = True
            if enabled and label != self.ignore_index and 0 <= label < self.v:
                mem_copy(selected[0:1], selected_gm[row:row_end])
            self._finish(maxima, sums, selected, result, label, enabled)
            mem_copy(loss[row:row_end], result[0:1,])
            mem_copy(lse[row:row_end], result[8:9,])


def _validate(x, weight, target, mask, ignore_index):
    if not isinstance(x, torch.Tensor) or not isinstance(weight, torch.Tensor):
        raise TypeError("x and weight must be tensors")
    if x.ndim != 2 or weight.ndim != 2:
        raise ValueError("x and weight must be two-dimensional")
    if x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        raise TypeError("x and weight must be BF16")
    m, h = x.shape
    v, weight_h = weight.shape
    if h != weight_h:
        raise ValueError("x and weight have different hidden dimensions")
    if m < _BM or m % _BM or h < _BK or h % _BK or v < _BN or v % _BN:
        raise ValueError("M/H/V must be positive multiples of 32/64/256")
    if v >= 2**31:
        raise ValueError("V must fit INT32 vector indices")
    if x.device.type not in ("npu", "privateuseone"):
        raise ValueError("x and weight must be Ascend NPU tensors")
    for name, tensor in (("x", x), ("weight", weight)):
        if tensor.device != x.device or not tensor.is_contiguous():
            raise ValueError(f"{name} must be contiguous and on x.device")
        if tensor.requires_grad:
            raise ValueError("use explicit forward/backward with detached inputs")
    if not isinstance(target, torch.Tensor) or target.dtype not in _TARGET_DTYPES:
        raise TypeError("target must be INT32 or INT64")
    if target.shape != (m,) or target.device != x.device or not target.is_contiguous():
        raise ValueError("target must be contiguous [M] on x.device")
    if mask is not None:
        if not isinstance(mask, torch.Tensor) or mask.dtype not in _MASK_DTYPES:
            raise TypeError("mask must be bool or uint8")
        if mask.shape != (m,) or mask.device != x.device or not mask.is_contiguous():
            raise ValueError("mask must be contiguous [M] on x.device")
    ignore_index = index(ignore_index)
    if not -(2**63) <= ignore_index < 2**63:
        raise ValueError("ignore_index must fit INT64")
    return m, h, v, ignore_index


def _mixed_cores(platform):
    cores = min(int(platform.cube_core_num), int(platform.vector_core_num) // 2)
    if cores < 1:
        raise RuntimeError("current stream needs at least 1 Cube and 2 Vector cores")
    return cores


def _geometry(m, h, v):
    large = v >= 4096 and h >= _LARGE_BK and m >= _LARGE_BM
    bk = _LARGE_BK if large and h % _LARGE_BK == 0 else _BK
    l1_capacity = get_mem_size("l1")
    l1_b_bytes = 2 * _BN * bk * 2
    mixed_cores = _mixed_cores(get_platform_info(stream=torch.npu.current_stream()))

    def shard_count(bm):
        if not large:
            return 1
        row_tiles = m // bm
        return min(_MAX_SHARDS, v // _BN, max(1, mixed_cores // row_tiles))

    for bm in (_LARGE_BM, 64, _BM) if large else (_BM,):
        if m % bm == 0 and bm * h * 2 + l1_b_bytes <= l1_capacity:
            return bm, bk, shard_count(bm), True
    return _BM, _BK, shard_count(_BM), False


def _blocks(m, bm, shards):
    platform = get_platform_info(stream=torch.npu.current_stream())
    if platform.npu_arch != "dav-3510":
        raise RuntimeError("fused_linear_ce requires Ascend 950 (dav-3510)")
    half_bm = bm // 2
    ub_required = half_bm * (_BN * (2 * 4 + 2) + 2 * _STATE_STRIDE * 4) + 4096
    if get_mem_size("ub") < ub_required:
        raise RuntimeError("insufficient UB capacity for Cube/Vector handoff")
    return min(m // bm * shards, _mixed_cores(platform))


@lru_cache(maxsize=128)
def _compile(m, h, v, target_dtype, ignore_index, has_mask, backward, blocks, geometry):
    x_spec = TensorSpec((m, h), dtypes.bfloat16)
    weight_spec = TensorSpec((v, h), dtypes.bfloat16)
    target_spec = TensorSpec((m,), _TARGET_DTYPES[target_dtype])
    mask_spec = TensorSpec((m,), dtypes.uint8) if has_mask else target_spec
    row_spec = TensorSpec((m,), dtypes.float32)
    shards = geometry[2]
    op = _FusedLinearCEKernel(
        m, h, v, dtypes.bfloat16, ignore_index, has_mask, backward, blocks, geometry
    )
    outputs = [row_spec, row_spec, row_spec, x_spec, row_spec, row_spec, row_spec]
    if backward:
        outputs[3] = TensorSpec((m, v), dtypes.bfloat16)
    elif shards > 1:
        partial = TensorSpec((m * shards,), dtypes.float32)
        outputs = [row_spec, row_spec, partial, partial, row_spec]
    host = op.run_sharded_forward if shards > 1 and not backward else op.run
    return dsl_compile(host, x_spec, weight_spec, target_spec, mask_spec, *outputs)


def _launcher(m, h, v, target_dtype, ignore_index, has_mask, backward):
    bm, bk, shards, cache_x = _geometry(m, h, v)
    with _COMPILE_LOCK:
        compiled = _compile(
            m,
            h,
            v,
            target_dtype,
            ignore_index,
            has_mask,
            backward,
            _blocks(m, bm, shards),
            (bm, bk, shards, cache_x),
        )
    return compiled, shards


def _mask_arg(mask, target):
    if mask is None:
        return target
    return mask.view(torch.uint8) if mask.dtype == torch.bool else mask


def fused_linear_ce_forward(x, weight, target, mask=None, *, ignore_index=-100):
    """Return FP32 per-row (loss, LSE) without storing FP32 logits in GM."""
    m, h, v, ignore_index = _validate(x, weight, target, mask, ignore_index)
    loss = torch.empty((m,), dtype=torch.float32, device=x.device)
    lse = torch.empty((m,), dtype=torch.float32, device=x.device)
    with torch.npu.device(x.device):
        compiled, shards = _launcher(
            m, h, v, target.dtype, ignore_index, mask is not None, False
        )
        mask_arg = _mask_arg(mask, target)
        if shards == 1:
            compiled(x, weight, target, mask_arg, loss, lse, loss, x, loss, lse, loss)
        else:
            partial_max = torch.empty(
                (m * shards,), dtype=torch.float32, device=x.device
            )
            partial_sum = torch.empty_like(partial_max)
            selected = torch.empty((m,), dtype=torch.float32, device=x.device)
            compiled(
                x,
                weight,
                target,
                mask_arg,
                loss,
                lse,
                partial_max,
                partial_sum,
                selected,
            )
    return loss, lse


def fused_linear_ce_backward(
    x, weight, target, grad_loss, lse, mask=None, *, ignore_index=-100
):
    """Recompute the projection and return BF16 dlogits; dX/dW are not computed."""
    m, h, v, ignore_index = _validate(x, weight, target, mask, ignore_index)
    for name, value in (("grad_loss", grad_loss), ("lse", lse)):
        if not isinstance(value, torch.Tensor) or value.dtype != torch.float32:
            raise TypeError(f"{name} must be FP32")
        if value.shape != (m,) or value.device != x.device or not value.is_contiguous():
            raise ValueError(f"{name} must be contiguous [M] on x.device")
    dlogits = torch.empty((m, v), dtype=torch.bfloat16, device=x.device)
    with torch.npu.device(x.device):
        compiled, _ = _launcher(
            m, h, v, target.dtype, ignore_index, mask is not None, True
        )
        compiled(
            x,
            weight,
            target,
            _mask_arg(mask, target),
            grad_loss,
            lse,
            lse,
            dlogits,
            lse,
            lse,
            lse,
        )
    return dlogits
