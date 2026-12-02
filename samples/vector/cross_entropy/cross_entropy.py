# Copyright (c) 2026 CANN Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Tiled CE loss/LSE and explicit logits backward for Ascend950."""

__all__ = ["cross_entropy_forward", "cross_entropy_backward"]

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
    make_layout,
)
from cannbotdsl.lang.host import host
from cannbotdsl.lang.jit import jit
from cannbotdsl.lang.kernel import kernel
from cannbotdsl.lang.vf import vf
from cannbotdsl.ops import reg as rr
from cannbotdsl.ops.arch import get_block_idx, get_block_num
from cannbotdsl.ops.info import get_mem_size, get_platform_info
from cannbotdsl.ops.memcpy import mem_copy
from cannbotdsl.ops.scalar import load_bypass
from cannbotdsl.ring_buffer import RingBuffer

_DTYPES = {
    torch.bfloat16: dtypes.bfloat16,
    torch.float16: dtypes.float16,
    torch.float32: dtypes.float32,
    torch.int32: dtypes.int32,
    torch.int64: dtypes.int64,
}
_COMPILE_LOCK = threading.Lock()
_VL = 64


@jit
def _load_fp32(buf, offset, mask):
    if const_expr(buf.dtype == dtypes.float32):
        return rr.vload(buf, offset)
    return rr.vcast(
        rr.vload_unpack(buf, offset, unpack_mode=rr.UnpackMode.B16_TO_B32),
        dtypes.float32,
        mask=mask,
    )


@jit
def _store_result(buf, offset, value, mask):
    if const_expr(buf.dtype == dtypes.float32):
        rr.vstore(buf, offset, value, mask)
    else:
        packed = rr.vcast(value, buf.dtype, rounding=rr.RoundingMode.RN, mask=mask)
        rr.vstore_pack(buf, offset, packed, mask=mask, pack_mode=rr.PackMode.B32_TO_B16)


@kernel
class CrossEntropyForward:
    def __init__(self, tile, ignore_index):
        self.tile = tile
        self.ignore_index = ignore_index

    @jit
    def _partial(self, data, state, count, first):
        with vf(mode="simd"):
            full = rr.full_mask()
            lane0 = rr.update_mask(1, elem_bits=32)[0]
            negative_inf = rr.vreinterpret(
                rr.vdups(0xFF800000, dtypes.uint32, mask=full), dtypes.float32
            )
            maximum = negative_inf
            for offset in range(0, count, _VL):
                mask = rr.update_mask(min(_VL, count - offset), elem_bits=32)[0]
                value = _load_fp32(data, offset, mask)
                value = rr.vselect(value, negative_inf, cond_mask=mask)
                maximum = rr.vmax(maximum, value, mask=full)
            maximum = rr.vdup(rr.vreduce_max(maximum, mask=full), mask=full)
            old_max = negative_inf
            old_sum = rr.vdups(0.0, dtypes.float32, mask=full)
            if not first:
                old_max = rr.vload_broadcast(state, 0)
                old_sum = rr.vload_broadcast(state, 8)
            new_max = rr.vmax(maximum, old_max, mask=full)
            zero = rr.vdups(0.0, dtypes.float32, mask=full)
            # Keep (-inf, 0) in the state while an all-masked prefix is scanned.
            # Using zero only for the subtraction makes both contributions zero.
            shift = rr.vselect(
                zero, new_max, cond_mask=rr.veq(new_max, negative_inf, mask=full)
            )
            total = zero
            for offset in range(0, count, _VL):
                mask = rr.update_mask(min(_VL, count - offset), elem_bits=32)[0]
                value = _load_fp32(data, offset, mask)
                exponent = rr.vexp(rr.vsub(value, shift, mask=mask), mask=mask)
                total = rr.vadd(total, exponent, mask=full)
            total = rr.vreduce_sum(total, mask=full)
            scale = rr.vexp(rr.vsub(old_max, shift, mask=full), mask=full)
            total = rr.vadd(total, rr.vmul(old_sum, scale, mask=full), mask=lane0)
            rr.vstore_first(state, 0, new_max)
            rr.vstore_first(state, 8, total)

    @jit
    def _finish(self, state, selected, result, label, vocab):
        with vf(mode="simd"):
            lane0 = rr.update_mask(1, elem_bits=32)[0]
            maximum = rr.vload(state, 0)
            total = rr.vload(state, 8)
            log_total = rr.vlog(total, mask=lane0)
            lse = rr.vadd(maximum, log_total, mask=lane0)
            loss = rr.vdups(0.0, dtypes.float32, mask=lane0)
            if label == self.ignore_index:
                loss = rr.vdups(0.0, dtypes.float32, mask=lane0)
            elif label < 0 or label >= vocab:
                loss = rr.vreinterpret(
                    rr.vdups(0x7FC00000, dtypes.uint32, mask=lane0), dtypes.float32
                )
            else:
                # Cancel the common offset before adding the log normalizer.
                difference = rr.vsub(
                    maximum, _load_fp32(selected, 0, lane0), mask=lane0
                )
                loss = rr.vadd(difference, log_total, mask=lane0)
            rr.vstore_first(result, 0, loss)
            rr.vstore_first(result, 8, lse)

    def __call__(self, logits: Tensor, target: Tensor, loss: Tensor, lse: Tensor):
        inputs = RingBuffer(
            MemLoc.UB, logits.dtype, make_layout((1, self.tile)), depth=2
        )
        state = Buffer(MemLoc.UB, dtypes.float32, make_layout((16,)))
        result = Buffer(MemLoc.UB, dtypes.float32, make_layout((16,)))
        selected = Buffer(MemLoc.UB, logits.dtype, make_layout((1, _VL)))
        vocab = logits.shape[1]
        first_count = min(self.tile, vocab)
        for row in range(get_block_idx(), logits.shape[0], get_block_num()):
            row_end = row + 1
            label = load_bypass(target.ptr(row))
            if 0 <= label < vocab and label != self.ignore_index:
                label_end = label + 1
                mem_copy(selected[0:1, 0:1], logits[row:row_end, label:label_end])
            # Prefetch the next tile before consuming the current depth-two slot.
            mem_copy(
                inputs.next_write()[0:1, 0:first_count],
                logits[row:row_end, 0:first_count],
            )
            for column in range(0, vocab, self.tile):
                if column + self.tile < vocab:
                    start = column + self.tile
                    next_count = min(self.tile, vocab - start)
                    next_end = min(start + self.tile, vocab)
                    mem_copy(
                        inputs.next_write()[0:1, 0:next_count],
                        logits[row:row_end, start:next_end],
                    )
                self._partial(
                    inputs.next_read(),
                    state,
                    min(self.tile, vocab - column),
                    column == 0,
                )
            self._finish(state, selected, result, label, vocab)
            mem_copy(loss[row:row_end,], result[0:1,])
            mem_copy(lse[row:row_end,], result[8:9,])


@kernel
class CrossEntropyBackward:
    def __init__(self, tile, ignore_index):
        self.tile = tile
        self.ignore_index = ignore_index

    @jit
    def _compute(self, data, output, metadata, count, column, label, vocab):
        with vf(mode="simd"):
            full = rr.full_mask()
            normalizer = rr.vload_broadcast(metadata, 0)
            upstream = rr.vload_broadcast(metadata, 8)
            for offset in range(0, count, _VL):
                mask = rr.update_mask(min(_VL, count - offset), elem_bits=32)[0]
                value = rr.vdups(0.0, dtypes.float32, mask=mask)
                if label == self.ignore_index:
                    value = rr.vdups(0.0, dtypes.float32, mask=mask)
                elif label < 0 or label >= vocab:
                    value = rr.vreinterpret(
                        rr.vdups(0x7FC00000, dtypes.uint32, mask=mask), dtypes.float32
                    )
                else:
                    value = _load_fp32(data, offset, mask)
                    probabilities = rr.vexp(
                        rr.vsub(value, normalizer, mask=mask), mask=mask
                    )
                    indices = rr.varange(dtypes.int32(column + offset), dtypes.int32)
                    selected = rr.veqs(indices, dtypes.int32(label), mask=mask)
                    indicator = rr.vselect(
                        rr.vdups(1.0, dtypes.float32, mask=full),
                        rr.vdups(0.0, dtypes.float32, mask=full),
                        cond_mask=selected,
                    )
                    value = rr.vmul(
                        rr.vsub(probabilities, indicator, mask=mask),
                        upstream,
                        mask=mask,
                    )
                _store_result(output, offset, value, mask)

    def __call__(
        self, logits: Tensor, target: Tensor, upstream: Tensor, lse: Tensor, dx: Tensor
    ):
        inputs = RingBuffer(
            MemLoc.UB, logits.dtype, make_layout((1, self.tile)), depth=2
        )
        outputs = RingBuffer(
            MemLoc.UB, logits.dtype, make_layout((1, self.tile)), depth=2
        )
        metadata = Buffer(MemLoc.UB, dtypes.float32, make_layout((16,)))
        vocab = logits.shape[1]
        first_count = min(self.tile, vocab)
        for row in range(get_block_idx(), logits.shape[0], get_block_num()):
            row_end = row + 1
            label = load_bypass(target.ptr(row))
            mem_copy(metadata[0:1,], lse[row:row_end,])
            mem_copy(metadata[8:9,], upstream[row:row_end,])
            mem_copy(
                inputs.next_write()[0:1, 0:first_count],
                logits[row:row_end, 0:first_count],
            )
            for column in range(0, vocab, self.tile):
                if column + self.tile < vocab:
                    start = column + self.tile
                    next_count = min(self.tile, vocab - start)
                    next_end = min(start + self.tile, vocab)
                    mem_copy(
                        inputs.next_write()[0:1, 0:next_count],
                        logits[row:row_end, start:next_end],
                    )
                count = min(self.tile, vocab - column)
                self._compute(
                    inputs.next_read(),
                    outputs.next_write(),
                    metadata,
                    count,
                    column,
                    label,
                    vocab,
                )
                column_end = column + count
                mem_copy(
                    dx[row:row_end, column:column_end],
                    outputs.next_read()[0:1, 0:count],
                )


class _Launcher:
    def __init__(self, tile, ignore_index, blocks):
        self.tile, self.ignore_index, self.blocks = tile, ignore_index, blocks

    @host
    def forward(self, logits: Tensor, target: Tensor, loss: Tensor, lse: Tensor):
        CrossEntropyForward(self.tile, self.ignore_index)[self.blocks](
            logits, target, loss, lse
        )

    @host
    def backward(
        self, logits: Tensor, target: Tensor, upstream: Tensor, lse: Tensor, dx: Tensor
    ):
        CrossEntropyBackward(self.tile, self.ignore_index)[self.blocks](
            logits, target, upstream, lse, dx
        )


@lru_cache(maxsize=128)
def _compile(rows, vocab, dtype, ids_dtype, tile, ignore_index, blocks, backward):
    matrix = TensorSpec((rows, vocab), _DTYPES[dtype])
    labels = TensorSpec((rows,), _DTYPES[ids_dtype])
    vector = TensorSpec((rows,), dtypes.float32)
    launcher = _Launcher(tile, ignore_index, blocks)
    if backward:
        return dsl_compile(launcher.backward, matrix, labels, vector, vector, matrix)
    return dsl_compile(launcher.forward, matrix, labels, vector, vector)


def _tensor(value, shape, dtype, device, name):
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{name} must be a Tensor")
    if tuple(value.shape) != shape or value.dtype != dtype or value.device != device:
        raise ValueError(
            f"{name} must have shape {shape}, dtype {dtype}, and device {device}"
        )
    if value.layout != torch.strided or not value.is_contiguous() or value.is_neg():
        raise ValueError(f"{name} must be contiguous with resolved view flags")
    if value.requires_grad:
        raise ValueError("Use explicit forward/backward with detached tensors")


def _inputs(logits, target, ignore_index, tile_size, core_num):
    if not isinstance(logits, torch.Tensor) or logits.ndim != 2:
        raise ValueError("logits must be a two-dimensional Tensor")
    if logits.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise TypeError("logits must be BF16, FP16 or FP32")
    if logits.device.type not in ("npu", "privateuseone"):
        raise ValueError("logits must be on an Ascend950 NPU")
    rows, vocab = logits.shape
    if not 0 < vocab <= 2**31 - 1:
        raise ValueError("vocabulary must be in [1, 2**31 - 1]")
    _tensor(logits, (rows, vocab), logits.dtype, logits.device, "logits")
    if not isinstance(target, torch.Tensor) or target.dtype not in (
        torch.int32,
        torch.int64,
    ):
        raise TypeError("target must be INT32 or INT64")
    _tensor(target, (rows,), target.dtype, logits.device, "target")
    ignore_index, tile_size = index(ignore_index), index(tile_size)
    if not -(2**63) <= ignore_index < 2**63:
        raise ValueError("ignore_index must fit INT64")
    if not 64 <= tile_size <= 16384 or tile_size % _VL:
        raise ValueError("tile_size must be a multiple of 64 in [64, 16384]")
    # Four BF16 queues or four FP32 queues, leaving room for state and DSL scratch.
    tile = min(tile_size, 8192 if logits.dtype == torch.float32 else 16384)
    return rows, vocab, ignore_index, tile, core_num


def _blocks(rows, core_num):
    platform = get_platform_info()
    if platform.npu_arch != "dav-3510":
        raise RuntimeError("cross_entropy requires Ascend950 (dav-3510)")
    available = platform.vector_core_num
    limit = available if core_num is None else index(core_num)
    if not 1 <= limit <= available:
        raise ValueError(f"core_num must be in [1, {available}]")
    if get_mem_size("ub") < 4 * 16384 * 2 + 8192:
        raise RuntimeError("insufficient UB capacity")
    return min(rows, limit)


def _overlaps(a, b):
    if a.numel() == 0 or b.numel() == 0:
        return False
    return (
        a.data_ptr() < b.data_ptr() + b.numel() * b.element_size()
        and b.data_ptr() < a.data_ptr() + a.numel() * a.element_size()
    )


def cross_entropy_forward(
    logits, target, *, ignore_index=-100, out=None, tile_size=16384, core_num=None
):
    """Return FP32 per-row (loss, LSE); optional out=(loss, lse) is written in place."""
    rows, vocab, ignore_index, tile, core_num = _inputs(
        logits, target, ignore_index, tile_size, core_num
    )
    if out is None:
        loss, lse = (
            torch.empty(rows, dtype=torch.float32, device=logits.device)
            for _ in range(2)
        )
    else:
        if not isinstance(out, (tuple, list)) or len(out) != 2:
            raise ValueError("out must be a (loss, lse) pair")
        loss, lse = out
    for name, value in (("loss", loss), ("lse", lse)):
        _tensor(value, (rows,), torch.float32, logits.device, name)
        if any(_overlaps(value, source) for source in (logits, target)):
            raise ValueError("outputs must not overlap inputs")
    if _overlaps(loss, lse):
        raise ValueError("loss and LSE outputs must not overlap")
    if rows:
        with torch.npu.device(logits.device):
            blocks = _blocks(rows, core_num)
            with _COMPILE_LOCK:
                compiled = _compile(
                    rows,
                    vocab,
                    logits.dtype,
                    target.dtype,
                    tile,
                    ignore_index,
                    blocks,
                    False,
                )
            compiled(logits, target, loss, lse)
    return loss, lse


def cross_entropy_backward(
    logits,
    target,
    grad_loss,
    lse,
    *,
    ignore_index=-100,
    inplace=False,
    out=None,
    tile_size=16384,
    core_num=None,
):
    """Return dlogits using supplied FP32 LSE; inplace=True overwrites logits."""
    rows, vocab, ignore_index, tile, core_num = _inputs(
        logits, target, ignore_index, tile_size, core_num
    )
    _tensor(grad_loss, (rows,), torch.float32, logits.device, "grad_loss")
    _tensor(lse, (rows,), torch.float32, logits.device, "lse")
    if inplace and out is not None:
        raise ValueError("choose either inplace=True or out")
    output = logits if inplace else torch.empty_like(logits) if out is None else out
    _tensor(output, (rows, vocab), logits.dtype, logits.device, "out")
    if _overlaps(output, logits) and output.data_ptr() != logits.data_ptr():
        raise ValueError("out may fully alias logits; partial overlap is unsupported")
    if any(_overlaps(output, source) for source in (target, grad_loss, lse)):
        raise ValueError("out must not overlap target, grad_loss or lse")
    if rows:
        with torch.npu.device(logits.device):
            blocks = _blocks(rows, core_num)
            with _COMPILE_LOCK:
                compiled = _compile(
                    rows,
                    vocab,
                    logits.dtype,
                    target.dtype,
                    tile,
                    ignore_index,
                    blocks,
                    True,
                )
            compiled(logits, target, grad_loss, lse, output)
    return output
