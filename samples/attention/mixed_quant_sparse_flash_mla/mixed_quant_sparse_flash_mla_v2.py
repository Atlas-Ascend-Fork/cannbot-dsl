# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""DeepSeek V4.1 source attention with packed FP4 export for mega_mla_continuous."""

from functools import lru_cache
import math

import torch

if __package__:
    from .mixed_quant_sparse_flash_mla_metadata_v2 import (
        METADATA_WORDS,
        _check_layout,
        _check_lengths,
        _owners,
    )
else:
    from mixed_quant_sparse_flash_mla_metadata_v2 import (
        METADATA_WORDS,
        _check_layout,
        _check_lengths,
        _owners,
    )


def _check_tensor(name, tensor, device, dtype, shape):
    if (
        not isinstance(tensor, torch.Tensor)
        or tensor.device != device
        or tensor.dtype != dtype
        or tensor.ndim != len(shape)
        or any(
            n <= 0 or (expected is not None and n != expected)
            for n, expected in zip(tensor.shape, shape)
        )
    ):
        raise ValueError(f"{name} must be {dtype} {shape} on {device}")


def _compact(cache, table, indices, lengths, request, active, used=None):
    """Translate logical indices, keeping valid entries in their original order.

    Lengths bound the input prefix, not the values of Top-K indices. A hole,
    missing page or padding column must not become an extra key in softmax.
    """
    indices = indices[:, 0, :]
    width = indices.shape[1]
    page_size = cache.shape[1]
    cols = torch.arange(width, dtype=torch.int32, device=indices.device)
    logical_page = indices // page_size
    valid = active[:, None] & (cols < lengths.reshape(-1, 1))
    valid = valid & (indices >= 0) & (logical_page < table.shape[1])
    if used is not None:
        valid = valid & (indices < used.index_select(0, request)[:, None])
    pages = table[request[:, None], logical_page.clamp(0, table.shape[1] - 1).long()]
    valid = valid & (pages >= 0) & (pages < cache.shape[0])
    physical = pages * page_size + indices.remainder(page_size)

    # Assign invalid entries distinct positions from the right. The permutation
    # has no scatter collisions, even with duplicates or completely empty rows.
    prefix = torch.cumsum(valid.int(), dim=1, dtype=torch.int32)
    dest = torch.where(valid, prefix - 1, width - 1 - cols + prefix)
    # The compiled [T, K] signature requires row-major slots even for transposed inputs.
    packed = physical.new_empty(physical.shape)
    physical.masked_fill_(~valid, 0)
    packed.scatter_(1, dest.long(), physical)
    # For T=1, contiguous() alone preserves the column view's stride K.
    counts = prefix[:, -1].clone(memory_format=torch.contiguous_format)
    return packed, counts


def _prepare_indices(
    metadata, cu_q, used_q, used_win, win, cmp, wi, ci, wt, ct, wl, cl
):
    tokens = wi.shape[0]
    owners = metadata[:tokens]
    if tokens > METADATA_WORDS:
        owners = torch.cat((owners, _owners(cu_q, METADATA_WORDS, tokens)))
    request = owners.clamp(0, used_q.numel() - 1).long()
    row = torch.arange(tokens, dtype=torch.int32, device=wi.device)
    relative = row - cu_q.index_select(0, request)
    active = (relative >= 0) & (relative < used_q.index_select(0, request))
    active = active & (owners >= 0) & (row < cu_q.index_select(0, request + 1))
    win_slots, win_count = _compact(win, wt, wi, wl, request, active, used_win)
    cmp_slots, cmp_count = _compact(cmp, ct, ci, cl, request, active)
    return win_slots, cmp_slots, win_count, cmp_count


@lru_cache(maxsize=None)
def _compiled(heads, export_gathered):
    if __package__:
        from .mixed_quant_sparse_flash_mla_v2_kernel import compile_gather
    else:
        from mixed_quant_sparse_flash_mla_v2_kernel import compile_gather
    return compile_gather(heads, export_gathered)


def mixed_quant_sparse_flash_mla_v2(
    q,
    quant_mode,
    *,
    ori_kv,
    cmp_kv,
    ori_sparse_indices,
    cmp_sparse_indices,
    ori_block_table,
    cmp_block_table,
    cu_seqlens_q,
    seqused_q,
    seqused_ori_kv,
    ori_topk_length,
    cmp_topk_length,
    sinks,
    metadata,
    softmax_scale=None,
    layout_q="TND",
    layout_kv="PA_BBND",
    return_gathered_cmp_kv=True,
):
    """Return BF16 output and empty LSE, optionally followed by packed KV and lengths."""
    if not isinstance(q, torch.Tensor) or q.ndim != 3:
        raise ValueError("q must have shape [T,H,512]")
    tokens, heads, _ = q.shape
    device = q.device
    _check_layout(heads, quant_mode, layout_q, layout_kv)
    _check_tensor("q", q, device, torch.bfloat16, (None, heads, 512))
    if not q.is_contiguous():
        raise ValueError("q must be contiguous")
    _check_tensor("sinks", sinks, device, torch.float32, (heads,))
    _check_tensor("metadata", metadata, device, torch.int32, (METADATA_WORDS,))
    _check_tensor("seqused_q", seqused_q, device, torch.int32, (None,))
    batch = seqused_q.numel()
    _check_tensor("cu_seqlens_q", cu_seqlens_q, device, torch.int32, (batch + 1,))
    _check_tensor("seqused_ori_kv", seqused_ori_kv, device, torch.int32, (batch,))
    for route, cache, width, indices, table, lengths in (
        ("ori", ori_kv, 544, ori_sparse_indices, ori_block_table, ori_topk_length),
        ("cmp", cmp_kv, 320, cmp_sparse_indices, cmp_block_table, cmp_topk_length),
    ):
        _check_tensor(route + "_kv", cache, device, torch.uint8, (None, None, 1, width))
        if (
            cache.stride(1) != width
            or cache.stride(3) != 1
            or cache.stride(0) < cache.shape[1] * width
            or cache.shape[0] * cache.shape[1] > 2**31
        ):
            raise ValueError(
                f"{route}_kv requires packed records and non-overlapping int32-addressable pages"
            )
        _check_tensor(
            route + "_sparse_indices", indices, device, torch.int32, (tokens, 1, None)
        )
        _check_tensor(route + "_block_table", table, device, torch.int32, (batch, None))
        _check_lengths(route + "_topk_length", lengths, device, tokens)
    scale = 512**-0.5 if softmax_scale is None else float(softmax_scale)
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("softmax_scale must be finite and positive")
    if device.type != "npu":
        raise ValueError("Gather FA requires NPU tensors")

    import cannbotdsl as cbd

    with torch.npu.device(device):
        info = cbd.get_platform_info(
            force_refresh=True, stream=torch.npu.current_stream(device)
        )
        grid = min(tokens, int(info.cube_core_num), int(info.vector_core_num) // 2)
        if not info.available or grid < 1:
            raise RuntimeError("Gather FA requires at least one AIC and two AIVs")
        wi, ci, wl, cl = _prepare_indices(
            metadata,
            cu_seqlens_q,
            seqused_q,
            seqused_ori_kv,
            ori_kv,
            cmp_kv,
            ori_sparse_indices,
            cmp_sparse_indices,
            ori_block_table,
            cmp_block_table,
            ori_topk_length,
            cmp_topk_length,
        )
        # Empty queries do not launch any tiles. Invalid trailing records are zero.
        out = torch.zeros_like(q)
        gathered = (
            cmp_kv.new_zeros((tokens, ci.shape[1], 320))
            if return_gathered_cmp_kv
            else None
        )
        _compiled(heads, gathered is not None)(
            q,
            ori_kv.squeeze(2),
            cmp_kv.squeeze(2),
            wi,
            ci,
            wl,
            cl,
            sinks.contiguous(),
            out,
            *((gathered,) if gathered is not None else ()),
            scale,
            grid,
        )
    result = (out, q.new_empty((0,), dtype=torch.float32))
    if gathered is not None:
        return *result, gathered.unsqueeze(2), cl
    return result
