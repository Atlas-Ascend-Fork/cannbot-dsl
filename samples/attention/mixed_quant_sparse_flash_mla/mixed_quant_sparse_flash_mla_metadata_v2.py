# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Per-step query routing for the DeepSeek V4.1 Gather FA source operator."""

import torch


METADATA_WORDS = 2048
SUPPORTED_HEADS = (8, 16, 64)


def _check_layout(heads, quant_mode, layout_q, layout_kv):
    if heads not in SUPPORTED_HEADS or quant_mode != 4:
        raise ValueError("Gather FA requires H=8/16/64 and quant_mode=4")
    if (layout_q, layout_kv) != ("TND", "PA_BBND"):
        raise ValueError("Gather FA requires TND queries and PA_BBND caches")


def _check_lengths(name, tensor, device, tokens):
    if (
        not isinstance(tensor, torch.Tensor)
        or tensor.device != device
        or tensor.dtype != torch.int32
        or tensor.shape not in ((tokens,), (tokens, 1))
    ):
        raise ValueError(f"{name} must be int32 [T] or [T,1] on {device}")


def _owners(cu_q, start, stop):
    # Right insertion skips repeated ends without materializing a [T, B] mask.
    rows = torch.arange(start, stop, device=cu_q.device, dtype=torch.int32)
    owners = torch.searchsorted(cu_q[1:].contiguous(), rows, right=True, out_int32=True)
    return owners.masked_fill((rows < cu_q[0]) | (rows >= cu_q[-1]), -1)


def mixed_quant_sparse_flash_mla_metadata_v2(
    ori_topk_length,
    cmp_topk_length,
    *,
    cu_seqlens_q,
    num_heads_q,
    num_heads_kv=1,
    head_dim=512,
    quant_mode=4,
    layout_q="TND",
    layout_kv="PA_BBND",
    has_ori_kv=True,
    has_cmp_kv=True,
):
    """Cache the Query-to-request mapping once per step, without host reads.

    Gather FA assigns whole queries to cores, so it needs no split-KV reduction
    plan. Lengths remain live inputs to the operator (and may differ by layer).
    """
    _check_layout(num_heads_q, quant_mode, layout_q, layout_kv)
    if (num_heads_kv, head_dim) != (1, 512) or not (has_ori_kv and has_cmp_kv):
        raise ValueError("Gather FA requires one KV head, D=512 and both KV pools")
    if (
        not isinstance(cu_seqlens_q, torch.Tensor)
        or cu_seqlens_q.ndim != 1
        or cu_seqlens_q.numel() < 2
        or cu_seqlens_q.dtype != torch.int32
    ):
        raise ValueError("cu_seqlens_q must be int32 [B+1]")
    if not isinstance(ori_topk_length, torch.Tensor) or not ori_topk_length.numel():
        raise ValueError("ori_topk_length must be nonempty")
    tokens = ori_topk_length.numel()
    device = cu_seqlens_q.device
    _check_lengths("ori_topk_length", ori_topk_length, device, tokens)
    _check_lengths("cmp_topk_length", cmp_topk_length, device, tokens)
    count = min(tokens, METADATA_WORDS)
    return torch.nn.functional.pad(
        _owners(cu_seqlens_q, 0, count), (0, METADATA_WORDS - count), value=-1
    )
