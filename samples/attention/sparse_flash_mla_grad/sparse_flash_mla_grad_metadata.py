# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Sparse Flash MLA backward 的独立 AICPU metadata 算子。

输出固定为当前 NPU 上的 int32[1024]，每个 head-group 使用独立调度区，每核使用连续
7 个 int32 槽位，依次记录 enable、task_start、task_end、total_tasks、max_ori_kv、
max_cmp_kv、head_groups。主反向 kernel 只读取任务范围；序列、mask 和 topk 的逐 token
计算仍由主 kernel 完成。
"""

# fmt: off

import tempfile
from functools import cache
from pathlib import Path
from typing import Optional

import torch

import cannbotdsl.aicpu as aicpu

from ._constants import (
    D, MASK_CAUSAL, METADATA_CORE_MAX_NUM, METADATA_ELEMENTS, METADATA_FIELDS,
    METADATA_GROUP_STRIDE, QUERY_TILE)
from ._validation import _integer, _validate_modes

AIV_CORE_MAX_NUM = 72
LAYOUT_TND = 1
INT32_MAX = 2 ** 31 - 1


class _SparseFlashMlaGradMetadataArgs:
    """将序列和 top-K 的值域检查放在 AICPU 上，避免将 NPU 张量同步回主机。"""

    cu_seqlens_q: aicpu.gm_in(aicpu.I32)
    cu_seqlens_ori_kv: aicpu.gm_in(aicpu.I32)
    cu_seqlens_cmp_kv: aicpu.gm_in(aicpu.I32)
    seqused_q: aicpu.gm_in(aicpu.I32)
    seqused_ori_kv: aicpu.gm_in(aicpu.I32)
    seqused_cmp_kv: aicpu.gm_in(aicpu.I32)
    cmp_residual_kv: aicpu.gm_in(aicpu.I32)
    ori_topk_length: aicpu.gm_in(aicpu.I32)
    cmp_topk_length: aicpu.gm_in(aicpu.I32)
    metadata: aicpu.gm_out(aicpu.I32)

    batch_count: aicpu.I64
    q_size: aicpu.I64
    head_groups: aicpu.U32
    core_num: aicpu.U32
    max_ori_kv: aicpu.I64
    max_cmp_kv: aicpu.I64
    layout_q: aicpu.U32
    has_ori_kv: aicpu.U32
    has_cmp_kv: aicpu.U32
    has_seq_q: aicpu.U32
    has_seq_ori: aicpu.U32
    has_seq_cmp: aicpu.U32
    has_residual: aicpu.U32
    cmp_ratio: aicpu.I32
    ori_topk: aicpu.I32
    cmp_topk: aicpu.I32
    ori_length_size: aicpu.I64
    cmp_length_size: aicpu.I64


def _check_sequence(prefix, used, batches, max_length, is_tnd, has_used):
    """检查 TND 前缀和及每个 batch 实际使用的长度。"""
    if is_tnd:
        if prefix[0] != 0:
            return 1
    for batch in range(batches):
        capacity = max_length
        if is_tnd:
            if prefix[batch + 1] < prefix[batch]:
                return 1
            capacity = prefix[batch + 1] - prefix[batch]
        if has_used:
            if used[batch] < 0 or used[batch] > capacity:
                return 1
    return 0


def _check_topk(lengths, size, tokens, topk):
    if size >= 0:
        if size != tokens:
            return 1
        for i in range(size):
            if lengths[i] < 0 or lengths[i] > topk:
                return 1
    return 0


@aicpu.aicpu_kernel
def _sparse_flash_mla_grad_metadata_kernel(a: _SparseFlashMlaGradMetadataArgs):
    """先检查序列数据，再按 head 组划分连续 token，只写入非空任务。"""
    is_tnd = a.layout_q == LAYOUT_TND
    if _check_sequence(a.cu_seqlens_q, a.seqused_q, a.batch_count, a.q_size, is_tnd, a.has_seq_q) != 0:
        return 1
    if a.has_ori_kv:
        if _check_sequence(a.cu_seqlens_ori_kv, a.seqused_ori_kv, a.batch_count, a.max_ori_kv,
                           is_tnd, a.has_seq_ori) != 0:
            return 1
    if a.has_cmp_kv:
        if _check_sequence(a.cu_seqlens_cmp_kv, a.seqused_cmp_kv, a.batch_count, a.max_cmp_kv,
                           is_tnd, a.has_seq_cmp) != 0:
            return 1
    if a.has_residual:
        for batch in range(a.batch_count):
            if a.cmp_residual_kv[batch] < 0 or a.cmp_residual_kv[batch] >= a.cmp_ratio:
                return 1
    if is_tnd:
        token_count = a.cu_seqlens_q[a.batch_count]
    else:
        token_count = a.batch_count * a.q_size
    if _check_topk(a.ori_topk_length, a.ori_length_size, token_count, a.ori_topk) != 0:
        return 1
    if _check_topk(a.cmp_topk_length, a.cmp_length_size, token_count, a.cmp_topk) != 0:
        return 1
    for head_group in range(a.head_groups):
        for core in range(a.core_num):
            task_start = token_count * core // a.core_num
            task_end = token_count * (core + 1) // a.core_num
            if task_start < task_end:
                base = head_group * METADATA_GROUP_STRIDE + core * METADATA_FIELDS
                a.metadata[base] = 1
                a.metadata[base + 1] = task_start
                a.metadata[base + 2] = task_end
                a.metadata[base + 3] = token_count
                a.metadata[base + 4] = a.max_ori_kv
                a.metadata[base + 5] = a.max_cmp_kv
                a.metadata[base + 6] = a.head_groups
    return 0


@cache
def _compiled_metadata():
    """缓存 AICPU 程序，源码编译时同时保留临时工作目录。"""
    binary = Path(__file__).resolve().parents[1] / "_aicpu" / "sparse_flash_mla_grad_metadata_kernel.so"
    if binary.is_file():
        import cannbotdsl.aicpu.toolchain  # noqa: F401

        return None, aicpu.toolchain.CompiledAicpuKernel(
            str(binary), _sparse_flash_mla_grad_metadata_kernel.spec,
            name="_sparse_flash_mla_grad_metadata_kernel", launch_mode="interface")

    directory = tempfile.TemporaryDirectory(prefix="cannbot_sparse_flash_mla_grad_metadata_")
    return directory, _sparse_flash_mla_grad_metadata_kernel.compile(workdir=directory.name, launch_mode="interface")


def _effective_core_counts(device):
    """读取并校验设备实际 AIC/AIV 核数，作为 metadata 调度的默认上限。"""
    props = torch.npu.get_device_properties(device)
    aic = int(props.cube_core_num)
    aiv = int(props.vector_core_num) or 2 * aic
    if not 0 < aic <= METADATA_CORE_MAX_NUM or not 0 < aiv <= AIV_CORE_MAX_NUM:
        raise ValueError(f"invalid device core counts AIC={aic}, AIV={aiv}")
    return aic, aiv


def _validate_sequence(name, prefix, used, batch_size, max_len, layout):
    """核对 Q 或一条 KV 分支的存储长度与批次维度。"""
    if layout == "BSND" and max_len == 0:
        raise ValueError(f"BSND requires max_seqlen_{name} > 0")
    if layout == "TND" and prefix is None:
        raise ValueError(f"TND requires cu_seqlens_{name}")
    if prefix is not None and prefix.shape != (batch_size + 1,):
        raise ValueError(f"cu_seqlens_{name} must have shape [batch_size + 1]")
    if used is not None and used.shape != (batch_size,):
        raise ValueError(f"seqused_{name} must have shape [batch_size]")


def _validate_topk(name, topk, lengths, mask, layout, batch_size, q_size):
    """TND 的 token 数由设备端前缀和给出，主机只校验其余维度。"""
    if lengths is None:
        if topk and mask == 0:
            raise ValueError(f"noncausal {name} sparse requires {name}_topk_length")
        return
    if topk == 0:
        raise ValueError(f"{name}_topk_length requires {name}_topk > 0")
    if layout == "BSND":
        if lengths.shape not in ((batch_size, q_size, 1), (batch_size * q_size,)):
            raise ValueError(f"{name}_topk_length must have shape [B, S1, 1] or [B*S1]")
    elif lengths.ndim != 1 and (lengths.ndim != 2 or lengths.shape[1] != 1):
        raise ValueError(f"{name}_topk_length must have shape [T1, 1] or [T1]")


@torch.library.custom_op("cannbotdsl::sparse_flash_mla_grad_metadata", mutates_args=(), device_types="npu")
def _metadata_op(
    anchor: torch.Tensor, cu_seqlens_q: Optional[torch.Tensor], cu_seqlens_ori_kv: Optional[torch.Tensor],
    cu_seqlens_cmp_kv: Optional[torch.Tensor], seqused_q: Optional[torch.Tensor],
    seqused_ori_kv: Optional[torch.Tensor], seqused_cmp_kv: Optional[torch.Tensor],
    cmp_residual_kv: Optional[torch.Tensor], ori_topk_length: Optional[torch.Tensor],
    cmp_topk_length: Optional[torch.Tensor], batch_size: int, max_seqlen_q: int, max_seqlen_ori_kv: int,
    max_seqlen_cmp_kv: int, head_groups: int, is_tnd: bool, has_ori_kv: bool, has_cmp_kv: bool,
    cmp_ratio: int, ori_topk: int, cmp_topk: int, aic_core_num: Optional[int], aiv_core_num: Optional[int],
) -> torch.Tensor:
    """将设备查询、二进制缓存和裸地址启动封装在同一图节点内。"""
    device, device_id = anchor.device, anchor.device.index
    dyn_aic, dyn_aiv = _effective_core_counts(device_id)
    aic = dyn_aic if aic_core_num is None else aic_core_num
    aiv = dyn_aiv if aiv_core_num is None else aiv_core_num
    if not 0 < aic <= METADATA_CORE_MAX_NUM or not 0 < aiv <= AIV_CORE_MAX_NUM:
        raise ValueError(f"invalid core counts AIC={aic}, AIV={aiv}")

    tensors = {
        "cu_seqlens_q": cu_seqlens_q, "cu_seqlens_ori_kv": cu_seqlens_ori_kv, "cu_seqlens_cmp_kv": cu_seqlens_cmp_kv,
        "seqused_q": seqused_q, "seqused_ori_kv": seqused_ori_kv, "seqused_cmp_kv": seqused_cmp_kv,
        "cmp_residual_kv": cmp_residual_kv, "ori_topk_length": ori_topk_length, "cmp_topk_length": cmp_topk_length}
    tensors = {name: value.contiguous() if value is not None else None for name, value in tensors.items()}
    metadata = torch.zeros((METADATA_ELEMENTS,), dtype=torch.int32, device=device)
    _, compiled = _compiled_metadata()
    pointers = {name: 0 if tensor is None else tensor.data_ptr() for name, tensor in tensors.items()}
    compiled.launch(aicpu.current_raw_stream(device_id), **pointers, metadata=metadata.data_ptr(),
                    batch_count=batch_size, q_size=max_seqlen_q, head_groups=head_groups, core_num=aic,
                    max_ori_kv=max_seqlen_ori_kv, max_cmp_kv=max_seqlen_cmp_kv, layout_q=int(is_tnd),
                    has_ori_kv=int(has_ori_kv), has_cmp_kv=int(has_cmp_kv), has_seq_q=int(seqused_q is not None),
                    has_seq_ori=int(seqused_ori_kv is not None), has_seq_cmp=int(seqused_cmp_kv is not None),
                    has_residual=int(cmp_residual_kv is not None), cmp_ratio=cmp_ratio, ori_topk=ori_topk,
                    cmp_topk=cmp_topk, ori_length_size=-1 if ori_topk_length is None else ori_topk_length.numel(),
                    cmp_length_size=-1 if cmp_topk_length is None else cmp_topk_length.numel())
    stream = torch.npu.current_stream(device_id)
    for tensor in tensors.values():
        if tensor is not None:
            tensor.record_stream(stream)
    return metadata


@_metadata_op.register_fake
def _metadata_fake(anchor, *args):
    """图捕获只推导固定输出的形状、设备和 dtype。"""
    return anchor.new_empty((METADATA_ELEMENTS,), dtype=torch.int32)


def sparse_flash_mla_grad_metadata(cu_seqlens_q=None, cu_seqlens_ori_kv=None, cu_seqlens_cmp_kv=None, seqused_q=None,
                                   seqused_ori_kv=None, seqused_cmp_kv=None, cmp_residual_kv=None, ori_topk_length=None,
                                   cmp_topk_length=None, *, num_heads_q, num_heads_kv=1, head_dim=D, batch_size=0,
                                   max_seqlen_q=0, max_seqlen_ori_kv=0, max_seqlen_cmp_kv=0, ori_topk=0, cmp_topk=0,
                                   cmp_ratio=1, ori_mask_mode=0, cmp_mask_mode=0, ori_win_left=-1, ori_win_right=-1,
                                   layout_q="BSND", layout_kv="BSND", has_ori_kv=True, has_cmp_kv=True,
                                   aic_core_num=None, aiv_core_num=None, device=None):
    """在当前 NPU 流上生成反向算子的 int32[1024] 调度表，输入不被修改。

    BSND 需要批次大小及 Q 和各启用 KV 的正长度，TND 需要各自的 int32[B+1] 前缀和。
    每 64 个 Q head 对应一组调度槽，同一 token 总数和分组数的表可在不同核数配额的流上复用。
    aic_core_num 参与分区，aiv_core_num 用于检查设备核数范围。topk_length 也可按 token 展平。
    """
    num_heads_q = _integer("num_heads_q", num_heads_q)
    num_heads_kv = _integer("num_heads_kv", num_heads_kv)
    head_dim = _integer("head_dim", head_dim)
    cmp_ratio = _integer("cmp_ratio", cmp_ratio)
    ori_mask_mode = _integer("ori_mask_mode", ori_mask_mode)
    cmp_mask_mode = _integer("cmp_mask_mode", cmp_mask_mode)
    ori_win_left = _integer("ori_win_left", ori_win_left)
    ori_win_right = _integer("ori_win_right", ori_win_right)
    _validate_modes(layout_q, layout_kv, ori_mask_mode, cmp_mask_mode, ori_win_left, ori_win_right, cmp_ratio)
    if layout_q == "TND" and cu_seqlens_q is None:
        raise ValueError("TND requires cu_seqlens_q")
    if num_heads_kv != 1 or not 1 <= num_heads_q <= 2 * QUERY_TILE:
        raise ValueError("num_heads_q must be in [1, 128] and num_heads_kv must be 1")
    if not has_ori_kv and not has_cmp_kv:
        raise ValueError("at least one of has_ori_kv and has_cmp_kv must be true")
    if head_dim != D:
        raise ValueError(f"head_dim must be {D}")
    sizes = {"batch_size": batch_size, "max_seqlen_q": max_seqlen_q, "max_seqlen_ori_kv": max_seqlen_ori_kv,
             "max_seqlen_cmp_kv": max_seqlen_cmp_kv, "ori_topk": ori_topk, "cmp_topk": cmp_topk}
    for name, size in sizes.items():
        if type(size) is not int or not 0 <= size <= INT32_MAX:
            raise ValueError(f"{name} must be an integer in [0, {INT32_MAX}]")
    if device is None:
        device = torch.device("npu")
    elif not isinstance(device, torch.device):
        device = torch.device("npu", _integer("device", device))
    if device.type not in ("npu", "meta"):
        raise ValueError("device must be an NPU")
    if aic_core_num is not None:
        aic_core_num = _integer("aic_core_num", aic_core_num)
    if aiv_core_num is not None:
        aiv_core_num = _integer("aiv_core_num", aiv_core_num)
    # BSND 可以没有输入张量。零元素 Tensor 只确定 dispatch 设备，不分配数据区。
    anchor = torch.empty(0, dtype=torch.int32, device=device)
    device = anchor.device
    tensors = {
        "cu_seqlens_q": cu_seqlens_q, "cu_seqlens_ori_kv": cu_seqlens_ori_kv,
        "cu_seqlens_cmp_kv": cu_seqlens_cmp_kv, "seqused_q": seqused_q, "seqused_ori_kv": seqused_ori_kv,
        "seqused_cmp_kv": seqused_cmp_kv, "cmp_residual_kv": cmp_residual_kv,
        "ori_topk_length": ori_topk_length, "cmp_topk_length": cmp_topk_length}
    for name, tensor in tensors.items():
        if tensor is None:
            continue
        if (not isinstance(tensor, torch.Tensor) or tensor.dtype != torch.int32
                or tensor.device != device):
            raise ValueError(f"{name} must be an int32 tensor on {device}")

    if batch_size == 0:
        if layout_q == "TND":
            batch_size = cu_seqlens_q.numel() - 1
        elif seqused_q is not None:
            batch_size = seqused_q.numel()
    _validate_sequence("q", cu_seqlens_q, seqused_q, batch_size, max_seqlen_q, layout_q)
    if not 0 < batch_size <= INT32_MAX:
        raise ValueError("batch_size must be positive or inferable from sequence tensors")
    if layout_q == "BSND" and batch_size * max_seqlen_q > INT32_MAX:
        raise ValueError("batch_size * max_seqlen_q exceeds int32")
    for name, enabled, prefix, used, capacity, topk, lengths, mask in (
            ("ori", has_ori_kv, cu_seqlens_ori_kv, seqused_ori_kv, max_seqlen_ori_kv, ori_topk, ori_topk_length,
             ori_mask_mode),
            ("cmp", has_cmp_kv, cu_seqlens_cmp_kv, seqused_cmp_kv, max_seqlen_cmp_kv, cmp_topk, cmp_topk_length,
             cmp_mask_mode)):
        if not enabled:
            if prefix is not None or used is not None or topk or lengths is not None:
                raise ValueError(f"{name} sequence or top-K inputs require has_{name}_kv")
            continue
        _validate_sequence(f"{name}_kv", prefix, used, batch_size, capacity, layout_kv)
        _validate_topk(name, topk, lengths, mask, layout_q, batch_size, max_seqlen_q)
    if cmp_residual_kv is not None and (not has_cmp_kv or cmp_residual_kv.shape != (batch_size,)):
        raise ValueError("cmp_residual_kv requires has_cmp_kv and shape [batch_size]")
    if has_cmp_kv and cmp_mask_mode == MASK_CAUSAL and cmp_ratio != 1 and cmp_residual_kv is None:
        raise ValueError("compressed causal attention requires cmp_residual_kv")

    return _metadata_op(
        anchor, cu_seqlens_q, cu_seqlens_ori_kv, cu_seqlens_cmp_kv, seqused_q, seqused_ori_kv, seqused_cmp_kv,
        cmp_residual_kv, ori_topk_length, cmp_topk_length, batch_size, max_seqlen_q, max_seqlen_ori_kv,
        max_seqlen_cmp_kv, (num_heads_q + QUERY_TILE - 1) // QUERY_TILE, layout_q == "TND", has_ori_kv,
        has_cmp_kv, cmp_ratio, ori_topk, cmp_topk, aic_core_num, aiv_core_num)
