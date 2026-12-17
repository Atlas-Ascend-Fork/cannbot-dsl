# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Sparse Flash MLA backward 的 Torch 接口、输入准备和编译缓存。

支持 Ascend 950 上的 BSND/TND、变长序列、causal/sliding window，以及 SWA、CFA、
SCFA 和联合稀疏。调用方需先执行独立 AICPU metadata 算子，再将固定的 int32[1024]
按核调度信息传给 kernel。
"""

from __future__ import annotations

# fmt: off

import itertools
import math
import warnings
from collections import namedtuple
from typing import List, Optional

import torch
import torch.nn.functional as F

import cannbotdsl as cbd

from ._constants import D, KV_TILE, MASK_CAUSAL, METADATA_ELEMENTS, METADATA_GROUP_STRIDE, QUERY_TILE
from ._validation import _integer, _validate_modes, _validate_schedule


# 编译契约和运行实参按同一字段顺序展开，仅在 DSL 边界使用位置参数。
_LaunchArgs = namedtuple(
    "_LaunchArgs",
    "gm_dq gm_dori gm_dcmp gm_dsinks gm_ori_l1 gm_cmp_l1 gm_q gm_dout gm_out gm_lse gm_ori_kv gm_cmp_kv "
    "gm_ori_indices gm_cmp_indices gm_cu_q gm_cu_ori gm_cu_cmp gm_seq_q gm_seq_ori gm_seq_cmp gm_residual "
    "gm_ori_topk gm_cmp_topk gm_sinks gm_metadata p_work ds_work scale ratio q_size s2_capacity s3_capacity "
    "batch_count inv_head_count ori_mask cmp_mask win_left win_right has_seq_q has_seq_ori has_seq_cmp "
    "has_ori_topk has_cmp_topk launch_blocks")


@cbd.aot.compile_cache
def _compile_grad(n1, flags, dtype):
    """按 head 容量、五位功能标记和类型编译程序，源码执行与 AOT 导出共用同一张量契约。"""
    from .impl.sparse_flash_mla_grad_kernel import _create_kernel_launcher

    token = cbd.Dim("T")
    q_rows = cbd.Dim("QR")
    head_capacity = cbd.Dim("HC")
    metadata_len = cbd.Dim("ML")
    work_rows = cbd.Dim("WR")
    ori_rows = cbd.Dim("O")
    cmp_rows = cbd.Dim("C")
    ori_k = cbd.Dim("K1")
    cmp_k = cbd.Dim("K2")
    cu_q_len = cbd.Dim("CQ")
    cu_ori_len = cbd.Dim("CO")
    cu_cmp_len = cbd.Dim("CC")
    seq_q_len = cbd.Dim("SQ")
    seq_ori_len = cbd.Dim("SO")
    seq_cmp_len = cbd.Dim("SC")
    residual_len = cbd.Dim("R")
    f32 = cbd.dtypes.float32
    i32 = cbd.dtypes.int32
    specs = _LaunchArgs(
        gm_dq=cbd.TensorSpec((q_rows, D), f32), gm_dori=cbd.TensorSpec((ori_rows, D), f32),
        gm_dcmp=cbd.TensorSpec((cmp_rows, D), f32), gm_dsinks=cbd.TensorSpec((head_capacity,), f32),
        gm_ori_l1=cbd.TensorSpec((token, ori_k), f32), gm_cmp_l1=cbd.TensorSpec((token, cmp_k), f32),
        gm_q=cbd.TensorSpec((q_rows, D), dtype), gm_dout=cbd.TensorSpec((q_rows, D), dtype),
        gm_out=cbd.TensorSpec((q_rows, D), dtype), gm_lse=cbd.TensorSpec((q_rows,), f32),
        gm_ori_kv=cbd.TensorSpec((ori_rows, D), dtype), gm_cmp_kv=cbd.TensorSpec((cmp_rows, D), dtype),
        gm_ori_indices=cbd.TensorSpec((token, ori_k), i32), gm_cmp_indices=cbd.TensorSpec((token, cmp_k), i32),
        gm_cu_q=cbd.TensorSpec((cu_q_len,), i32), gm_cu_ori=cbd.TensorSpec((cu_ori_len,), i32),
        gm_cu_cmp=cbd.TensorSpec((cu_cmp_len,), i32), gm_seq_q=cbd.TensorSpec((seq_q_len,), i32),
        gm_seq_ori=cbd.TensorSpec((seq_ori_len,), i32), gm_seq_cmp=cbd.TensorSpec((seq_cmp_len,), i32),
        gm_residual=cbd.TensorSpec((residual_len,), i32), gm_ori_topk=cbd.TensorSpec((token,), i32),
        gm_cmp_topk=cbd.TensorSpec((token,), i32), gm_sinks=cbd.TensorSpec((head_capacity,), f32),
        gm_metadata=cbd.TensorSpec((metadata_len,), i32), p_work=cbd.TensorSpec((work_rows, KV_TILE), dtype),
        ds_work=cbd.TensorSpec((work_rows, KV_TILE), dtype), scale=f32, ratio=cbd.dtypes.int64,
        q_size=cbd.dtypes.int64, s2_capacity=cbd.dtypes.int64, s3_capacity=cbd.dtypes.int64,
        batch_count=cbd.dtypes.int64, inv_head_count=f32, ori_mask=cbd.dtypes.int64, cmp_mask=cbd.dtypes.int64,
        win_left=cbd.dtypes.int64, win_right=cbd.dtypes.int64, has_seq_q=cbd.dtypes.int64,
        has_seq_ori=cbd.dtypes.int64, has_seq_cmp=cbd.dtypes.int64, has_ori_topk=cbd.dtypes.int64,
        has_cmp_topk=cbd.dtypes.int64, launch_blocks=cbd.dtypes.int64)
    return cbd.compile(_create_kernel_launcher(n1, flags, dtype), *specs)


def _make_flags_key(*, has_ori=False, has_cmp=False, ori_sparse=False, cmp_sparse=False, use_sinks=False):
    """按 Kernel 构造参数顺序编码静态功能，作为编译配置和缓存键。"""
    flags = (has_ori, has_cmp, ori_sparse, cmp_sparse, use_sinks)
    return "".join(str(int(flag)) for flag in flags)


def _aot_variants():
    """枚举有效的 KV 路径组合，避免为未启用的分支生成稀疏变体。"""
    for has_ori, has_cmp, ori_sparse, cmp_sparse, use_sinks in itertools.product((False, True), repeat=5):
        if not (has_ori or has_cmp) or (ori_sparse and not has_ori) or (cmp_sparse and not has_cmp):
            continue
        flags = _make_flags_key(has_ori=has_ori, has_cmp=has_cmp, ori_sparse=ori_sparse,
                                cmp_sparse=cmp_sparse, use_sinks=use_sinks)
        for n1 in (QUERY_TILE, 2 * QUERY_TILE):
            for dtype in (cbd.dtypes.bfloat16, cbd.dtypes.float16):
                yield n1, flags, dtype


def _export_variants():
    """隔离批量导出和运行时缓存，保留收集器对单层工厂循环的并行调度。"""
    _compile_grad.cache_clear()
    try:
        yield from _aot_variants()
    finally:
        # 工厂清理时关闭持有的句柄，收集模式下的句柄由 Native 发布会话关闭。
        _compile_grad.cache_clear()


@cbd.aot.export("sparse_flash_mla_grad")
def export_sparse_flash_mla_grad():
    """导出全部 64 种静态组合；核数、有效 head 数和序列长度留到运行时确定。"""
    for n1, flags, dtype in _export_variants():
        _compile_grad(n1, flags, dtype)


def _dummy(device, dtype, shape=(1,)):
    """为未启用的可选参数创建同设备零张量占位。"""
    return torch.zeros(shape, device=device, dtype=dtype)


def _pad_heads(tensor, n1, kernel_n1, value=0.0):
    """将 LSE 或 sinks 的 head 维补齐到 kernel 的静态分组大小。"""
    if n1 == kernel_n1:
        return tensor
    return F.pad(tensor, (0, kernel_n1 - n1), value=value)


def _pad_q_heads(tensor, kernel_n1):
    """将 Q/dOut/out 的 N1 维补齐到 64 或 128。"""
    n1 = tensor.shape[-2]
    if n1 == kernel_n1:
        return tensor
    return F.pad(tensor, (0, 0, 0, kernel_n1 - n1))


def _head_group_args(args, head_group):
    """按 head-group 平移 GM 基址，动态 TensorSpec 保留原始行跨度。"""
    if head_group == 0:
        return args
    start = head_group * QUERY_TILE
    return args._replace(
        gm_dq=args.gm_dq[start:], gm_dsinks=args.gm_dsinks[start:], gm_q=args.gm_q[start:],
        gm_dout=args.gm_dout[start:], gm_out=args.gm_out[start:], gm_lse=args.gm_lse[start:],
        gm_sinks=args.gm_sinks[start:], gm_metadata=args.gm_metadata[head_group * METADATA_GROUP_STRIDE:])


def _validate_storage(metadata, tokens, n1, sequences, bounds):
    """每次启动前校验当前调度表和长度。共享存储写入不会可靠地更新原张量的版本号。"""
    parts = [metadata]
    for _, _, prefix, used in sequences:
        if prefix is not None:
            parts.append(prefix)
        if used is not None:
            parts.append(used)
    # 长度和余数在设备侧归约，只把各自的上下界与调度表、序列描述一起取回。
    for _, tensor, _ in bounds:
        minimum, maximum = torch.aminmax(tensor)
        parts.extend((minimum.reshape(1), maximum.reshape(1)))
    values = (torch.cat(parts) if len(parts) > 1 else metadata).cpu().tolist()
    pos = METADATA_ELEMENTS
    for name, capacity, prefix, used in sequences:
        if prefix is not None:
            offsets = values[pos:pos + prefix.numel()]
            pos += prefix.numel()
            if offsets[0] != 0 or offsets[-1] != capacity or any(a > b for a, b in zip(offsets, offsets[1:])):
                raise ValueError(f"cu_seqlens_{name} must be nondecreasing from 0 to {capacity}")
        if used is not None:
            for i, length in enumerate(values[pos:pos + used.numel()]):
                limit = capacity if prefix is None else offsets[i + 1] - offsets[i]
                if not 0 <= length <= limit:
                    raise ValueError(f"seqused_{name} exceeds the storage of batch {i}")
            pos += used.numel()
    for name, _, limit in bounds:
        minimum, maximum = values[pos:pos + 2]
        if minimum < 0 or maximum > limit:
            raise ValueError(f"{name} values must be in [0, {limit}]")
        pos += 2
    _validate_schedule(values, tokens, n1)


def _validate_prefix(name, prefix, device, length=None):
    """TND 的每个批次读取两个相邻偏移，所有参与计算的前缀和必须包含同样多的批次。"""
    if (prefix is None or prefix.ndim != 1 or prefix.numel() < 1 or prefix.dtype != torch.int32
            or prefix.device != device
            or (length is not None and prefix.numel() != length)):
        raise ValueError(f"TND requires {name} to be an int32[B+1] tensor on {device}")


def _validate_lengths(name, tensor, batch_count, device):
    if tensor is not None and (tensor.shape != (batch_count,) or tensor.dtype != torch.int32
                               or tensor.device != device):
        raise ValueError(f"{name} must be an int32[B] tensor on {device}")


def _validate_sparse(name, kv, indices, lengths, mask, q):
    """在展平前校验索引和逐 token 长度的原始布局。"""
    if indices is None:
        if lengths is not None:
            raise ValueError(f"{name}_topk_length requires {name}_sparse_indices")
        return
    if kv is None:
        raise ValueError(f"{name} sparse indices require {name}_kv")
    expected = (*q.shape[:-2], 1)
    if indices.shape[:-1] != expected or indices.dtype != torch.int32 or indices.device != q.device:
        raise ValueError(f"{name}_sparse_indices must be int32 with shape {expected} + (K,) on {q.device}")
    if indices.shape[-1] == 0:
        raise ValueError(f"{name}_sparse_indices requires K > 0")
    if mask == 0 and lengths is None:
        raise ValueError(f"noncausal {name} sparse requires {name}_topk_length")
    if lengths is not None and (lengths.shape not in (expected, (math.prod(expected),))
                                or lengths.dtype != torch.int32 or lengths.device != q.device):
        raise ValueError(f"{name}_topk_length must match {expected} or its flat int32 view on {q.device}")


def _validate_inputs(q, dout, attn_out, softmax_lse, sinks, ori_kv, cmp_kv, ori_sparse_indices, cmp_sparse_indices,
                     cu_seqlens_q, cu_seqlens_ori_kv, cu_seqlens_cmp_kv, seqused_q, seqused_ori_kv, seqused_cmp_kv,
                     ori_topk_length, cmp_topk_length, cmp_residual_kv, softmax_scale, cmp_ratio, ori_mask_mode,
                     cmp_mask_mode, ori_win_left, ori_win_right, layout_q, layout_kv, metadata):
    """校验公开输入和标量参数，并返回归一化后的 cmp_ratio 与 softmax_scale。"""
    if (not isinstance(metadata, torch.Tensor) or metadata.dtype != torch.int32
            or metadata.shape != (METADATA_ELEMENTS,) or metadata.device != q.device):
        raise ValueError(f"metadata must be an int32[{METADATA_ELEMENTS}] tensor on {q.device}")
    if q.dtype not in (torch.float16, torch.bfloat16):
        raise TypeError("q/dout/attn_out/KV must use float16 or bfloat16")
    if dout.shape != q.shape or attn_out.shape != q.shape:
        raise ValueError("dout and attn_out must have the same shape as q")
    if dout.dtype != q.dtype or attn_out.dtype != q.dtype:
        raise TypeError("q, dout and attn_out must share a dtype")
    ratio = 1 if cmp_ratio is None else cmp_ratio
    _validate_modes(layout_q, layout_kv, ori_mask_mode, cmp_mask_mode, ori_win_left, ori_win_right, ratio)
    rank = 4 if layout_q == "BSND" else 3
    if q.ndim != rank or q.shape[-1] != D or not 1 <= q.shape[-2] <= 2 * QUERY_TILE:
        raise ValueError(f"q requires {layout_q} layout, D=512 and N1 in [1, 128]")
    if dout.device != q.device or attn_out.device != q.device:
        raise ValueError("q, dout and attn_out must share a device")
    lse_shape = (q.shape[0], 1, q.shape[1], q.shape[2]) if layout_q == "BSND" else (1, q.shape[0], q.shape[1])
    if softmax_lse.dtype != torch.float32 or softmax_lse.device != q.device or softmax_lse.shape != lse_shape:
        raise ValueError(f"softmax_lse must be float32 with shape {lse_shape} on {q.device}")
    if sinks is not None and (sinks.shape != (q.shape[-2],) or sinks.dtype != torch.float32
                              or sinks.device != q.device):
        raise ValueError("sinks must be a float32[N1] tensor on the same device as q")
    if ori_kv is None and cmp_kv is None:
        raise ValueError("at least one of ori_kv and cmp_kv is required")
    if layout_q == "BSND" and not q.numel():
        raise ValueError("BSND requires a positive batch size and query length")
    if layout_q == "TND":
        _validate_prefix("cu_seqlens_q", cu_seqlens_q, q.device)
        if cu_seqlens_q.numel() < 2:
            raise ValueError("cu_seqlens_q must describe at least one batch for nonempty q")
    for name, kv, prefix in (("ori", ori_kv, cu_seqlens_ori_kv), ("cmp", cmp_kv, cu_seqlens_cmp_kv)):
        if kv is None:
            continue
        if kv.dtype != q.dtype or kv.device != q.device or kv.ndim != rank or kv.shape[-2:] != (1, D):
            raise ValueError(f"{name}_kv must match q layout, dtype and device with N2=1 and D=512")
        if layout_q == "TND":
            _validate_prefix(f"cu_seqlens_{name}_kv", prefix, q.device, cu_seqlens_q.numel())
        elif not kv.shape[1]:
            raise ValueError(f"BSND requires a positive {name}_kv length")
        elif kv.shape[0] != q.shape[0]:
            raise ValueError(f"{name}_kv must have the same batch size as q")
    batch_count = q.shape[0] if layout_q == "BSND" else cu_seqlens_q.numel() - 1
    _validate_lengths("seqused_q", seqused_q, batch_count, q.device)
    _validate_lengths("seqused_ori_kv", seqused_ori_kv, batch_count, q.device)
    _validate_lengths("seqused_cmp_kv", seqused_cmp_kv, batch_count, q.device)
    _validate_lengths("cmp_residual_kv", cmp_residual_kv, batch_count, q.device)
    bounds = []
    for name, kv, indices, lengths, mask in (
            ("ori", ori_kv, ori_sparse_indices, ori_topk_length, ori_mask_mode),
            ("cmp", cmp_kv, cmp_sparse_indices, cmp_topk_length, cmp_mask_mode)):
        _validate_sparse(name, kv, indices, lengths, mask, q)
        if lengths is not None and lengths.numel():
            bounds.append((f"{name}_topk_length", lengths, indices.shape[-1]))
    if ori_kv is None and (seqused_ori_kv is not None or cu_seqlens_ori_kv is not None):
        raise ValueError("ori sequence inputs require ori_kv")
    if cmp_kv is None and (seqused_cmp_kv is not None or cu_seqlens_cmp_kv is not None or cmp_residual_kv is not None):
        raise ValueError("cmp sequence inputs require cmp_kv")

    if cmp_kv is not None and cmp_mask_mode == MASK_CAUSAL and ratio != 1 and cmp_residual_kv is None:
        raise ValueError("compressed causal attention requires cmp_residual_kv")
    if cmp_residual_kv is not None:
        bounds.append(("cmp_residual_kv", cmp_residual_kv, ratio - 1))
    scale = 1.0 if softmax_scale is None else float(softmax_scale)
    if not math.isfinite(scale):
        raise ValueError("softmax_scale must be finite")
    sequences = []
    for name, value, prefix, used in (("q", q, cu_seqlens_q, seqused_q),
                                      ("ori_kv", ori_kv, cu_seqlens_ori_kv, seqused_ori_kv),
                                      ("cmp_kv", cmp_kv, cu_seqlens_cmp_kv, seqused_cmp_kv)):
        if value is None:
            continue
        if layout_q == "BSND" and prefix is not None:
            _validate_prefix(f"cu_seqlens_{name}", prefix, q.device, batch_count + 1)
        capacity = value.shape[0] if layout_q == "TND" else value.shape[1]
        sequences.append((name, capacity, prefix if layout_q == "TND" else None, used))
    _validate_storage(metadata, q.numel() // (q.shape[-2] * D), q.shape[-2], sequences, bounds)
    return ratio, scale


def _sparse_flash_mla_grad_impl(q, dout, attn_out, softmax_lse, *, ori_kv=None, cmp_kv=None, ori_sparse_indices=None,
                                 cmp_sparse_indices=None, cu_seqlens_q=None, cu_seqlens_ori_kv=None,
                                 cu_seqlens_cmp_kv=None, seqused_q=None, seqused_ori_kv=None, seqused_cmp_kv=None,
                                 cmp_residual_kv=None, ori_topk_length=None, cmp_topk_length=None, sinks=None,
                                 metadata=None, softmax_scale=None, cmp_ratio=None, ori_mask_mode=0, cmp_mask_mode=0,
                                 ori_win_left=-1, ori_win_right=-1, layout_q="BSND", layout_kv="BSND"):
    """计算 dQ、dKV、dSinks 和稀疏 softmax L1Norm，输出布局与公开输入一致。"""
    ratio, scale = _validate_inputs(q, dout, attn_out, softmax_lse, sinks, ori_kv, cmp_kv,
                                    ori_sparse_indices, cmp_sparse_indices, cu_seqlens_q, cu_seqlens_ori_kv,
                                    cu_seqlens_cmp_kv, seqused_q, seqused_ori_kv, seqused_cmp_kv, ori_topk_length,
                                    cmp_topk_length, cmp_residual_kv,
                                    softmax_scale, cmp_ratio, ori_mask_mode, cmp_mask_mode, ori_win_left,
                                    ori_win_right, layout_q, layout_kv, metadata)
    if q.numel() == 0:
        return (
            q.clone(), torch.zeros_like(ori_kv) if ori_kv is not None else None,
            torch.zeros_like(cmp_kv) if cmp_kv is not None else None,
            torch.zeros_like(sinks) if sinks is not None else None,
            torch.zeros(ori_sparse_indices.shape, device=q.device, dtype=torch.float32)
            if ori_sparse_indices is not None else None,
            torch.zeros(cmp_sparse_indices.shape, device=q.device, dtype=torch.float32)
            if cmp_sparse_indices is not None else None)
    if torch.are_deterministic_algorithms_enabled():
        message = "sparse_flash_mla_grad uses unordered atomic reductions on NPU"
        if not torch.is_deterministic_algorithms_warn_only_enabled():
            raise RuntimeError(message)
        warnings.warn(message, RuntimeWarning, stacklevel=2)
    n1 = q.shape[-2]
    kernel_n1 = QUERY_TILE if n1 <= QUERY_TILE else 2 * QUERY_TILE
    q_kernel = _pad_q_heads(q.contiguous(), kernel_n1)
    dout_kernel = _pad_q_heads(dout.contiguous(), kernel_n1)
    out_kernel = _pad_q_heads(attn_out.contiguous(), kernel_n1)
    # 补位 head 的 exp(score - LSE) 必须为零，不能计入稀疏概率归约。
    lse_kernel = _pad_heads(softmax_lse.contiguous(), n1, kernel_n1, value=math.inf)
    token_count = q_kernel.shape[0] if layout_q == "TND" else q_kernel.shape[0] * q_kernel.shape[1]
    batch_count = q_kernel.shape[0] if layout_q == "BSND" else cu_seqlens_q.numel() - 1
    q_size = 0 if layout_q == "TND" else q_kernel.shape[1]

    # 所有可选 GM 参数使用同设备占位张量，由静态或运行时开关保护访问。
    device = q.device
    dummy_i32 = _dummy(device, torch.int32)
    dummy_kv = _dummy(device, q.dtype, (1, D))
    dummy_dkv = _dummy(device, torch.float32, (1, D))
    cu_q = cu_seqlens_q.contiguous() if cu_seqlens_q is not None else dummy_i32
    cu_ori = cu_seqlens_ori_kv.contiguous() if cu_seqlens_ori_kv is not None else dummy_i32
    cu_cmp = cu_seqlens_cmp_kv.contiguous() if cu_seqlens_cmp_kv is not None else dummy_i32
    seq_q = seqused_q.contiguous() if seqused_q is not None else dummy_i32
    seq_ori = seqused_ori_kv.contiguous() if seqused_ori_kv is not None else dummy_i32
    seq_cmp = seqused_cmp_kv.contiguous() if seqused_cmp_kv is not None else dummy_i32
    residual = cmp_residual_kv.contiguous() if cmp_residual_kv is not None else dummy_i32
    dummy_token_i32 = _dummy(device, torch.int32, (token_count,))
    ori_topk = ori_topk_length.reshape(-1).contiguous() if ori_topk_length is not None else dummy_token_i32
    cmp_topk = cmp_topk_length.reshape(-1).contiguous() if cmp_topk_length is not None else dummy_token_i32
    ori_idx = (ori_sparse_indices.reshape(token_count, -1).contiguous() if ori_sparse_indices is not None
               else _dummy(device, torch.int32, (token_count, 1)))
    cmp_idx = (cmp_sparse_indices.reshape(token_count, -1).contiguous() if cmp_sparse_indices is not None
               else _dummy(device, torch.int32, (token_count, 1)))
    # TND 的所有 batch 都可能没有压缩 token。物理占位满足正维度约束，逻辑长度由前缀和给出。
    ori_input = ori_kv.reshape(-1, D).contiguous() if ori_kv is not None and ori_kv.numel() else dummy_kv
    cmp_input = cmp_kv.reshape(-1, D).contiguous() if cmp_kv is not None and cmp_kv.numel() else dummy_kv
    sinks_input = (_pad_heads(sinks.contiguous(), n1, kernel_n1) if sinks is not None
                   else _dummy(device, torch.float32, (kernel_n1,)))
    # 跨 tile 和稀疏 scatter 的梯度均以 FP32 累加，返回前再转换为输入类型。
    dq_work = torch.zeros((token_count * kernel_n1, D), device=device, dtype=torch.float32)
    dori_work = (torch.zeros((ori_input.shape[0], D), device=device, dtype=torch.float32)
                 if ori_kv is not None else dummy_dkv)
    dcmp_work = (torch.zeros((cmp_input.shape[0], D), device=device, dtype=torch.float32)
                 if cmp_kv is not None else dummy_dkv)
    dsinks_work = torch.zeros((kernel_n1,), device=device, dtype=torch.float32)
    ori_l1 = torch.zeros_like(ori_idx, dtype=torch.float32)
    cmp_l1 = torch.zeros_like(cmp_idx, dtype=torch.float32)

    flags_key = _make_flags_key(
        has_ori=ori_kv is not None, has_cmp=cmp_kv is not None,
        ori_sparse=ori_sparse_indices is not None, cmp_sparse=cmp_sparse_indices is not None,
        use_sinks=sinks is not None)
    dtype = cbd.dtypes.bfloat16 if q.dtype == torch.bfloat16 else cbd.dtypes.float16
    block_dim = cbd.get_platform_info().cube_core_num
    p_work = torch.zeros((block_dim * QUERY_TILE, KV_TILE), device=device, dtype=q.dtype)
    ds_work = torch.zeros((block_dim * QUERY_TILE, KV_TILE), device=device, dtype=q.dtype)
    args = _LaunchArgs(
        gm_dq=dq_work, gm_dori=dori_work, gm_dcmp=dcmp_work, gm_dsinks=dsinks_work, gm_ori_l1=ori_l1,
        gm_cmp_l1=cmp_l1, gm_q=q_kernel.reshape(token_count * kernel_n1, D),
        gm_dout=dout_kernel.reshape(token_count * kernel_n1, D),
        gm_out=out_kernel.reshape(token_count * kernel_n1, D), gm_lse=lse_kernel.reshape(token_count * kernel_n1),
        gm_ori_kv=ori_input, gm_cmp_kv=cmp_input, gm_ori_indices=ori_idx, gm_cmp_indices=cmp_idx, gm_cu_q=cu_q,
        gm_cu_ori=cu_ori, gm_cu_cmp=cu_cmp, gm_seq_q=seq_q, gm_seq_ori=seq_ori, gm_seq_cmp=seq_cmp,
        gm_residual=residual, gm_ori_topk=ori_topk, gm_cmp_topk=cmp_topk, gm_sinks=sinks_input,
        gm_metadata=metadata.contiguous(), p_work=p_work, ds_work=ds_work, scale=scale, ratio=ratio, q_size=q_size,
        s2_capacity=ori_kv.shape[1] if ori_kv is not None and q_size else 0,
        s3_capacity=cmp_kv.shape[1] if cmp_kv is not None and q_size else 0, batch_count=batch_count,
        inv_head_count=1.0 / n1, ori_mask=ori_mask_mode, cmp_mask=cmp_mask_mode, win_left=ori_win_left,
        win_right=ori_win_right, has_seq_q=int(seqused_q is not None), has_seq_ori=int(seqused_ori_kv is not None),
        has_seq_cmp=int(seqused_cmp_kv is not None), has_ori_topk=int(ori_topk_length is not None),
        has_cmp_topk=int(cmp_topk_length is not None), launch_blocks=block_dim)
    compiled = _compile_grad(kernel_n1, flags_key, dtype)
    for head_group in range(kernel_n1 // QUERY_TILE):
        compiled(*_head_group_args(args, head_group))

    dq = dq_work.to(q.dtype).reshape(q_kernel.shape)
    if kernel_n1 != n1:
        dq = dq.narrow(-2, 0, n1)
    dori = dori_work[:ori_kv.numel() // D].to(q.dtype).reshape(ori_kv.shape) if ori_kv is not None else None
    dcmp = dcmp_work[:cmp_kv.numel() // D].to(q.dtype).reshape(cmp_kv.shape) if cmp_kv is not None else None
    dsinks = dsinks_work.narrow(0, 0, n1).clone() if sinks is not None else None
    return (
        dq.contiguous(), dori, dcmp, dsinks,
        ori_l1.reshape(ori_sparse_indices.shape) if ori_sparse_indices is not None else None,
        cmp_l1.reshape(cmp_sparse_indices.shape) if cmp_sparse_indices is not None else None)


@torch.library.custom_op("cannbotdsl::sparse_flash_mla_grad", mutates_args=(), device_types="npu")
def _sparse_flash_mla_grad_op(
    q: torch.Tensor, dout: torch.Tensor, attn_out: torch.Tensor, softmax_lse: torch.Tensor,
    ori_kv: Optional[torch.Tensor] = None, cmp_kv: Optional[torch.Tensor] = None,
    ori_sparse_indices: Optional[torch.Tensor] = None, cmp_sparse_indices: Optional[torch.Tensor] = None,
    cu_seqlens_q: Optional[torch.Tensor] = None, cu_seqlens_ori_kv: Optional[torch.Tensor] = None,
    cu_seqlens_cmp_kv: Optional[torch.Tensor] = None, seqused_q: Optional[torch.Tensor] = None,
    seqused_ori_kv: Optional[torch.Tensor] = None, seqused_cmp_kv: Optional[torch.Tensor] = None,
    cmp_residual_kv: Optional[torch.Tensor] = None, ori_topk_length: Optional[torch.Tensor] = None,
    cmp_topk_length: Optional[torch.Tensor] = None, sinks: Optional[torch.Tensor] = None,
    metadata: Optional[torch.Tensor] = None, softmax_scale: Optional[float] = None,
    cmp_ratio: Optional[int] = None, ori_mask_mode: int = 0, cmp_mask_mode: int = 0,
    ori_win_left: int = -1, ori_win_right: int = -1,
    layout_q: str = "BSND", layout_kv: str = "BSND") -> List[torch.Tensor]:
    """NPU dispatcher 入口；固定返回六个 Tensor，空 Tensor 表示未启用的可选输出。"""
    outputs = _sparse_flash_mla_grad_impl(
        q, dout, attn_out, softmax_lse, ori_kv=ori_kv, cmp_kv=cmp_kv, ori_sparse_indices=ori_sparse_indices,
        cmp_sparse_indices=cmp_sparse_indices, cu_seqlens_q=cu_seqlens_q, cu_seqlens_ori_kv=cu_seqlens_ori_kv,
        cu_seqlens_cmp_kv=cu_seqlens_cmp_kv, seqused_q=seqused_q, seqused_ori_kv=seqused_ori_kv,
        seqused_cmp_kv=seqused_cmp_kv, cmp_residual_kv=cmp_residual_kv, ori_topk_length=ori_topk_length,
        cmp_topk_length=cmp_topk_length, sinks=sinks, metadata=metadata, softmax_scale=softmax_scale,
        cmp_ratio=cmp_ratio, ori_mask_mode=ori_mask_mode, cmp_mask_mode=cmp_mask_mode, ori_win_left=ori_win_left,
        ori_win_right=ori_win_right, layout_q=layout_q, layout_kv=layout_kv)
    return [tensor if tensor is not None else q.new_empty((0,)) for tensor in outputs]


@_sparse_flash_mla_grad_op.register_fake
def _sparse_flash_mla_grad_fake(
    q, dout, attn_out, softmax_lse, ori_kv=None, cmp_kv=None, ori_sparse_indices=None, cmp_sparse_indices=None,
    cu_seqlens_q=None, cu_seqlens_ori_kv=None, cu_seqlens_cmp_kv=None, seqused_q=None, seqused_ori_kv=None,
    seqused_cmp_kv=None, cmp_residual_kv=None, ori_topk_length=None, cmp_topk_length=None, sinks=None,
    metadata=None, softmax_scale=None, cmp_ratio=None, ori_mask_mode=0, cmp_mask_mode=0, ori_win_left=-1,
    ori_win_right=-1, layout_q="BSND", layout_kv="BSND"):
    """为 torch.compile 推导六个固定位置输出的元信息，不执行输入校验或设备编译。"""

    def _optional_like(tensor, dtype=None):
        if tensor is None:
            return q.new_empty((0,))
        return tensor.new_empty(tensor.shape, dtype=dtype)

    return [q.new_empty(q.shape), _optional_like(ori_kv), _optional_like(cmp_kv), _optional_like(sinks),
            _optional_like(ori_sparse_indices, torch.float32), _optional_like(cmp_sparse_indices, torch.float32)]


def sparse_flash_mla_grad(q, dout, attn_out, softmax_lse, *, ori_kv=None, cmp_kv=None, ori_sparse_indices=None,
                          cmp_sparse_indices=None, cu_seqlens_q=None, cu_seqlens_ori_kv=None, cu_seqlens_cmp_kv=None,
                          seqused_q=None, seqused_ori_kv=None, seqused_cmp_kv=None, cmp_residual_kv=None,
                          ori_topk_length=None, cmp_topk_length=None, sinks=None, metadata=None, softmax_scale=None,
                          cmp_ratio=None, ori_mask_mode=0, cmp_mask_mode=0, ori_win_left=-1, ori_win_right=-1,
                          layout_q="BSND", layout_kv="BSND"):
    """执行 Sparse Flash MLA 反向计算，所有输入均为只读。

    q、dout、attn_out 采用 BSND 或 TND 布局，类型为 FP16 或 BF16，D=512，Q 有 1 至 128 个 head。
    ori_kv 和 cmp_kv 至少提供一项，每项含一个 KV head。TND 需要 Q 和各启用 KV 的批次前缀和。
    softmax_lse 和可选 sinks 使用 FP32。metadata 由对应的 metadata 算子在同一设备生成。

    softmax_scale 省略时与仓内前向一致，取 1.0。使用 ASC 默认缩放时，前后向均需显式传入 1/sqrt(512)。
    LSE 为 BSND 的 [B,1,S1,N1] 或 TND 的 [1,T1,N1]，topk_length 为 [B,S1,1] 或 [T1,1]，也可展平。
    只复用 token 数、64-head 组数均匹配的调度表。TND 前缀末值必须等于各路实际存储行数。
    每次调用均校验当前调度和长度。各路 topk_length 的取值范围为 [0, K]，cmp_residual_kv 为 [0, cmp_ratio)。
    跨核原子归约不保证逐位确定性，严格确定性模式会报错。

    稀疏索引按行存放有效前缀，可在尾部用 -1 补位。非因果稀疏路径还需传入每行有效长度。
    按顺序返回 dQ、dOriKV、dCmpKV、dSinks、ori_L1Norm、cmp_L1Norm。梯度与对应输入同形同类型，
    L1Norm 为与对应稀疏索引同形的 FP32 张量。缺少对应输入时，该位置返回 None。
    """
    if cmp_ratio is not None:
        cmp_ratio = _integer("cmp_ratio", cmp_ratio)
    ori_mask_mode = _integer("ori_mask_mode", ori_mask_mode)
    cmp_mask_mode = _integer("cmp_mask_mode", cmp_mask_mode)
    ori_win_left = _integer("ori_win_left", ori_win_left)
    ori_win_right = _integer("ori_win_right", ori_win_right)
    outputs = _sparse_flash_mla_grad_op(
        q, dout, attn_out, softmax_lse, ori_kv, cmp_kv, ori_sparse_indices, cmp_sparse_indices, cu_seqlens_q,
        cu_seqlens_ori_kv, cu_seqlens_cmp_kv, seqused_q, seqused_ori_kv, seqused_cmp_kv, cmp_residual_kv,
        ori_topk_length, cmp_topk_length, sinks, metadata, softmax_scale, cmp_ratio, ori_mask_mode, cmp_mask_mode,
        ori_win_left, ori_win_right, layout_q, layout_kv)
    return (
        outputs[0], outputs[1] if ori_kv is not None else None, outputs[2] if cmp_kv is not None else None,
        outputs[3] if sinks is not None else None,
        outputs[4] if ori_sparse_indices is not None else None,
        outputs[5] if cmp_sparse_indices is not None else None)
