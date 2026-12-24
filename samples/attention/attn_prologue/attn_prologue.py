# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


# fmt: off

"""支持 token 数泛化的 MXFP8 attention prologue。

小 T 对 QA/KV 使用 split-K，在归一化前合并 FP32 部分和；大 T 使用有界的
token 分块，QB 按 token 分块和 head 分配任务。权重预先转换为 FRACTAL_NZ，
跨核数据通过 GM 和生产者发布同步传递。DSL 根据每次调用的 T 进行编译特化。
FixPipe 使用补齐的物理尾块，公开输出和 cache 更新仍使用逻辑 T。
"""

from __future__ import annotations

import ctypes
import math
import numbers
from bisect import bisect_left
from functools import cache, lru_cache

import cannbotdsl as cbd
import torch
import torch_npu

from .impl.attn_prologue_kernel import run as _run
from .impl.attn_prologue_tiling import (
    FIXPIPE_DUAL_DST, NZ_C0_1B, NZ_M_FRAC,
    PANEL_BYTES, PANEL_K_FRACTALS, PANEL_N_FRACTALS, PANEL_OUTPUT_WIDTH, PANEL_RANK_WIDTH,
    PANEL_REDUCTION_WINDOWS, VL, ceil_div, is_l1_reuse_geometry,
)


FRACTAL_NZ = 29
ND_FORMATS = (0, 2)
MX_GROUP = 32
MX_PAIR = 2
MX_PAIR_WIDTH = MX_GROUP * MX_PAIR
ROPE_WIDTH_ALIGNMENT = 16
MAX_ROPE_WIDTH = 64
SUPPORTED_HEAD_COUNTS = (16, 64)
_AOT_GEOMETRY = (5120, 1280, 512, 64)
_TOKEN_RANGE_UPPERS = (16, 32, 48, 64, 80, 96, 192, 256)
MAX_COMPILED_KERNELS = 32
E4M3_MAX = 448.0
E8M0_BIAS = 127
FP32_EXP_BIAS = 127
FRACTAL_M = ROPE_WIDTH_ALIGNMENT


def kv_row_bytes(head_size):
    return head_size + (head_size // MX_GROUP) * 2


# torch dtype 到 DSL dtype 的静态映射（TensorSpec 构造用）。
_TORCH_TO_DSL_DTYPE = {torch.int8: cbd.dtypes.int8, torch.uint8: cbd.dtypes.uint8, torch.int64: cbd.dtypes.int64,
                       torch.float32: cbd.dtypes.float32, torch.bfloat16: cbd.dtypes.bfloat16}


ACL_MEMCPY_DEVICE_TO_HOST = 2


def _as_bytes(tensor: torch.Tensor) -> torch.Tensor:
    """以 int8 视图传递 FP8 原始字节，不转换数值，并保留 NZ 存储标记。"""
    if tensor.dtype in (torch.float8_e4m3fn, torch.float8_e8m0fnu):
        return tensor.view(torch.int8)
    return tensor


_KERNEL_ARGS = ("x", "dsx", "wqa", "dswqa", "wqb", "dswqb", "wkv", "dswkv", "gamma_qr", "gamma_kv", "sin", "cos",
                "index", "cache", "q", "qr", "dqr2d", "dqr3d", "ws_qa", "ws_kv", "norm_eps", "qr_bf16",)


def _nz_weight_on_host(weight):
    """Decode the backing NZ matrix before applying the logical tensor view (including its offset)."""
    # torch_npu records the base shape and physical sizes in PyTorch's tensor serialization metadata.
    sizes = {}
    for key in torch._utils.get_tensor_metadata(weight):
        if key.startswith(("base_sizes_/", "storage_sizes_/")):
            name, *dimensions = key.rstrip("/").split("/")
            sizes[name] = tuple(map(int, dimensions))
    base = sizes.get("base_sizes_", ())
    physical = sizes.get("storage_sizes_", ())
    if not base:
        # Older torch_npu exposes the storage descriptor through its storage reconstruction helper.
        backing = torch_npu._C._tensor_construct_from_storage(weight.untyped_storage())
        base = tuple(backing.shape)
    if not physical and len(base) == 2:
        physical = (ceil_div(base[1], NZ_C0_1B), ceil_div(base[0], NZ_M_FRAC), NZ_M_FRAC, NZ_C0_1B)
    if len(base) != 2:
        raise ValueError("NZ packing requires a two-dimensional backing weight")
    if len(physical) == 2:
        physical = (ceil_div(physical[1], NZ_C0_1B), ceil_div(physical[0], NZ_M_FRAC), NZ_M_FRAC, NZ_C0_1B)
    if (len(physical) != 4 or physical[2:] != (NZ_M_FRAC, NZ_C0_1B) or
            physical[0] * NZ_C0_1B < base[1] or physical[1] * NZ_M_FRAC < base[0]):
        raise ValueError(f"Unsupported QB NZ layout: base={base}, storage={physical}")
    size = math.prod(physical)
    storage = weight.untyped_storage()
    if size > storage.nbytes():
        raise ValueError("QB NZ layout exceeds its backing allocation")
    host = torch.empty(physical, dtype=torch.int8)
    copy_to_host = ctypes.CDLL("libascendcl.so").aclrtMemcpy
    copy_to_host.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    copy_to_host.restype = ctypes.c_int
    with torch.npu.device(weight.device):
        torch.npu.synchronize(weight.device)
        status = copy_to_host(host.data_ptr(), size, storage.data_ptr(), size, ACL_MEMCPY_DEVICE_TO_HOST)
    if status:
        raise RuntimeError(f"Weight D2H copy failed: {status}")
    dense = host.permute(1, 2, 0, 3).reshape(physical[1] * NZ_M_FRAC, physical[0] * NZ_C0_1B)
    dense = dense[:base[0], :base[1]].contiguous()
    return dense.as_strided(weight.shape, weight.stride(), weight.storage_offset())


def _pack_b_weight_panels(weight: torch.Tensor, *, transposed=False) -> torch.Tensor:
    """Pack logical QB weights into [output_panel, K_window, K1, N1, N0, K0] at weight load time."""
    if weight.ndim != 2:
        raise ValueError("Panel packing requires a two-dimensional weight")
    if weight.dtype not in (torch.int8, torch.float8_e4m3fn):
        raise TypeError("Panel packing requires int8 or float8_e4m3fn")
    output, rank = reversed(weight.shape) if transposed else weight.shape
    if rank != PANEL_RANK_WIDTH or output <= 0 or output % PANEL_OUTPUT_WIDTH:
        raise ValueError(f"QB rank must be {PANEL_RANK_WIDTH} and output must be divisible by {PANEL_OUTPUT_WIDTH}")
    if weight.device.type == "npu" and torch_npu.get_npu_format(weight) == FRACTAL_NZ:
        raw = _nz_weight_on_host(weight)
    else:
        if weight.device.type == "npu" and torch_npu.get_npu_format(weight) not in ND_FORMATS:
            raise ValueError("Weight packing supports ND or NZ storage")
        raw = _as_bytes(weight).cpu()
    if transposed:
        raw = raw.T
    packed = raw.reshape(output // PANEL_OUTPUT_WIDTH, PANEL_N_FRACTALS, NZ_M_FRAC,
                         PANEL_REDUCTION_WINDOWS, PANEL_K_FRACTALS, NZ_C0_1B).permute(0, 3, 4, 1, 2, 5).contiguous()
    return packed.view(-1, PANEL_BYTES).to(weight.device)


def _unpack_qb_for_eager(packed, output):
    """Materialize a temporary NZ weight only when a panel-only network takes the generic eager path."""
    panels = packed.cpu().view(output // PANEL_OUTPUT_WIDTH, PANEL_REDUCTION_WINDOWS, PANEL_K_FRACTALS,
                               PANEL_N_FRACTALS, NZ_M_FRAC, NZ_C0_1B)
    weight = panels.permute(0, 3, 4, 1, 2, 5).reshape(output, PANEL_RANK_WIDTH).view(torch.float8_e4m3fn)
    return to_nz(weight.to(packed.device))


def pack_attn_prologue_weights(wqb, *, transposed=False):
    """打包 [N*D,R] QB；模型权重 [R,N*D] 使用 transposed=True。返回的 panel 可跨步、跨图复用。"""
    packed = _pack_b_weight_panels(wqb, transposed=transposed)
    torch._dynamo.mark_static_address(packed, guard=False)
    return packed


def _buffer_layout(binding, tokens):
    plan = binding.plan
    table_rows = max(tokens, plan.pad_rows)
    hidden, rank, head = plan.hidden_size, plan.rank_size, plan.head_size
    q_columns = plan.head_count * head
    work, pad, workspace = plan.work_rows, plan.pad_rows, plan.workspace_rows
    int8, fp32, bf16 = torch.int8, torch.float32, torch.bfloat16
    return {"x": ((work, hidden), int8), "dsx": ((work, hidden // MX_PAIR_WIDTH, MX_PAIR), int8),
            "gamma_qr": ((1, rank), fp32), "gamma_kv": ((1, head), fp32),
            "sin": ((table_rows, binding.table_width), fp32), "cos": ((table_rows, binding.table_width), fp32),
            "index": ((tokens, 1), torch.int64), "cache": ((-1, kv_row_bytes(head)), torch.uint8),
            "q": ((pad if plan.l1_reuse else tokens, q_columns), bf16), "qr": ((pad, rank), int8),
            "dqr2d": ((pad, plan.qr_groups), int8), "dqr3d": ((pad, rank // MX_PAIR_WIDTH, MX_PAIR), int8),
            "ws_qa": ((workspace, rank), fp32), "ws_kv": ((workspace, head), fp32), "norm_eps": ((), None),
            "qr_bf16": ((pad, rank), bf16)}


def _artifact_contracts(binding):
    plan = binding.plan
    if not (plan.l1_reuse and plan.dynamic_tokens):
        raise ValueError(f"AOT template T={plan.token_count}, N={plan.head_count} requires "
                         "dynamic L1 reuse; tiling selected a fallback")
    # AOT 导出没有实际张量，权重规格来自所发布的 MXFP8 模板。
    layout = _buffer_layout(binding, plan.token_count)
    hidden, rank, head = plan.hidden_size, plan.rank_size, plan.head_size
    rows = plan.head_count * head
    _, panel_shape = binding.qb_panel_views(rows, rank)
    layout.update(wqa=((rank, hidden), torch.int8), dswqa=((rank, hidden // MX_PAIR_WIDTH, MX_PAIR), torch.int8),
                  wqb=(panel_shape, torch.int8), dswqb=((rows, rank // MX_PAIR_WIDTH, MX_PAIR), torch.int8),
                  wkv=((head, hidden), torch.int8), dswkv=((head, hidden // MX_PAIR_WIDTH, MX_PAIR), torch.int8))
    contracts = []
    for name in _KERNEL_ARGS:
        shape, dtype = layout[name]
        if name == "index":
            contracts.append(("dynT",))
        elif name == "cache":
            contracts.append(("dynCACHE",))
        elif dtype is None:
            contracts.append(("scalar", cbd.dtypes.float32))
        else:
            storage = "nz" if name in ("wqa", "wkv") else "nd"
            contracts.append(("tensor", shape, None, dtype, "npu:0", storage))
    return (*contracts, ("scalar", cbd.dtypes.int64))


def _runtime_contracts(args, dynamic_tokens):
    contracts = []
    for name, arg in zip(_KERNEL_ARGS, args, strict=True):
        if dynamic_tokens and name == "index":
            contracts.append(("dynT",))
        elif dynamic_tokens and name == "cache":
            contracts.append(("dynCACHE",))
        elif isinstance(arg, torch.Tensor):
            storage = "nz" if torch_npu.get_npu_format(arg) == FRACTAL_NZ else "nd"
            contracts.append(("tensor", tuple(arg.shape), tuple(arg.stride()), arg.dtype, str(arg.device), storage))
        else:
            contracts.append(("scalar", cbd.dtypes.float32))
    return (*contracts, ("scalar", cbd.dtypes.int64))


def _tensor_specs(plan, contracts):
    specs = []
    for contract in contracts:
        kind = contract[0]
        if kind == "dynT":
            specs.append(cbd.TensorSpec((cbd.Dim("TOKENS", 1, plan.token_count, 1), 1), cbd.dtypes.int64))
        elif kind == "dynCACHE":
            specs.append(cbd.TensorSpec((cbd.Dim("CACHE_ROWS", 1), kv_row_bytes(plan.head_size)), cbd.dtypes.uint8))
        elif kind == "tensor":
            _, shape, stride, dtype, _, storage = contract
            options = {} if stride is None else {"stride": stride}
            specs.append(cbd.TensorSpec(shape, _TORCH_TO_DSL_DTYPE[dtype], storage_format=storage, **options))
        else:
            specs.append(contract[1])
    return specs


@cache
def compile_cached(invocation, contracts):
    """按分块规格值和张量契约复用编译产物。"""
    launch = invocation.make_launch()
    return cbd.compile(launch, *_tensor_specs(invocation.plan, contracts))


def to_nz(weight: torch.Tensor) -> torch.Tensor:
    """在加载静态权重时，将 ND 权重一次性转换为 FRACTAL_NZ。"""
    if weight.device.type != "npu":
        raise ValueError("Weight passed to to_nz must be an NPU tensor")
    weight_nz = torch_npu.npu_format_cast(weight, FRACTAL_NZ)
    # npugraph_ex clones ordinary inputs into ND buffers. Keep the loaded NZ storage for replay.
    torch._dynamo.mark_static_address(weight_nz, guard=False)
    return weight_nz


def _require_nz(name: str, weight: torch.Tensor) -> torch.Tensor:
    fmt = torch_npu.get_npu_format(weight)
    if fmt != FRACTAL_NZ:
        raise ValueError(f"Weight {name} must use FRACTAL_NZ, got format={fmt}; "
                         f"convert it once with torch_npu.npu_format_cast({name}, {FRACTAL_NZ}) during weight loading")
    return weight


def _prepare_weights(wqa, wqb, wkv, descale_wqa, descale_wqb, descale_wkv, norm_weight_qr, norm_weight_kv,
                          *, token_count: int, rope_width: int, qb_operand=None):
    """绑定权重和执行规格。动态模板接受 1 到模板上界的 T，静态模板接受指定的 T。"""
    if torch.npu.is_current_stream_capturing():
        raise ValueError("prepare_attn_prologue owns persistent buffers; use attn_prologue for direct capture")
    if wqb is None and qb_operand is None:
        raise ValueError("wqb or a prepacked QB operand is required")
    for name, size in (("token_count", token_count), ("rope_width", rope_width)):
        if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
            raise ValueError(f"{name} must be a positive integer")
    weights = dict(wqa=wqa, wqb=wqb, wkv=wkv, descale_wqa=descale_wqa, descale_wqb=descale_wqb,
                   descale_wkv=descale_wkv, norm_weight_qr=norm_weight_qr, norm_weight_kv=norm_weight_kv)
    if qb_operand is not None or wqb is None:
        del weights["wqb"]
    _validate_tensor_metadata(weights, "wqa")
    if descale_wqb.ndim != 3:
        raise ValueError("descale_wqb must have shape [N*D,R/64,2]")
    qb_width = descale_wqb.shape[0]
    _validate_projection_weights(wqa, wqb, wkv, qb_width)
    for name in ("wqa", "wkv"):
        _validate_scale(name, weights[name], weights["descale_" + name])
    _require_dtype("descale_wqb", descale_wqb, torch.float8_e8m0fnu)
    _require_shape("descale_wqb", descale_wqb, (qb_width, wqa.shape[0] // MX_PAIR_WIDTH, MX_PAIR))
    if qb_operand is not None:
        _validate_packed_wqb(qb_operand, qb_width, wqa.shape[0], wqa.device)
    rank, hidden = wqa.shape
    head = wkv.shape[0]
    _validate_norm_inputs(norm_weight_qr, norm_weight_kv, rank, head)
    _validate_rope_width(rope_width, head)
    _validate_storage_layouts(weights)

    bucket = bisect_left(_TOKEN_RANGE_UPPERS, token_count)
    upper = _TOKEN_RANGE_UPPERS[bucket] if bucket < len(_TOKEN_RANGE_UPPERS) else None
    geometry = (token_count, hidden, rank, qb_width // head, head, rope_width)
    whole_qb = True
    binding = _run((geometry, whole_qb, upper))
    if qb_operand is not None and not binding.plan.l1_reuse:
        raise ValueError("qb_operand requires an L1-reuse decode tiling; supply raw wqb for other prepared paths")
    if qb_operand is None:
        qb_operand = pack_attn_prologue_weights(wqb) if binding.plan.l1_reuse else _as_bytes(wqb)
    operands = dict(
        wqa=_as_bytes(wqa), wqb=qb_operand,
        wkv=_as_bytes(wkv), dswqa=_as_bytes(descale_wqa), dswqb=_as_bytes(descale_wqb), dswkv=_as_bytes(descale_wkv),
        gamma_qr=norm_weight_qr.reshape(1, rank), gamma_kv=norm_weight_kv.reshape(1, head),
    )
    return PreparedAttnPrologue(binding, operands)


class PreparedAttnPrologue:
    """持有静态权重和工作区。每次 run 显式接收完整输入，同一实例顺序使用。"""

    def __init__(self, binding, operands):
        self._binding = binding
        self.plan = binding.plan
        self.workspace_bytes = self.plan.workspace_bytes
        self._device = operands["wqa"].device
        self._layout = _buffer_layout(binding, self.plan.token_count)
        self._operands = dict(operands, ws_qa=self._empty("ws_qa"), ws_kv=self._empty("ws_kv"))

    def _empty(self, name):
        shape, dtype = self._layout[name]
        return torch.empty(shape, dtype=dtype, device=self._device)

    def run(self, x, descale_x, rope_sin, rope_cos, cache_index, kv_cache, *, norm_eps: float = 1e-6):
        """执行本次输入，原地更新本次 kv_cache，返回 (q, qr_bf16, qr_fp8, descale_qr)。"""
        plan = self.plan
        _validate_norm_eps(norm_eps)
        inputs = dict(x=x, descale_x=descale_x, rope_sin=rope_sin, rope_cos=rope_cos, cache_index=cache_index,
                      kv_cache=kv_cache)
        _validate_tensor_metadata(inputs, "x")
        if x.device != self._device:
            raise ValueError("Inputs must be on the prepared weights' device")
        if x.ndim != 2 or x.shape[1] != plan.hidden_size:
            raise ValueError(f"x must have shape [T, {plan.hidden_size}]")
        tokens = x.shape[0]
        if not 1 <= tokens <= plan.token_count:
            raise ValueError(f"token count {tokens} is outside prepared range [1, {plan.token_count}]")
        if not plan.dynamic_tokens and tokens != plan.token_count:
            raise ValueError(f"static template requires T={plan.token_count}")
        _require_dtype("x", x, torch.float8_e4m3fn)
        _validate_scale("x", x, descale_x)
        for name, table in (("rope_sin", rope_sin), ("rope_cos", rope_cos)):
            _require_shape(name, table, (tokens, plan.rope_width))
            _require_dtype(name, table, torch.float32)
        _validate_cache_inputs(cache_index, kv_cache, tokens, plan.head_size)
        _validate_storage_layouts(inputs)

        def pad(name, source):
            shape, dtype = self._layout[name]
            if source.shape == shape:
                return source
            buffer = torch.zeros(shape, dtype=dtype, device=self._device)
            buffer[:tokens, : source.shape[1]].copy_(source)
            return buffer

        table_rows = self._layout["sin"][0][0]
        index = torch.full((table_rows, 1), -1, dtype=torch.int64, device=self._device)
        index[:tokens, 0].copy_(cache_index)
        q, qr, dqr, qr_bf16 = (self._empty(name) for name in ("q", "qr", "dqr3d", "qr_bf16"))
        qr[tokens:].zero_()
        dqr[tokens:].zero_()
        buffers = dict(self._operands, x=pad("x", _as_bytes(x)), dsx=pad("dsx", _as_bytes(descale_x)),
                       sin=pad("sin", rope_sin), cos=pad("cos", rope_cos), index=index[:tokens],
                       cache=kv_cache.view(-1, kv_row_bytes(plan.head_size)), q=q, qr=qr, dqr3d=dqr,
                       dqr2d=dqr.view(plan.pad_rows, plan.qr_groups), norm_eps=float(norm_eps), qr_bf16=qr_bf16)
        args = tuple(buffers[name] for name in _KERNEL_ARGS)
        contracts = _runtime_contracts(args, plan.dynamic_tokens)
        stream = torch.npu.current_stream(self._device)
        blocks = cbd.get_platform_info(stream=stream).cube_core_num
        if blocks <= 0:
            raise RuntimeError("No Cube cores available for the current NPU stream")
        program = compile_cached(self._binding, contracts)
        program(*args, blocks)
        return (q[:tokens].view(tokens, plan.head_count, plan.head_size), qr_bf16[:tokens],
                qr[:tokens], dqr[:tokens])


def _validate_norm_eps(norm_eps):
    """第 1 层：先检查host 标量，再访问设备张量元数据。"""
    if isinstance(norm_eps, bool) or not isinstance(norm_eps, numbers.Real):
        raise TypeError("Parameter norm_eps must be a host real scalar")
    if not 0 < norm_eps < math.inf:
        raise ValueError("Parameter norm_eps must be finite and positive")


def _validate_tensor_metadata(tensors, reference="x"):
    """第 2 层：检查公共张量类型、设备一致性及连续性。"""
    for name, tensor in tensors.items():
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"Input {name} must be a torch.Tensor")
    device = tensors[reference].device
    if device.type != "npu":
        raise ValueError(f"Input {reference} must be an NPU tensor")
    for name, tensor in tensors.items():
        if tensor.device != device:
            raise ValueError(f"Input {name} must be on the same NPU as {reference}")
        if not tensor.is_contiguous():
            raise ValueError(f"Input {name} must be contiguous")


def _require_dtype(name, tensor, dtype):
    if tensor.dtype != dtype:
        raise TypeError(f"Input {name} must have dtype {dtype}, got {tensor.dtype}")


def _require_shape(name, tensor, shape):
    if tuple(tensor.shape) != shape:
        raise ValueError(f"Input {name} must have shape {shape}, got {tuple(tensor.shape)}")


def _validate_projection_weights(wqa, wqb, wkv, qb_width):
    """第 3a 层：检查 payload 元数据及三个投影的关联轴。"""
    for name, tensor in (("wqa", wqa), ("wqb", wqb), ("wkv", wkv)):
        if name == "wqb" and tensor is None:
            continue
        if tensor.ndim != 2 or any(size <= 0 for size in tensor.shape):
            raise ValueError(f"Input {name} must be a nonempty matrix")
        _require_dtype(name, tensor, torch.float8_e4m3fn)
    _, hidden_size = wqa.shape
    rank_size, head_size = wqa.shape[0], wkv.shape[0]
    for name, width in (("hidden_size", hidden_size), ("rank_size", rank_size), ("head_size", head_size)):
        if width % MX_PAIR_WIDTH:
            raise ValueError(f"Dimension {name} must be divisible by {MX_PAIR_WIDTH}, got {width}")
    if wkv.shape[1] != hidden_size:
        raise ValueError("Weights wqa and wkv must reduce over the input hidden axis")
    if wqb is not None and wqb.shape != (qb_width, rank_size):
        raise ValueError("Weight wqb must reduce over the QA rank axis")
    if qb_width % head_size:
        raise ValueError("Weight wqb output width must be divisible by head_size")
    head_count = qb_width // head_size
    if head_count not in SUPPORTED_HEAD_COUNTS:
        raise ValueError(f"Q head count must be one of {SUPPORTED_HEAD_COUNTS}, got {head_count}")


def _validate_scale(name, payload, scale):
    rows, width = payload.shape
    _require_dtype("descale_" + name, scale, torch.float8_e8m0fnu)
    _require_shape("descale_" + name, scale, (rows, width // MX_PAIR_WIDTH, MX_PAIR))


def _validate_norm_inputs(norm_weight_qr, norm_weight_kv, rank_size, head_size):
    """第 3c 层：RMSNorm 权重必须覆盖对应的完整归约轴。"""
    for name, tensor, width in (("norm_weight_qr", norm_weight_qr, rank_size),
                                ("norm_weight_kv", norm_weight_kv, head_size),):
        _require_shape(name, tensor, (width,))
        _require_dtype(name, tensor, torch.float32)


def _validate_rope_width(rope_width, head_size):
    if rope_width % 2 or rope_width > head_size:
        raise ValueError("RoPE width must be even and no larger than head_size")
    if rope_width % ROPE_WIDTH_ALIGNMENT or rope_width > MAX_ROPE_WIDTH:
        # 两个 FP32 半区的起点都需要按 UB_ALIGN 字节对齐。
        raise NotImplementedError(
            f"RoPE width must be divisible by {ROPE_WIDTH_ALIGNMENT} and at most {MAX_ROPE_WIDTH}, got {rope_width}")
    if head_size // 2 < rope_width:
        raise NotImplementedError("RoPE tail must fit in the second FixPipe feature slice")


def _validate_cache_inputs(cache_index, kv_cache, token_count, head_size):
    """第 3e 层：检查 cache 存储；索引范围及唯一性由调用方保证。"""
    _require_shape("cache_index", cache_index, (token_count,))
    _require_dtype("cache_index", cache_index, torch.int64)
    row_bytes = kv_row_bytes(head_size)
    if kv_cache.ndim != 4:
        raise ValueError(f"Cache kv_cache must have shape [P, BS, 1, {row_bytes}] with P, BS > 0")
    if tuple(kv_cache.shape[2:]) != (1, row_bytes) or kv_cache.shape[0] <= 0 or kv_cache.shape[1] <= 0:
        raise ValueError(f"Cache kv_cache must have shape [P, BS, 1, {row_bytes}] with P, BS > 0")
    _require_dtype("kv_cache", kv_cache, torch.uint8)


def _validate_storage_layouts(tensors):
    """第 4 层：逻辑元数据检查通过后，再检查物理存储布局。"""
    for name, tensor in tensors.items():
        if name in ("wqa", "wqb", "wkv"):
            _require_nz(name, tensor)
        elif torch_npu.get_npu_format(tensor) not in ND_FORMATS:
            raise ValueError(f"Input {name} must use ND storage (format 0 or 2)")


@cbd.aot.export("attn_prologue")
def export_attn_prologue():
    """为 8 个 T 范围模板 × N∈{16,64} 收集 AOT 编译请求，不启动 Provider。

    T 使用 ``Dim("TOKENS", 1, range_max, 1)`` 的运行时契约，不枚举具体 T；
    kv_cache 行维同样动态，避免容量差异把同一 range 拆成多个产物。
    """
    hidden, rank, head, rope = _AOT_GEOMETRY
    compile_cached.cache_clear()
    try:
        for head_count in SUPPORTED_HEAD_COUNTS:
            for upper in _TOKEN_RANGE_UPPERS:
                invocation = _run(((upper, hidden, rank, head_count, head, rope), True, upper))
                program = compile_cached(invocation, _artifact_contracts(invocation))
                program.close()
                for input_bf16 in (False, True):
                    program = cbd.compile(invocation.make_functional_launch(input_bf16),
                                          *_functional_specs(invocation, input_bf16))
                    program.close()
    finally:
        compile_cached.cache_clear()


def _validate_packed_wqb(packed, output, rank, device):
    if not isinstance(packed, torch.Tensor):
        raise TypeError("packed_wqb must be a Tensor returned by pack_attn_prologue_weights")
    if output % PANEL_OUTPUT_WIDTH or rank != PANEL_RANK_WIDTH:
        raise ValueError("packed_wqb requires a panel-aligned QB projection")
    expected = (output // PANEL_OUTPUT_WIDTH * PANEL_REDUCTION_WINDOWS, PANEL_BYTES)
    _require_shape("packed_wqb", packed, expected)
    _require_dtype("packed_wqb", packed, torch.int8)
    if packed.device != device or not packed.is_contiguous() or torch_npu.get_npu_format(packed) not in ND_FORMATS:
        raise ValueError("packed_wqb must be contiguous ND on the same NPU as x")


def _validate_projection_inputs(x, wqa, wqb, wkv, qb_width, *, input_bf16=False):
    """第 3a 层：检查 payload 元数据及三个投影的关联轴。"""
    for name, tensor in (("x", x), ("wqa", wqa), ("wqb", wqb), ("wkv", wkv)):
        if name == "wqb" and tensor is None:
            continue
        if tensor.ndim != 2 or any(size <= 0 for size in tensor.shape):
            raise ValueError(f"Input {name} must be a nonempty matrix")
        _require_dtype(name, tensor, torch.bfloat16 if name == "x" and input_bf16 else torch.float8_e4m3fn)
    _, hidden_size = x.shape
    rank_size, head_size = wqa.shape[0], wkv.shape[0]
    for name, width in (("hidden_size", hidden_size), ("rank_size", rank_size), ("head_size", head_size)):
        if width % MX_PAIR_WIDTH:
            raise ValueError(f"Dimension {name} must be divisible by {MX_PAIR_WIDTH}, got {width}")
    if wqa.shape[1] != hidden_size or wkv.shape[1] != hidden_size:
        raise ValueError("Weights wqa and wkv must reduce over the input hidden axis")
    if wqb is not None:
        _require_shape("wqb", wqb, (qb_width, rank_size))
    if qb_width % head_size:
        raise ValueError("Weight wqb output width must be divisible by head_size")
    head_count = qb_width // head_size
    if head_count not in SUPPORTED_HEAD_COUNTS:
        raise ValueError(f"Q head count must be one of {SUPPORTED_HEAD_COUNTS}, got {head_count}")


def _validate_scale_inputs(tensors, qb_width):
    """第 3b 层：每 MX_GROUP 个 payload 元素对应一个 E8M0 scale。"""
    for payload_name in ("x", "wqa", "wqb", "wkv"):
        scale_name = "descale_" + payload_name
        if scale_name not in tensors:
            continue
        scale = tensors[scale_name]
        rows, reduction_width = ((qb_width, tensors["wqa"].shape[0]) if payload_name == "wqb"
                                 else tensors[payload_name].shape)
        _require_dtype(scale_name, scale, torch.float8_e8m0fnu)
        _require_shape(scale_name, scale, (rows, reduction_width // MX_PAIR_WIDTH, MX_PAIR))


def _validate_rope_inputs(rope_sin, rope_cos, token_count, head_size):
    """第 3d 层：检查 RoPE 行数及尾部特征对齐约束。"""
    if rope_sin.ndim != 2:
        raise ValueError("RoPE tables must be 2-D with shape [T, Dr]")
    if (rope_sin.shape[0] != token_count or rope_sin.shape[1] <= 0 or rope_cos.shape != rope_sin.shape):
        raise ValueError("RoPE tables must share shape [T, Dr] with Dr > 0")
    rope_width = rope_sin.shape[1]
    if rope_width % 2 or rope_width > head_size:
        raise ValueError("RoPE width must be even and no larger than head_size")
    if rope_width % FRACTAL_M or rope_width > VL:
        # 两个 FP32 半区的起点都需要按 UB_ALIGN 字节对齐。
        raise NotImplementedError(f"RoPE width must be divisible by {FRACTAL_M} and at most {VL}, got {rope_width}")
    if head_size // FIXPIPE_DUAL_DST < rope_width:
        raise NotImplementedError("RoPE tail must fit in the second FixPipe feature slice")
    _require_dtype("rope_sin", rope_sin, torch.float32)
    _require_dtype("rope_cos", rope_cos, torch.float32)


def _validate_attn_prologue_inputs(x, wqa, wqb, wkv, descale_x, descale_wqa, descale_wqb, descale_wkv, norm_weight_qr,
                                   norm_weight_kv, rope_sin, rope_cos, cache_index, kv_cache, *, norm_eps,
                                   packed_wqb=None):
    """按层次和计算模块校验输入，不读取设备张量值。分块容量及 NZ 网格检查仍由 分块器负责。cache_index 的取值范围和唯一性由调用方保证。"""
    _validate_norm_eps(norm_eps)
    tensors = dict(x=x, wqa=wqa, wqb=wqb, wkv=wkv, descale_x=descale_x, descale_wqa=descale_wqa,
                   descale_wqb=descale_wqb, descale_wkv=descale_wkv, norm_weight_qr=norm_weight_qr,
                   norm_weight_kv=norm_weight_kv, rope_sin=rope_sin, rope_cos=rope_cos, cache_index=cache_index,
                   kv_cache=kv_cache)
    if descale_x is None:
        del tensors["descale_x"]
    if wqb is None:
        if packed_wqb is None:
            raise ValueError("wqb or a prepacked QB operand is required")
        del tensors["wqb"]
    elif packed_wqb is not None:
        # A supplied raw weight is only a fallback source. The panel has its own layout contract.
        if not isinstance(wqb, torch.Tensor) or wqb.device != x.device:
            raise ValueError("wqb must be a Tensor on the same NPU as x")
        del tensors["wqb"]
    _validate_tensor_metadata(tensors)
    if descale_wqb.ndim != 3:
        raise ValueError("descale_wqb must have shape [N*D,R/64,2]")
    qb_width = descale_wqb.shape[0]
    _validate_projection_inputs(x, wqa, wqb, wkv, qb_width, input_bf16=descale_x is None)
    _validate_scale_inputs(tensors, qb_width)
    if packed_wqb is not None:
        _validate_packed_wqb(packed_wqb, qb_width, wqa.shape[0], x.device)
    _validate_norm_inputs(norm_weight_qr, norm_weight_kv, wqa.shape[0], wkv.shape[0])
    _validate_rope_inputs(rope_sin, rope_cos, x.shape[0], wkv.shape[0])
    _validate_cache_inputs(cache_index, kv_cache, x.shape[0], wkv.shape[0])
    _validate_storage_layouts(tensors)
    return qb_width


class NetworkAttnPrologue:
    def __init__(self, wqa, wkv, wqb, descale_wqa, descale_wkv, descale_wqb, norm_weight_qr, norm_weight_kv, *,
                 attention_type: str = "win", weight_nz: bool = True, norm_eps: float = 1e-20):
        self.weight_nz = bool(weight_nz)
        if not self.weight_nz:
            raise ValueError("weight_nz=False is unsupported because WQA and WKV require FRACTAL_NZ storage")
        self.attention_type = attention_type
        self.norm_eps = float(norm_eps)
        self._static = dict(wqa=self._network_weight(wqa, descale_wqa, "wqa"),
                            wkv=self._network_weight(wkv, descale_wkv, "wkv"),
                            wqb=(None, self._network_scale(wqb, descale_wqb, "wqb")))
        self.gamma_qr = _network_gamma(norm_weight_qr, "norm_weight_qr")
        self.gamma_kv = _network_gamma(norm_weight_kv, "norm_weight_kv")
        self.packed_wqb = pack_attn_prologue_weights(wqb, transposed=True)
        # The model already owns the input storages (including any shared FP32 gamma).
        model_tensors = (wqa, wkv, wqb, descale_wqa, descale_wkv, descale_wqb, norm_weight_qr, norm_weight_kv)
        borrowed = {t.untyped_storage().data_ptr() for t in model_tensors}
        owned = {}
        for tensor in (*self.projection_inputs().values(), self.packed_wqb):
            if tensor is not None:
                storage = tensor.untyped_storage()
                if storage.data_ptr() not in borrowed:
                    owned[storage.data_ptr()] = storage.nbytes()
        self._weight_bytes = sum(owned.values())

    def memory_bytes(self):
        """该实例在模型权重之外持有的 NPU storage 字节数；相同 storage 只计一次。"""
        return self._weight_bytes

    def projection_inputs(self):
        """函数式入口和显式 prepare 共用的投影参数；QB 数据由单独传入的 packed_wqb 提供。"""
        return dict(wqa=self._static["wqa"][0], wkv=self._static["wkv"][0], wqb=None,
                    descale_wqa=self._static["wqa"][1], descale_wkv=self._static["wkv"][1],
                    descale_wqb=self._static["wqb"][1], norm_weight_qr=self.gamma_qr, norm_weight_kv=self.gamma_kv)

    @staticmethod
    def _network_scale(weight, descale, name):
        if weight.dim() != 2 or descale.dim() != 3:
            raise ValueError(f"{name}: weight must be [K,N] and scale [K/64,N,2]")
        reduction, output = weight.shape
        if reduction % MX_PAIR_WIDTH or descale.shape != (reduction // MX_PAIR_WIDTH, output, MX_PAIR):
            raise ValueError(f"{name}: unsupported weight/scale layout")
        if descale.dtype != torch.uint8:
            raise TypeError(f"{name}: weight_scale must be uint8 E8M0 bytes")
        return descale.transpose(0, 1).contiguous().view(torch.float8_e8m0fnu)

    def _network_weight(self, weight, descale, name):
        scale_nk = self._network_scale(weight, descale, name)
        if torch_npu.get_npu_format(weight) == FRACTAL_NZ:
            if weight.dtype != torch.float8_e4m3fn:
                raise TypeError(f"{name}: NZ network weights must be float8_e4m3fn")
            weight_nk = _nz_weight_on_host(weight).T.contiguous().to(weight.device).view(weight.dtype)
        else:
            weight_nk = weight.transpose(0, 1).contiguous()
        return to_nz(weight_nk), scale_nk

    def _rope_tables(self, attn_metadata, tokens, attention_type):
        key = "win" if attention_type == "win" else "comp"
        table = attn_metadata["cos_sin"][key]
        if not isinstance(table, (tuple, list)) or len(table) != 2:
            raise ValueError("cos_sin entries must be (cos, sin) tuples")
        cos, sin = table
        if cos.shape[0] != tokens or sin.shape[0] != tokens:
            raise ValueError("RoPE table token length differs from x")
        return cos.reshape(tokens, -1).contiguous(), sin.reshape(tokens, -1).contiguous()

    def compute_win_cache(self, x, kv_cache, attn_metadata, *, attention_type=None, norm_eps=None):
        tokens = x.shape[0]
        if x.dtype != torch.bfloat16 or x.dim() != 2:
            raise TypeError("x must be BF16 [T,H]")
        # 网络传入的是 KVCache 对象，算法侧只接收其中的 win_kv Tensor。
        if not isinstance(kv_cache, torch.Tensor):
            if not hasattr(kv_cache, "win_kv"):
                raise TypeError("kv_cache must be a Tensor or expose .win_kv")
            kv_cache = kv_cache.win_kv
        # 当前层必须显式给出 attention_type，否则 win/comp 位置表会取错。
        attention_type = attention_type or attn_metadata.get("attention_type", self.attention_type)
        cos, sin = self._rope_tables(attn_metadata, tokens, attention_type)
        cache_index = attn_metadata["cache_slot_mapping"]["win_kv"].reshape(tokens)
        if cache_index.dtype != torch.int64:
            raise TypeError("cache_slot_mapping must be INT64")
        eps = float(norm_eps if norm_eps is not None else attn_metadata.get("norm_eps", self.norm_eps))
        q, qr, _, _ = attn_prologue(
            x, **self.projection_inputs(), descale_x=None, rope_sin=sin, rope_cos=cos,
            cache_index=cache_index, kv_cache=kv_cache, norm_eps=eps, packed_wqb=self.packed_wqb,
        )
        return kv_cache, qr, q


def _network_gamma(gamma, name):
    if gamma.dtype == torch.bfloat16:
        return gamma.float()
    if gamma.dtype == torch.float32:
        return gamma
    raise TypeError(f"{name} must be BF16 or FP32")


def _scale_bytes(name, scale):
    # E8M0 inputs prevent npugraph_ex from decomposing auto_functionalized_v2 for the mutable KV cache.
    if not isinstance(scale, torch.Tensor):
        raise TypeError(f"Input {name} must be a torch.Tensor")
    _require_dtype(name, scale, torch.float8_e8m0fnu)
    return scale.view(torch.uint8)


def _restore_scale_dtype(scale):
    # Direct dispatcher callers can also supply an E8M0 tensor.
    return scale.view(torch.float8_e8m0fnu) if scale.dtype == torch.uint8 else scale


def attn_prologue(x, wqa, wqb, wkv, descale_x, descale_wqa, descale_wqb, descale_wkv, norm_weight_qr,
                  norm_weight_kv, rope_sin, rope_cos, cache_index, kv_cache, *, norm_eps=1e-6, packed_wqb=None):
    """返回 (q, qr_bf16, qr_fp8, descale_qr)，原地更新 kv_cache。BF16 x 使用 descale_x=None。

    qr_fp8 和 descale_qr 是 QB 使用的 E4M3FN 和 E8M0 编码字节，均以 int8 返回。
    直接捕图前须在权重加载期调用 pack_attn_prologue_weights(wqb)，通过 packed_wqb 传入。
    """
    _validate_norm_eps(norm_eps)
    return torch.ops.cannbotdsl.attn_prologue(
        x, wqa, wqb, wkv, None if descale_x is None else _scale_bytes("descale_x", descale_x),
        _scale_bytes("descale_wqa", descale_wqa), _scale_bytes("descale_wqb", descale_wqb),
        _scale_bytes("descale_wkv", descale_wkv), norm_weight_qr, norm_weight_kv, rope_sin, rope_cos,
        cache_index, kv_cache, float(norm_eps), packed_wqb)


def _attn_prologue_fake(x, wqa, wqb, wkv, descale_x, descale_wqa, descale_wqb, descale_wkv, norm_weight_qr,
                        norm_weight_kv, rope_sin, rope_cos, cache_index, kv_cache, norm_eps=1e-6, packed_wqb=None):
    tokens, rank, head = x.shape[0], wqa.shape[0], wkv.shape[0]
    qb_width = descale_wqb.shape[0] if wqb is None else wqb.shape[0]
    return (x.new_empty((tokens, qb_width // head, head), dtype=torch.bfloat16),
            x.new_empty((tokens, rank), dtype=torch.bfloat16),
            x.new_empty((tokens, rank), dtype=torch.int8),
            x.new_empty((tokens, rank // MX_PAIR_WIDTH, MX_PAIR), dtype=torch.int8))


@lru_cache(maxsize=MAX_COMPILED_KERNELS)
def _compile_functional(binding, input_bf16):
    return cbd.compile(binding.make_functional_launch(input_bf16), *_functional_specs(binding, input_bf16))


def _functional_specs(binding, input_bf16):
    plan = binding.plan
    tokens = cbd.Dim("TOKENS", 1, plan.token_count, 1)
    base = _tensor_specs(plan, _artifact_contracts(binding))
    return [*base[:-1],
            cbd.TensorSpec((tokens, plan.hidden_size), cbd.dtypes.bfloat16 if input_bf16 else cbd.dtypes.int8),
            cbd.TensorSpec((tokens, plan.hidden_size // MX_GROUP), cbd.dtypes.int8),
            cbd.TensorSpec((tokens, plan.rope_width), cbd.dtypes.float32),
            cbd.TensorSpec((tokens, plan.rope_width), cbd.dtypes.float32), base[-1]]


def _launch_blocks(device):
    stream = torch.npu.current_stream(device)
    blocks = cbd.get_platform_info(stream=stream).cube_core_num
    if blocks <= 0:
        raise RuntimeError("No Cube cores available for the current NPU stream")
    return blocks


def _attn_prologue(x: torch.Tensor, wqa: torch.Tensor, wqb: torch.Tensor | None, wkv: torch.Tensor,
                   descale_x: torch.Tensor | None, descale_wqa: torch.Tensor, descale_wqb: torch.Tensor,
                   descale_wkv: torch.Tensor, norm_weight_qr: torch.Tensor, norm_weight_kv: torch.Tensor,
                   rope_sin: torch.Tensor, rope_cos: torch.Tensor, cache_index: torch.Tensor, kv_cache: torch.Tensor,
                   norm_eps: float = 1e-6, packed_wqb: torch.Tensor | None = None
                   ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if descale_x is not None:
        descale_x = _restore_scale_dtype(descale_x)
    descale_wqa = _restore_scale_dtype(descale_wqa)
    descale_wqb = _restore_scale_dtype(descale_wqb)
    descale_wkv = _restore_scale_dtype(descale_wkv)
    qb_width = _validate_attn_prologue_inputs(
        x, wqa, wqb, wkv, descale_x, descale_wqa, descale_wqb, descale_wkv, norm_weight_qr,
        norm_weight_kv, rope_sin, rope_cos, cache_index, kv_cache, norm_eps=norm_eps, packed_wqb=packed_wqb)
    tokens, hidden = x.shape
    rank, head = wqa.shape[0], wkv.shape[0]
    heads = qb_width // head
    geometry = (tokens, hidden, rank, heads, head, rope_sin.shape[1])
    binding = None
    if is_l1_reuse_geometry(*geometry):
        upper = _TOKEN_RANGE_UPPERS[bisect_left(_TOKEN_RANGE_UPPERS, tokens)]
        binding = _run((geometry, True, upper))
    if binding is None or not binding.plan.l1_reuse:
        if torch.npu.is_current_stream_capturing():
            raise ValueError("Direct capture requires a valid L1-reuse decode tiling with sufficient on-chip capacity")
        if descale_x is None:
            x, descale_x = _quantize_mxfp8_x(x)
        if wqb is None:
            wqb = _unpack_qb_for_eager(packed_wqb, qb_width)
        prepared = _prepare_weights(wqa, wqb, wkv, descale_wqa, descale_wqb, descale_wkv, norm_weight_qr,
                                    norm_weight_kv, token_count=x.shape[0], rope_width=rope_sin.shape[1])
        return prepared.run(x, descale_x, rope_sin, rope_cos, cache_index, kv_cache, norm_eps=norm_eps)
    tiling = binding.plan
    if packed_wqb is None:
        if torch.npu.is_current_stream_capturing():
            raise ValueError("Pack QB weights during weight loading and pass packed_wqb before direct capture")
        packed_wqb = pack_attn_prologue_weights(wqb)
    work_rows = tiling.work_rows
    pad_rows = tiling.pad_rows
    padded_x = torch.empty((work_rows, hidden), dtype=torch.int8, device=x.device)
    padded_dsx = torch.empty((work_rows, hidden // MX_PAIR_WIDTH, MX_PAIR), dtype=torch.int8, device=x.device)
    sin = torch.empty((pad_rows, VL), dtype=torch.float32, device=x.device)
    cos = torch.empty_like(sin)
    q = torch.empty((pad_rows, heads, head), dtype=torch.bfloat16, device=x.device)
    qr_fp8 = torch.empty((pad_rows, rank), dtype=torch.int8, device=x.device)
    qr = torch.empty((pad_rows, rank), dtype=torch.bfloat16, device=x.device)
    dqr = torch.empty((pad_rows, rank // MX_PAIR_WIDTH, MX_PAIR), dtype=torch.int8, device=x.device)
    ws_qa = torch.empty((tiling.workspace_rows, rank), dtype=torch.float32, device=x.device)
    ws_kv = torch.empty((tiling.workspace_rows, head), dtype=torch.float32, device=x.device)
    input_bf16 = descale_x is None
    live_dsx = (torch.empty((tokens, hidden // MX_GROUP), dtype=torch.int8, device=x.device) if input_bf16
                else _as_bytes(descale_x).view(tokens, hidden // MX_GROUP))
    launch = _compile_functional(binding, input_bf16)
    launch(padded_x, padded_dsx, _as_bytes(wqa), _as_bytes(descale_wqa), packed_wqb, _as_bytes(descale_wqb),
           _as_bytes(wkv), _as_bytes(descale_wkv), norm_weight_qr.view(1, rank), norm_weight_kv.view(1, head), sin,
           cos, cache_index.view(tokens, 1), kv_cache.view(-1, kv_row_bytes(head)), q.view(pad_rows, heads * head),
           qr_fp8, dqr.view(pad_rows, tiling.qr_groups), dqr, ws_qa, ws_kv, norm_eps, qr,
           x if input_bf16 else _as_bytes(x), live_dsx, rope_sin, rope_cos, _launch_blocks(x.device))
    return q[:tokens], qr[:tokens], qr_fp8[:tokens], dqr[:tokens]


def _quantize_mxfp8_x(x):
    """通用 eager 路径将 BF16 输入按每 32 个元素一组量化为 MXFP8。

    每组的共享指数为 ceil(log2(max(amax, 1e-4) / 448))，限制在 [-127, 127]。
    E8M0 编码为指数加 127，因此全零组的指数为 -22，编码字节为 105。
    """
    tokens, hidden = x.shape
    if hidden % MX_PAIR_WIDTH:
        raise ValueError("x feature width must be a multiple of 64")
    grouped = x.float().reshape(tokens, hidden // MX_GROUP, MX_GROUP)
    amax = grouped.abs().amax(dim=-1)
    # 每组的 scale 取不小于 max(amax, 1e-4) / 448 的最小 2 的幂。
    floored = torch.clamp_min(amax, 1e-4)
    s0 = floored * (1.0 / E4M3_MAX)
    bits = s0.view(torch.int32)
    exponent = ((bits + 0x007FFFFF) >> 23) - FP32_EXP_BIAS
    exponent = exponent.clamp(-E8M0_BIAS, 127)
    scale = torch.pow(torch.tensor(2.0, dtype=torch.float32, device=x.device), exponent.to(torch.float32))
    payload = ((grouped / scale[..., None]).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn))
    encoded = (exponent + E8M0_BIAS).to(torch.uint8)
    return (payload.reshape(tokens, hidden),
            encoded.view(tokens, hidden // MX_PAIR_WIDTH, MX_PAIR).view(torch.float8_e8m0fnu))


def _prepare_bound_inputs(x, wqa, wqb, wkv, descale_x, descale_wqa, descale_wqb, descale_wkv, norm_weight_qr,
                          norm_weight_kv, rope_sin, rope_cos, cache_index, kv_cache, *, norm_eps=1e-6, qb_operand=None):
    prepared = _prepare_weights(wqa, wqb, wkv, descale_wqa, descale_wqb, descale_wkv, norm_weight_qr,
                                norm_weight_kv, token_count=x.shape[0], rope_width=rope_sin.shape[1],
                                qb_operand=qb_operand)
    inputs = dict(x=x, descale_x=descale_x, rope_sin=rope_sin, rope_cos=rope_cos, cache_index=cache_index,
                  kv_cache=kv_cache, norm_eps=norm_eps)
    return _BoundPreparedAttnPrologue(prepared, inputs)


class _BoundPreparedAttnPrologue:
    def __init__(self, prepared, inputs):
        self._prepared = prepared
        self._inputs = inputs
        self.plan = prepared.plan
        self.workspace_bytes = prepared.workspace_bytes

    def run(self):
        return self._prepared.run(**self._inputs)

    def update_inputs(self, **inputs):
        self._inputs.update(inputs)


def prepare_attn_prologue(*args, norm_eps=1e-6, qb_operand=None, **kwargs):
    """Bind static weights with token_count/rope_width, or bind all inputs for a zero-argument run()."""
    _validate_norm_eps(norm_eps)
    if len(args) > 8 or any(name in kwargs for name in
                            ("x", "descale_x", "rope_sin", "rope_cos", "cache_index", "kv_cache")):
        return _prepare_bound_inputs(*args, norm_eps=norm_eps, qb_operand=qb_operand, **kwargs)
    if norm_eps != 1e-6:
        raise TypeError("For weight-only preparation, pass norm_eps to PreparedAttnPrologue.run")
    return _prepare_weights(*args, qb_operand=qb_operand, **kwargs)


if not hasattr(torch.ops.cannbotdsl, "attn_prologue"):
    _torch_op = torch.library.custom_op("cannbotdsl::attn_prologue", _attn_prologue,
                                        mutates_args=("kv_cache",), device_types="npu")
    _torch_op.register_fake(_attn_prologue_fake)
