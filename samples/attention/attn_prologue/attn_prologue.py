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
from functools import cache

import cannbotdsl as cbd
import torch
import torch_npu

from .impl.attn_prologue_kernel import run as _run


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


def _pack_b_weight_panels(weight, binding):
    """把已校验的完整 NZ 权重按原始字节重排为 kernel 的 QB 面板。"""
    nz_shape, panel_shape = binding.qb_panel_views(*weight.shape)
    nbytes = weight.numel() * weight.element_size()
    host_bytes = torch.empty(nbytes, dtype=torch.int8)
    copy = ctypes.CDLL("libascendcl.so").aclrtMemcpy
    copy.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    copy.restype = ctypes.c_int
    with torch.npu.device(weight.device):
        torch.npu.synchronize(weight.device)
        status = copy(host_bytes.data_ptr(), nbytes, weight.data_ptr(), nbytes, ACL_MEMCPY_DEVICE_TO_HOST)
        if status:
            raise RuntimeError(f"Weight D2H copy failed: {status}")
    packed = host_bytes.view(nz_shape).permute(2, 0, 1, 3, 4, 5).contiguous()
    return packed.view(panel_shape).to(weight.device)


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
    return torch_npu.npu_format_cast(weight, FRACTAL_NZ)


def _require_nz(name: str, weight: torch.Tensor) -> torch.Tensor:
    fmt = torch_npu.get_npu_format(weight)
    if fmt != FRACTAL_NZ:
        raise ValueError(f"Weight {name} must use FRACTAL_NZ, got format={fmt}; "
                         f"convert it once with torch_npu.npu_format_cast({name}, {FRACTAL_NZ}) during weight loading")
    return weight


def prepare_attn_prologue(wqa, wqb, wkv, descale_wqa, descale_wqb, descale_wkv, norm_weight_qr, norm_weight_kv, *,
                          token_count: int, rope_width: int):
    """绑定权重和执行规格。动态模板接受 1 到模板上界的 T，静态模板接受指定的 T。"""
    for name, size in (("token_count", token_count), ("rope_width", rope_width)):
        if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
            raise ValueError(f"{name} must be a positive integer")
    weights = dict(wqa=wqa, wqb=wqb, wkv=wkv, descale_wqa=descale_wqa, descale_wqb=descale_wqb, descale_wkv=descale_wkv,
                   norm_weight_qr=norm_weight_qr, norm_weight_kv=norm_weight_kv)
    _validate_tensor_metadata(weights, "wqa")
    _validate_projection_weights(wqa, wqb, wkv)
    for name in ("wqa", "wqb", "wkv"):
        _validate_scale(name, weights[name], weights["descale_" + name])
    rank, hidden = wqa.shape
    head = wkv.shape[0]
    _validate_norm_inputs(norm_weight_qr, norm_weight_kv, rank, head)
    _validate_rope_width(rope_width, head)
    _validate_storage_layouts(weights)

    bucket = bisect_left(_TOKEN_RANGE_UPPERS, token_count)
    upper = _TOKEN_RANGE_UPPERS[bucket] if bucket < len(_TOKEN_RANGE_UPPERS) else None
    geometry = (token_count, hidden, rank, wqb.shape[0] // head, head, rope_width)
    whole_qb = wqb.storage_offset() == 0 and wqb.untyped_storage().nbytes() == wqb.numel() * wqb.element_size()
    binding = _run((geometry, whole_qb, upper))
    operands = dict(wqa=_as_bytes(wqa),
                    wqb=_pack_b_weight_panels(wqb, binding) if binding.plan.l1_reuse else _as_bytes(wqb),
                    wkv=_as_bytes(wkv), dswqa=_as_bytes(descale_wqa), dswqb=_as_bytes(descale_wqb),
                    dswkv=_as_bytes(descale_wkv), gamma_qr=norm_weight_qr.reshape(1, rank),
                    gamma_kv=norm_weight_kv.reshape(1, head))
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
        """执行本次输入，原地更新本次 kv_cache，返回 (q, qr, descale_qr)。"""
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
        return q[:tokens].view(tokens, plan.head_count, plan.head_size), qr_bf16[:tokens], dqr[:tokens]


def _validate_norm_eps(norm_eps):
    """第 1 层：先检查host 标量，再访问设备张量元数据。"""
    if isinstance(norm_eps, bool) or not isinstance(norm_eps, numbers.Real):
        raise TypeError("Parameter norm_eps must be a host real scalar")
    if not math.isfinite(norm_eps) or norm_eps <= 0:
        raise ValueError("Parameter norm_eps must be finite and positive")


def _validate_tensor_metadata(tensors, reference):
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


def _validate_projection_weights(wqa, wqb, wkv):
    """第 3a 层：检查 payload 元数据及三个投影的关联轴。"""
    for name, tensor in (("wqa", wqa), ("wqb", wqb), ("wkv", wkv)):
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
    if wqb.shape[1] != rank_size:
        raise ValueError("Weight wqb must reduce over the QA rank axis")
    if wqb.shape[0] % head_size:
        raise ValueError("Weight wqb output width must be divisible by head_size")
    head_count = wqb.shape[0] // head_size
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
    finally:
        compile_cached.cache_clear()


@torch.library.custom_op("cannbotdsl::attn_prologue", mutates_args=("kv_cache",), device_types="npu")
def _attn_prologue(x: torch.Tensor, wqa: torch.Tensor, wqb: torch.Tensor, wkv: torch.Tensor, descale_x: torch.Tensor,
                   descale_wqa: torch.Tensor, descale_wqb: torch.Tensor, descale_wkv: torch.Tensor,
                   norm_weight_qr: torch.Tensor, norm_weight_kv: torch.Tensor, rope_sin: torch.Tensor,
                   rope_cos: torch.Tensor, cache_index: torch.Tensor, kv_cache: torch.Tensor, norm_eps: float = 1e-6
                   ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if x.ndim != 2 or rope_sin.ndim != 2:
        raise ValueError("x and rope_sin must be matrices")
    prepared = prepare_attn_prologue(wqa, wqb, wkv, descale_wqa, descale_wqb, descale_wkv, norm_weight_qr,
                                     norm_weight_kv, token_count=x.shape[0], rope_width=rope_sin.shape[1])
    return prepared.run(x, descale_x, rope_sin, rope_cos, cache_index, kv_cache, norm_eps=norm_eps)


@_attn_prologue.register_fake
def _attn_prologue_fake(x, wqa, wqb, wkv, descale_x, descale_wqa, descale_wqb, descale_wkv, norm_weight_qr,
                        norm_weight_kv, rope_sin, rope_cos, cache_index, kv_cache, norm_eps=1e-6):
    token_count = x.shape[0]
    rank_size = wqa.shape[0]
    head_size = wkv.shape[0]
    head_count = wqb.shape[0] // head_size
    return (x.new_empty((token_count, head_count, head_size), dtype=torch.bfloat16),
            x.new_empty((token_count, rank_size), dtype=torch.bfloat16),
            x.new_empty((token_count, rank_size // MX_PAIR_WIDTH, MX_PAIR), dtype=torch.int8),)


def attn_prologue(x: torch.Tensor, wqa: torch.Tensor, wqb: torch.Tensor, wkv: torch.Tensor, descale_x: torch.Tensor,
                  descale_wqa: torch.Tensor, descale_wqb: torch.Tensor, descale_wkv: torch.Tensor,
                  norm_weight_qr: torch.Tensor, norm_weight_kv: torch.Tensor, rope_sin: torch.Tensor,
                  rope_cos: torch.Tensor, cache_index: torch.Tensor, kv_cache: torch.Tensor, *, norm_eps: float = 1e-6
                  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """执行 MXFP8 prologue，原地更新 kv_cache，并返回 q、qr、descale_qr。"""
    return _attn_prologue(x, wqa, wqb, wkv, descale_x, descale_wqa, descale_wqb, descale_wkv, norm_weight_qr,
                          norm_weight_kv, rope_sin, rope_cos, cache_index, kv_cache, norm_eps=norm_eps)
