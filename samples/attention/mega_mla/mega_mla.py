# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


# fmt: off

"""Public mega_mla API, runtime launchers and Native AOT export."""

from __future__ import annotations

import json
import os
import threading
from dataclasses import dataclass
from functools import cache
from numbers import Integral

import cannbotdsl as cbd

from .impl.attention_geometry import (COMPRESSED_DECODE_STRATEGIES, choose_compressed_cache_decode_strategy,
                                      validate_attention_geometry, validate_query_heads)
from .impl.attention_inputs import available_aic_count, prepare_attention_arguments
from .impl.attention_sequence_inputs import AttentionSequenceConfig, AttentionSequenceMetadata
from .impl.attention_workspace import AttentionWorkspaceLayout


# Positions in the shared 27-tensor ABI. Sequence arguments are appended after these slots.
_HIDDEN_STATES_ARG = 0
_WINDOW_CACHE_ARG = 9
_COMPRESSED_CACHE_ARG = 10
_WINDOW_INDICES_ARG = 11
_COMPRESSED_INDICES_ARG = 12
_ATTN_SINK_ARG = 13
_CACHE_ARGS = (_WINDOW_CACHE_ARG, _COMPRESSED_CACHE_ARG)
_NZ_WEIGHT_ARGS = (3, 4, 5)


@dataclass(frozen=True)
class _LaunchConfig:
    grid: int
    win_len: int
    strategy: str
    mode: str = "attn"
    rope_dim: int = 64
    gather_batch: int = 32
    win_length_stride: int = 0
    cmp_length_stride: int = 0
    cache_batch_stride: int = 0
    sequence: AttentionSequenceConfig | None = None


@cache
def _torch_dtype_names():
    # Keep the package and Native exporter importable without loading PyTorch.
    import torch

    return {torch.bfloat16: "bfloat16", torch.float32: "float32", torch.float8_e4m3fn: "float8_e4m3fn",
            torch.float8_e8m0fnu: "float8_e8m0", torch.uint8: "uint8", torch.int32: "int32",
            torch.int8: "int8", torch.uint32: "uint32", torch.uint64: "uint64"}


def _runtime_contracts(args):
    """Build the immutable cache key in one pass, including physical strides only for paged caches."""
    dtype_names = _torch_dtype_names()
    return tuple((tuple(t.shape), dtype_names[t.dtype], tuple(t.stride()) if i in _CACHE_ARGS else None)
                 for i, t in enumerate(args))


def _compile_launch(config, contracts):
    """Compile on a fresh DSL receiver. The key contains only immutable geometry, layouts and sequence flags."""
    from .impl.attention_sequence_filter import AttentionSequenceFilter
    from .impl.mega_mla_kernel import MegaMlaKernel, MegaMlaLaunch

    tokens = contracts[_HIDDEN_STATES_ARG][0][0]
    heads = contracts[_ATTN_SINK_ARG][0][1]
    page_size = contracts[_WINDOW_CACHE_ARG][0][1]
    compressed_pages, compressed_page_size = contracts[_COMPRESSED_CACHE_ARG][0][:2]
    k = config.win_len + contracts[_COMPRESSED_INDICES_ARG][0][1]
    layout = AttentionWorkspaceLayout(tokens, heads, k, compressed_pages, page_size, config.strategy,
                                      filter_indices=config.sequence is not None, win_len=config.win_len,
                                      compressed_page_size=compressed_page_size)
    kernel = MegaMlaKernel(k, page_size, config.win_len, mode=config.mode, rope_dim=config.rope_dim, tokens=tokens,
                           gather_batch=config.gather_batch, grid=config.grid,
                           win_length_stride=config.win_length_stride,
                           cmp_length_stride=config.cmp_length_stride, heads=heads, cmp_decode_strategy=config.strategy,
                           cache_batch_stride=config.cache_batch_stride, workspace_layout=layout,
                           compressed_page_size=compressed_page_size)
    launch = MegaMlaLaunch(kernel, config.grid)
    if config.sequence is None:
        entry = launch._launch_mega_mla
    else:
        kernel.sequence_filter = AttentionSequenceFilter(config.sequence, page_size, config.win_len, k - config.win_len,
                                                         compressed_page_size=compressed_page_size)
        entry = (launch._launch_mega_mla_with_metadata if config.sequence.extended_abi
                 else launch._launch_mega_mla_with_seqlens)
    specs = [cbd.TensorSpec(shape, getattr(cbd.dtypes, dtype), stride=stride,
                            storage_format="nz" if i in _NZ_WEIGHT_ARGS else "nd")
             for i, (shape, dtype, stride) in enumerate(contracts)]
    return cbd.compile(entry, *specs)


_FUNCTION_STATE = threading.local()


def _function_context(hidden_states, grid):
    import torch

    if hidden_states.device.type != "npu":
        raise ValueError("mega_mla requires NPU tensors")
    stream = torch.npu.current_stream(hidden_states.device)
    if grid is None:
        grid = available_aic_count(hidden_states.device)
    return hidden_states.device, stream, grid


def _function_tensor_schema(tensors):
    return tuple(
        None if value is None else (tuple(value.shape), value.dtype, tuple(value.stride())) for value in tensors)


def _native_profiles():
    """Enumerate finite profiles; unlisted runtime schemas retain normal JIT."""
    defaults = dict(tokens=8, heads=16, k=640, grid=32, page_size=128, compressed_page_size=128, win_len=128,
                    window_pages=4, compressed_pages=42, window_page_stride=None, compressed_page_stride=None,
                    cmp_decode_strategy="auto", batches=0, window_table_pages=None, compressed_table_pages=None)
    entries = [
        dict(heads=heads, grid=grid, k=k, batches=batches)
        for heads in (8, 16, 64)
        for grid in (28, 32)
        for k in (640, 2176)
        for batches in (0, 8)
    ]
    path = os.environ.get("CANNBOTDSL_DS41_PROFILES")
    if path:
        with open(path, encoding="utf-8") as stream:
            entries = json.load(stream).get("mega_mla", entries)
    if not isinstance(entries, list) or not entries:
        raise ValueError("mega_mla profiles must be a nonempty list")
    profiles = []
    for entry in entries:
        if not isinstance(entry, dict) or set(entry) - set(defaults):
            raise ValueError("Unknown or invalid mega_mla export profile fields")
        profile = dict(defaults, **entry)
        for name in ("tokens", "heads", "k", "grid", "page_size", "compressed_page_size", "win_len", "window_pages",
                     "compressed_pages",):
            value = profile[name]
            if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
                raise ValueError(f"mega_mla {name} must be a positive integer")
        validate_query_heads(profile["heads"])
        validate_attention_geometry(k=profile["k"], page_size=profile["page_size"], win_len=profile["win_len"],
                                    grid=profile["grid"], tokens=profile["tokens"])
        batches = profile["batches"]
        if isinstance(batches, bool) or not isinstance(batches, Integral) or batches < 0:
            raise ValueError("mega_mla batches must be a nonnegative integer")
        for name, fallback, minimum in (("window_page_stride", profile["page_size"] * 544, profile["page_size"] * 544),
                                        ("compressed_page_stride", profile["compressed_page_size"] * 320,
                                        profile["compressed_page_size"] * 320,),
                                        ("window_table_pages", profile["window_pages"], 1),
                                        ("compressed_table_pages", profile["compressed_pages"], 1),):
            value = profile[name]
            value = fallback if value is None else value
            if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
                raise ValueError(f"Invalid mega_mla {name}")
            profile[name] = value
        profile["cmp_decode_strategy"] = choose_compressed_cache_decode_strategy(profile["tokens"],
                profile["compressed_pages"] * profile["compressed_page_size"], profile["k"] - profile["win_len"],
                profile["cmp_decode_strategy"], heads=profile["heads"], grid=profile["grid"],
                page_size=profile["compressed_page_size"], win_len=profile["win_len"], has_lengths=bool(batches))
        profiles.append(profile)
    return profiles


def _native_contract(profile):
    """Describe an offline specialization without allocating business tensors or an NPU workspace."""
    t, h, k = profile["tokens"], profile["heads"], profile["k"]
    ps, cps, kw = (profile["page_size"], profile["compressed_page_size"], profile["win_len"])
    nw, nc, batch = (profile["window_pages"], profile["compressed_pages"], profile["batches"])
    strategy = profile["cmp_decode_strategy"]
    layout = AttentionWorkspaceLayout(
        t, h, k, nc, ps, strategy, filter_indices=bool(batch), win_len=kw, compressed_page_size=cps)
    win_indices = ((t, kw), "int32", None)
    cmp_indices = ((t, k - kw), "int32", None)
    win_table = ((batch, profile["window_table_pages"]), "int32", None) if batch else win_indices
    cmp_table = ((batch, profile["compressed_table_pages"]), "int32", None) if batch else cmp_indices
    # Absent tables and TopK lengths reuse the corresponding index tensor in the runtime ABI.
    tensors = (
        ((t, 5120), "bfloat16", None), ((1, 1280), "float32", None), ((1, 512), "float32", None),
        ((1280, 5120), "float8_e4m3fn", None), ((512, 5120), "float8_e4m3fn", None),
        ((h * 512, 1280), "float8_e4m3fn", None), ((1280, 80, 2), "float8_e8m0", None),
        ((512, 80, 2), "float8_e8m0", None), ((h * 512, 20, 2), "float8_e8m0", None),
        ((nw, ps, 1, 544), "uint8", (profile["window_page_stride"], 544, 544, 1)),
        ((nc, cps, 1, 320), "uint8", (profile["compressed_page_stride"], 320, 320, 1)),
        win_indices, cmp_indices, ((1, h), "float32", None), ((t, 32), "float32", None), ((t, 32), "float32", None),
        ((t,), "int32", None), win_table, cmp_table, win_indices, cmp_indices, ((t, h, 512), "bfloat16", None),
        ((layout.nbytes // 4,), "float32", None), ((layout.nbytes // 2,), "bfloat16", None),
        ((layout.nbytes,), "float8_e4m3fn", None), ((layout.nbytes,), "float8_e8m0", None),
        ((layout.nbytes // 4,), "int32", None))
    sequence = None
    if batch:
        sequence = AttentionSequenceConfig(tokens=t, batches=batch, has_cu_q=True, has_used_q=True, has_used_win=True,
                                           has_used_cmp=True, paged=True, win_topk_per_query=False,
                                           cmp_topk_per_query=False, has_win_topk=False, has_cmp_topk=False)
        tensors += tuple(((size,), "int32", None) for size in (batch + 1, batch, batch, batch))
    config = _LaunchConfig(grid=profile["grid"], win_len=kw, strategy=strategy, sequence=sequence)
    return config, tensors


@cbd.aot.export("mega_mla")
def export_mega_mla():
    """Compile and close each distinct launch contract once within the offline export."""
    contracts = dict.fromkeys(_native_contract(profile) for profile in _native_profiles())
    for config, tensors in contracts:
        _compile_launch(config, tensors).close()


class MegaMlaOp:
    MODEL_ATTENTION_K = 2176  # 128 window + 2048 compressed, model default

    def __init__(self, k=None, page_size=128, win_len=128, grid=32, mode="attn", rope_dim=64, tokens=None,
                 gather_batch=32, *, heads=16, cmp_decode_strategy="auto"):
        self.heads = validate_query_heads(heads)
        validate_attention_geometry(k=k, page_size=page_size, win_len=win_len, grid=grid, tokens=tokens)
        self.expected_k = k
        self.page_size = page_size
        self.win_len = win_len
        self.grid = grid
        self.mode = mode
        self.rope_dim = rope_dim
        self.tokens = tokens
        self.gather_batch = gather_batch
        if cmp_decode_strategy not in COMPRESSED_DECODE_STRATEGIES:
            raise ValueError("cmp_decode_strategy must be auto, predecode or indexed")
        self.cmp_decode_strategy = cmp_decode_strategy
        self.selected_cmp_decode_strategy = None
        self._workspace_key = None
        self._workspace = None
        self._workspace_storage = None
        self._workspace_layout = None
        self._sequence_config = None
        self._compile_cached = None

    def run(self, hidden_states, query_norm_weight, kv_norm_weight, query_down_proj_weight, kv_proj_weight,
            query_up_proj_weight, query_down_proj_scale, kv_proj_scale, query_up_proj_scale, k_cache, extra_k_cache,
            indices_in_kvcache, extra_indices_in_kvcache, attn_sink, rope_cos, rope_sin, window_cache_slots, *,
            out=None, topk_length=None, extra_topk_length=None, block_table=None, extra_block_table=None,
            cu_seqlens_qo=None, seqused_q=None, cache_seqlens=None, extra_cache_seqlens=None, sequence_metadata=None,
            return_sequence_metadata=False):
        """Return BF16 attention [T,heads,512], updating k_cache in place.

        return_sequence_metadata=True also returns an independent device
        snapshot. Later layers pass sequence_metadata instead of cu/used_q;
        KV lengths, indices, tables and slots remain layer-specific.
        rope_cos/rope_sin contain 32 independent FP32 coefficients for 64 RoPE features.
        Paired block tables [B,pages] select logical indices. cu_seqlens_qo
        optionally partitions packed T into unequal query spans; otherwise
        T=B*S and token t uses row t//S. seqused_q limits each span's active
        prefix; cache_seqlens/extra_cache_seqlens limit request-local cache indices.
        TopK lengths limit index columns independently of those KV lengths.
        Without tables indices remain physical (cache lengths are then rejected).
        window_cache_slots always contains physical window-cache write locations.
        Workspace storage is reused; an instance must not run concurrently on
        different streams. Warm up before graph capture or device profiling.
        """
        if hidden_states.device.type != "npu":
            raise ValueError("public run requires NPU tensors")
        args, result = prepare_attention_arguments(self, hidden_states, query_norm_weight, kv_norm_weight,
                                                   query_down_proj_weight, kv_proj_weight, query_up_proj_weight,
                                                   query_down_proj_scale, kv_proj_scale, query_up_proj_scale, k_cache,
                                                   extra_k_cache, indices_in_kvcache, extra_indices_in_kvcache,
                                                   attn_sink, rope_cos, rope_sin, window_cache_slots, out=out,
                                                   topk_length=topk_length, extra_topk_length=extra_topk_length,
                                                   block_table=block_table, extra_block_table=extra_block_table,
                                                   cu_seqlens_qo=cu_seqlens_qo, seqused_q=seqused_q,
                                                   cache_seqlens=cache_seqlens, extra_cache_seqlens=extra_cache_seqlens,
                                                   sequence_metadata=sequence_metadata,
                                                   return_sequence_metadata=return_sequence_metadata)
        self._compile_and_run(*args, topk_length=topk_length, extra_topk_length=extra_topk_length,
                              sequence_config=self._sequence_config, cache_batch_stride=(0
                              if block_table is None or self._sequence_config is not None
                              else int(hidden_states.shape[0]) // int(block_table.shape[0])))
        if return_sequence_metadata:
            return result, self._sequence_metadata_result
        return result

    def _compile_and_run(
        self, *args, topk_length=None, extra_topk_length=None, cache_batch_stride=0, sequence_config=None):
        """Specialize K/T from separate window/compressed index tensors.

        ``k`` is optional (a common model configuration is 2176); a supplied value is
        checked against the sum of runtime index widths rather than silently used.
        A fresh kernel object also avoids carrying JIT SSA state across calls.
        Optional int32 NPU lengths have shape [B]. With T=B*S, consecutive
        S queries share one length, matching FlashMLA decode's batch contract.
        Each absent length defaults to that route's index capacity.
        """
        expected_args = 27 if sequence_config is None else 32 if sequence_config.extended_abi else 31
        if len(args) != expected_args:
            raise ValueError(f"expected {expected_args} tensors (business, output, workspace), got {len(args)}")
        hidden_states = args[_HIDDEN_STATES_ARG]
        window_indices, compressed_indices = args[_WINDOW_INDICES_ARG], args[_COMPRESSED_INDICES_ARG]
        if len(window_indices.shape) != 2 or len(compressed_indices.shape) != 2:
            raise ValueError("indices_in_kvcache and extra_indices_in_kvcache must have shape [T, K_route]")
        if int(window_indices.shape[-1]) != self.win_len:
            raise ValueError(f"indices_in_kvcache width must equal win_len={self.win_len}")
        runtime_k = int(window_indices.shape[-1]) + int(compressed_indices.shape[-1])
        runtime_t = int(hidden_states.shape[0])
        if int(window_indices.shape[0]) < runtime_t or int(compressed_indices.shape[0]) < runtime_t:
            raise ValueError("both index tensors must cover input T")
        if self.expected_k is not None and runtime_k != self.expected_k:
            raise ValueError(f"index K={runtime_k}, configured K={self.expected_k}")
        if self.tokens is not None and runtime_t != self.tokens:
            raise ValueError(f"input T={runtime_t}, configured T={self.tokens}")
        if runtime_k <= self.win_len or runtime_k % 128:
            raise ValueError("K must exceed window length and be divisible by 128")
        import torch

        strides = []
        for name, length in (("topk_length", topk_length), ("extra_topk_length", extra_topk_length)):
            if sequence_config is not None or length is None:
                strides.append(0)
            else:
                if (length.dtype != torch.int32 or length.ndim != 1 or length.shape[0] <= 0
                    or runtime_t % length.shape[0] or not length.is_contiguous()
                    or length.device != hidden_states.device):
                    raise ValueError(f"{name} must be contiguous int32 [B] on the input device, with T divisible by B")
                strides.append(runtime_t // int(length.shape[0]))
        if (sequence_config is None and topk_length is not None and extra_topk_length is not None
            and topk_length.shape != extra_topk_length.shape):
            raise ValueError("topk_length and extra_topk_length must use the same B")
        config = _LaunchConfig(grid=self.grid, win_len=self.win_len, strategy=self.selected_cmp_decode_strategy,
                               mode=self.mode, rope_dim=self.rope_dim, gather_batch=self.gather_batch,
                               win_length_stride=strides[0], cmp_length_stride=strides[1],
                               cache_batch_stride=cache_batch_stride, sequence=sequence_config)
        if self._compile_cached is None:
            self._compile_cached = cache(_compile_launch)
        program = self._compile_cached(config, _runtime_contracts(args))
        return program(*args)


# Compatibility alias for existing four-operator wheel callers.
MegaL4CubeOp = MegaMlaOp


def clear_caches():
    """Release this thread's function launchers after their streams finish.

    Dispose captured graphs using these launchers before clearing the cache.
    """
    launchers = getattr(_FUNCTION_STATE, "launchers", None)
    if launchers:
        streams = {key[:2]: stream for key, (stream, _) in launchers.items()}
        for stream in streams.values():
            stream.synchronize()
        launchers.clear()
    programs = getattr(_FUNCTION_STATE, "programs", None)
    if programs is not None:
        for compile_cached in programs.values():
            compile_cached.cache_clear()
        programs.clear()


def mega_mla(hidden_states, query_norm_weight, kv_norm_weight, query_down_proj_weight, kv_proj_weight,
             query_up_proj_weight, query_down_proj_scale, kv_proj_scale, query_up_proj_scale, k_cache, extra_k_cache,
             indices_in_kvcache, extra_indices_in_kvcache, attn_sink, rope_cos, rope_sin, window_cache_slots, *,
             out=None, topk_length=None, extra_topk_length=None, block_table=None, extra_block_table=None,
             cu_seqlens_qo=None, seqused_q=None, cache_seqlens=None, extra_cache_seqlens=None, sequence_metadata=None,
             return_sequence_metadata=False, grid=None, cmp_decode_strategy="auto"):
    """Return BF16 [T,H,512] attention and update the window cache in place.

    Infer H, page size and index widths from the input tensors. An omitted grid
    uses the current stream's AIC/AIV pairing limit. Other input/metadata contracts match
    MegaMlaOp.run. Private workspaces and compiled launchers are
    cached per thread/device/stream and tensor schema; values and addresses are
    read anew on every call. Each call without out returns independent storage.
    Warm up fixed schemas before graph capture or device profiling.
    """
    import torch

    inputs = (hidden_states, query_norm_weight, kv_norm_weight, query_down_proj_weight, kv_proj_weight,
              query_up_proj_weight, query_down_proj_scale, kv_proj_scale, query_up_proj_scale, k_cache, extra_k_cache,
              indices_in_kvcache, extra_indices_in_kvcache, attn_sink, rope_cos, rope_sin, window_cache_slots,)
    if any(not isinstance(value, torch.Tensor) for value in inputs):
        raise ValueError("all business inputs must be torch tensors")
    for name, value, rank in (("hidden_states", hidden_states, 2), ("k_cache", k_cache, 4),
                              ("extra_k_cache", extra_k_cache, 4), ("indices_in_kvcache", indices_in_kvcache, 2),
                              ("extra_indices_in_kvcache", extra_indices_in_kvcache, 2), ("attn_sink", attn_sink, 2),):
        if value.ndim != rank:
            raise ValueError(f"{name} must have rank {rank}")
    heads = validate_query_heads(int(attn_sink.shape[1]))
    if cmp_decode_strategy not in COMPRESSED_DECODE_STRATEGIES:
        raise ValueError("cmp_decode_strategy must be auto, predecode or indexed")
    if not isinstance(return_sequence_metadata, bool):
        raise ValueError("return_sequence_metadata must be bool")
    if sequence_metadata is not None and not isinstance(sequence_metadata, AttentionSequenceMetadata):
        raise ValueError("sequence_metadata must be an AttentionSequenceMetadata result")
    options = dict(out=out, topk_length=topk_length, extra_topk_length=extra_topk_length, block_table=block_table,
                   extra_block_table=extra_block_table, cu_seqlens_qo=cu_seqlens_qo, seqused_q=seqused_q,
                   cache_seqlens=cache_seqlens, extra_cache_seqlens=extra_cache_seqlens)
    for name, value in options.items():
        if value is not None and not isinstance(value, torch.Tensor):
            raise ValueError(f"{name} must be a torch tensor or None")
    device, stream, grid = _function_context(hidden_states, grid)
    page_size, win_len = int(k_cache.shape[1]), int(indices_in_kvcache.shape[1])
    validate_attention_geometry(k=win_len + int(extra_indices_in_kvcache.shape[1]), page_size=page_size,
                                win_len=win_len, grid=grid, tokens=int(hidden_states.shape[0]))
    key = (device, int(stream.npu_stream), grid, cmp_decode_strategy, return_sequence_metadata,
           None if sequence_metadata is None else (sequence_metadata.tokens, sequence_metadata.batches),
           _function_tensor_schema((*inputs, *options.values())),)
    launchers = getattr(_FUNCTION_STATE, "launchers", None)
    if launchers is None:
        launchers = _FUNCTION_STATE.launchers = {}
    cached = launchers.get(key)
    launcher = (cached[1] if cached is not None else MegaMlaOp(
                page_size=page_size, win_len=win_len, grid=grid, heads=heads, cmp_decode_strategy=cmp_decode_strategy))
    if cached is None:
        programs = getattr(_FUNCTION_STATE, "programs", None)
        if programs is None:
            programs = _FUNCTION_STATE.programs = {}
        # Programs bind runtime tensor arguments; only workspace storage is
        # stream-local. A warmed specialization can also launch during capture
        # on another stream without compiling inside the capture region.
        if device not in programs:
            programs[device] = cache(_compile_launch)
        launcher._compile_cached = programs[device]
    with torch.npu.device(device):
        result = launcher.run(*inputs, **options, sequence_metadata=sequence_metadata,
                              return_sequence_metadata=return_sequence_metadata)
    if cached is None:
        # Keep the stream alive with its private workspace and compiled programs.
        launchers[key] = (stream, launcher)
    return result
