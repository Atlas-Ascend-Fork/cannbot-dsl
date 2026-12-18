# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# fmt: off

"""Continuous mixed-quantized KV attention including the local output projection."""

__all__ = [
    "MegaMlaContinuousOp",
    "MegaMlaContinuousWorkspace",
    "clear_caches",
    "get_workspace_size_continuous",
    "mega_mla_continuous",
]

from contextvars import copy_context
from dataclasses import replace
from math import prod
from numbers import Integral
import threading
from typing import Optional

import torch

if __package__:
    from .attention_sequence_inputs import (
        validate_continuous_attention_sequences,
        allocate_sequence_metadata,
    )
    from .attention_workspace import AttentionWorkspaceLayout
    from .attention_geometry import (
        validate_aic_grid,
        validate_query_heads,
        validate_cache_layout,
    )
    from .attention_inputs import available_aic_count, _validate_nz_weight
else:
    from attention_sequence_inputs import (
        validate_continuous_attention_sequences,
        allocate_sequence_metadata,
    )
    from attention_workspace import AttentionWorkspaceLayout
    from attention_geometry import (
        validate_aic_grid,
        validate_query_heads,
        validate_cache_layout,
    )
    from attention_inputs import available_aic_count, _validate_nz_weight


class MegaMlaContinuousWorkspace(AttentionWorkspaceLayout):
    """Reuse consumed Qfull for quantized outputs while attention still reads QB."""

    def __init__(self, tokens, heads):
        if isinstance(tokens, bool) or not isinstance(tokens, Integral) or tokens <= 0:
            raise ValueError("tokens must be a positive integer")
        heads = validate_query_heads(heads)
        self.tokens, self.heads = int(tokens), int(heads)
        tokens = self.tokens
        self.m_pad = (tokens + 15) // 16 * 16
        self.regions = []
        cursor = 0

        def add(name, shape, dtype, width, *, offset=None):
            nonlocal cursor
            begin = self._align(cursor) if offset is None else offset
            size = prod(shape) * width
            self.regions.append((name, shape, dtype, begin, size))
            cursor = max(cursor, begin + size)
            return begin

        # The output-projection arena can be wider than a small Query tile.
        groups = heads // 8
        epi_specs = (
            ("aq", (groups * self.m_pad, 4096)),
            ("asc", (groups * self.m_pad, 128)),
            ("yq", (self.m_pad, groups * 1024)),
            ("ysc", (self.m_pad, groups * 32)),
        )
        add("qb", (tokens, heads, 512), "bfloat16", 2)
        arena = add("qfull", (tokens, heads * 512), "bfloat16", 2)
        epi_cursor = arena
        for name, shape in epi_specs:
            epi_cursor = self._align(epi_cursor)
            add(name, shape, "uint8", 1, offset=epi_cursor)
            epi_cursor += prod(shape)
        add("kv", (tokens, 512), "float32", 4, offset=arena)
        early = self._align(arena + tokens * 512 * 4)
        add("x8", (tokens, 5120), "float8_e4m3fn", 1, offset=early)
        early = self._align(early + tokens * 5120)
        add("sx", (tokens, 80, 2), "float8_e8m0", 1, offset=early)
        early = self._align(early + tokens * 160)
        add("safe_slots", (tokens,), "int32", 4, offset=early)
        add("qr", (tokens, 1280), "float32", 4)
        add("qn8", (tokens, 1280), "float8_e4m3fn", 1)
        add("sqn", (tokens, 20, 2), "float8_e8m0", 1)
        self.regions = tuple(self.regions)
        self.nbytes = self._align(cursor)
        self.live_regions = {
            "input_projection": ("qr", "kv", "x8", "sx", "safe_slots"),
            "normalization": ("qr", "kv", "safe_slots", "qn8", "sqn"),
            "resident_projection": ("kv", "safe_slots", "qn8", "sqn", "qb"),
            "query": ("qb", "qfull", "qr", "qn8", "sqn"),
            "attention": ("qb", "aq", "asc"),
            "output_projection": ("aq", "asc", "yq", "ysc"),
        }

    def arguments(self, storage):
        return (*super().arguments(storage), storage.view(torch.uint8))

    def bind(self, fp32, bf16, fp8, e8m0, int32, byte, tokens=None):
        roots = {
            "float32": (fp32, 4),
            "bfloat16": (bf16, 2),
            "float8_e4m3fn": (fp8, 1),
            "float8_e8m0": (e8m0, 1),
            "uint8": (byte, 1),
            "int32": (int32, 4),
        }
        regions = self.regions
        if tokens is not None:
            regions = _runtime_workspace_regions(tokens, self.heads, fp32.shape[0] * 4)
        return {
            name: roots[dtype][0][
                offset // roots[dtype][1]:(offset + size) // roots[dtype][1],
            ].view(shape)
            for name, shape, dtype, offset, size in regions
        }


def _runtime_workspace_regions(tokens, heads, nbytes):
    """Bind the existing allocation using runtime Query and padded row extents."""
    arena, groups = tokens * heads * 1024, heads // 8
    m_pad = (tokens + 15) // 16 * 16
    aq_size, asc_size = groups * m_pad * 4096, groups * m_pad * 128
    yq_size, ysc_size = m_pad * groups * 1024, m_pad * groups * 32
    early = (arena + tokens * 2048 + 511) // 512 * 512
    sx = (early + tokens * 5120 + 511) // 512 * 512
    slots = (sx + tokens * 160 + 511) // 512 * 512
    qr = nbytes - (tokens * 40 + 511) // 512 * 512 - tokens * 6400
    return (
        ("qb", (tokens, heads, 512), "bfloat16", 0, arena),
        ("qfull", (tokens, heads * 512), "bfloat16", arena, arena),
        ("aq", (groups * m_pad, 4096), "uint8", arena, aq_size),
        ("asc", (groups * m_pad, 128), "uint8", arena + aq_size, asc_size),
        ("yq", (m_pad, groups * 1024), "uint8", arena + aq_size + asc_size, yq_size),
        (
            "ysc",
            (m_pad, groups * 32),
            "uint8",
            arena + aq_size + asc_size + yq_size,
            ysc_size,
        ),
        ("kv", (tokens, 512), "float32", arena, tokens * 2048),
        ("x8", (tokens, 5120), "float8_e4m3fn", early, tokens * 5120),
        ("sx", (tokens, 80, 2), "float8_e8m0", sx, tokens * 160),
        ("safe_slots", (tokens,), "int32", slots, tokens * 4),
        ("qr", (tokens, 1280), "float32", qr, tokens * 5120),
        ("qn8", (tokens, 1280), "float8_e4m3fn", qr + tokens * 5120, tokens * 1280),
        ("sqn", (tokens, 20, 2), "float8_e8m0", qr + tokens * 6400, tokens * 40),
    )


def _continuous_compile_geometry(tokens, grid, dynamic_t):
    """Select the same bounded-T schedule for Native and source compilation."""
    if not dynamic_t or tokens <= 128:
        return tokens, grid
    return 16, 32


def _continuous_compile_contract(descriptors, config, dynamic_t):
    """Share the complete Native/JIT TensorSpec contract, including alias arguments."""
    import cannbotdsl as dsl

    if not dynamic_t:
        return config, [
            dsl.TensorSpec(*item[:2], stride=item[2], storage_format=item[3])
            for item in descriptors
        ]
    tokens = descriptors[0][0][0]
    t = tokens if tokens <= 128 else dsl.Dim("T", min=130, multiple_of=2)
    batch = dsl.Dim("B", min=1)
    pages = dsl.Dim("WindowPages", min=1)
    page_size = dsl.Dim("WindowPageSize", min=1)
    page_stride = dsl.Dim("WindowPageStride", min=1)
    has_cmp = descriptors[8][0][1] > 0
    cmp_slots = dsl.Dim("CmpSlots", min=1) if has_cmp else 0
    table_width = dsl.Dim("WindowTableWidth", min=1)
    words = dsl.Dim("WorkspaceWords", min=1)
    specs = []
    # Absent controls alias window_cache_slots[T]. Only enabled batch
    # inputs replace that leading dimension with B (or B+1 for cu_q).
    token_axes = {0, 1, 10, 11, 19, 20, 26, 27}
    batch_cmp = config.has_used_cmp and not config.cmp_topk_per_query
    # The compiler can only derive B+1 when another input binds B directly.
    binds_batch = batch_cmp or config.paged or config.has_used_q or config.has_used_win
    cu_size = batch + 1 if binds_batch else dsl.Dim("CuQSize", min=2)
    controls = {
        21: (batch,) if batch_cmp else (t,),
        22: (batch, table_width) if config.paged else (t,),
        23: (cu_size,) if config.has_cu_q else (t,),
        24: (batch,) if config.has_used_q else (t,),
        25: (batch,) if config.has_used_win else (t,),
    }
    workspace_sizes = (words, words * 2, words * 4, words * 4, words, words * 4)
    for index, (shape, dtype, stride, fmt) in enumerate(descriptors):
        if index in token_axes:
            shape = (t, *shape[1:])
        elif index == 7:
            shape = (pages, page_size, 544)
            stride = (page_stride, 544, 1)
        elif index == 8:
            shape = (t, cmp_slots, 320)
            # Empty PyTorch tensors may have a nonzero outer stride even
            # though multiplying the inner dimensions would give zero.
            if has_cmp:
                stride = None
        elif index in controls:
            shape = controls[index]
            # Derive the contiguous table row stride from its symbolic width.
            stride = None
        elif index >= 28:
            shape = (workspace_sizes[index - 28],)
            stride = None
        specs.append(
            dsl.TensorSpec(shape, dtype, stride=stride, storage_format=fmt)
        )
    # Batch also exists in metadata-only calls, where no tensor exposes B.
    # Pass it as a runtime scalar instead of specializing the receiver on B.
    specs.append(dsl.dtypes.int32)
    specs.append(dsl.dtypes.int32)
    return replace(config, tokens=tokens if tokens <= 128 else 16, batches=1), specs


def _compile_continuous_program(run, specs, *, superkernel):
    """Use the same Host policy for runtime compilation and Native export."""
    import cannbotdsl as dsl

    # setOpConfig applies to all instances of this Host definition. Keep the
    # caller's policy intact while inheriting the active Native collector.
    context = copy_context()
    context.run(run.setOpConfig, superkernel={"enabled": superkernel})
    return context.run(dsl.compile, run, *specs)


class MegaMlaContinuousOp:
    def __init__(self, grid=32):
        self.grid = validate_aic_grid(grid)
        self._compiled = {}
        self._lock = threading.RLock()

    def clear_caches(self):
        """Release compiled launchers after any graphs using them are destroyed."""
        with self._lock:
            for program in self._compiled.values():
                program.close()
            self._compiled.clear()

    def run(
        self,
        hidden_states,
        hidden_states_scale,
        query_norm_weight,
        query_down_proj_weight,
        query_down_proj_scale,
        query_up_proj_weight,
        query_up_proj_scale,
        win_kv,
        cmp_kv,
        attn_sink,
        rope_cos,
        rope_sin,
        woa,
        descale_woa,
        wob,
        descale_wob,
        kv_norm_weight,
        kv_proj_weight,
        kv_proj_scale,
        window_cache_slots,
        win_kv_ranges,
        *,
        out=None,
        workspace=None,
        seqused_gather_cmp_kv=None,
        block_table=None,
        cu_seqlens_qo=None,
        seqused_q=None,
        cache_seqlens=None,
        sequence_metadata=None,
        return_sequence_metadata=False,
        dynamic_t=True,
        superkernel=False,
    ):
        tensors = (
            hidden_states,
            hidden_states if hidden_states_scale is None else hidden_states_scale,
            query_norm_weight,
            query_down_proj_weight,
            query_down_proj_scale,
            query_up_proj_weight,
            query_up_proj_scale,
            win_kv,
            cmp_kv,
            attn_sink,
            rope_cos,
            rope_sin,
            woa,
            descale_woa,
            wob,
            descale_wob,
            kv_norm_weight,
            kv_proj_weight,
            kv_proj_scale,
            window_cache_slots,
            win_kv_ranges,
        )
        if not all(isinstance(t, torch.Tensor) for t in tensors):
            raise ValueError("all mega_mla_continuous inputs must be tensors")
        if hidden_states.ndim != 2 or hidden_states.shape[1] != 5120:
            raise ValueError("hidden_states must have shape [T,5120]")
        tokens = int(hidden_states.shape[0])
        if attn_sink.ndim != 2 or attn_sink.shape[0] != 1:
            raise ValueError("attn_sink must have shape [1,H]")
        heads = validate_query_heads(int(attn_sink.shape[1]))
        if tokens <= 0 or tokens % 2:
            raise ValueError("mega_mla_continuous requires positive even T")
        if not isinstance(dynamic_t, bool):
            raise ValueError("dynamic_t must be bool")
        if not isinstance(superkernel, bool):
            raise ValueError("superkernel must be bool")
        if hidden_states.device.type != "npu":
            raise ValueError("mega_mla_continuous requires NPU tensors")
        for t in tensors:
            if t.device != hidden_states.device or (
                t is not win_kv and not t.is_contiguous()
            ):
                raise ValueError("mega_mla_continuous inputs must be contiguous on one NPU")
        expected = (
            (
                hidden_states,
                (tokens, 5120),
                torch.bfloat16 if hidden_states_scale is None else torch.float8_e4m3fn,
            ),
            (query_norm_weight, (1, 1280), torch.float32),
            (kv_norm_weight, (1, 512), torch.float32),
            (kv_proj_weight, (512, 5120), torch.float8_e4m3fn),
            (kv_proj_scale, (512, 80, 2), torch.float8_e8m0fnu),
            (window_cache_slots, (tokens,), torch.int32),
            (win_kv_ranges, (tokens, 2), torch.int32),
            (query_down_proj_weight, (1280, 5120), torch.float8_e4m3fn),
            (query_down_proj_scale, (1280, 80, 2), torch.float8_e8m0fnu),
            (query_up_proj_weight, (heads * 512, 1280), torch.float8_e4m3fn),
            (query_up_proj_scale, (heads * 512, 20, 2), torch.float8_e8m0fnu),
            (attn_sink, (1, heads), torch.float32),
            (rope_cos, (tokens, 32), torch.float32),
            (rope_sin, (tokens, 32), torch.float32),
        )
        for tensor, shape, dtype in expected:
            if tuple(tensor.shape) != shape or tensor.dtype != dtype:
                raise ValueError(
                    f"mega_mla_continuous expected {dtype} {shape}, got {tensor.dtype} {tuple(tensor.shape)}"
                )
        if hidden_states_scale is not None and (
            hidden_states_scale.dtype != torch.float8_e8m0fnu
            or tuple(hidden_states_scale.shape) not in ((tokens, 80, 2), (tokens, 160))
        ):
            raise ValueError("mega_mla_continuous expected E8M0 hidden_states_scale [T,80,2] or [T,160]")
        config = validate_continuous_attention_sequences(
            tokens,
            hidden_states.device,
            seqused_gather_cmp_kv=seqused_gather_cmp_kv,
            block_table=block_table,
            cu_seqlens_qo=cu_seqlens_qo,
            seqused_q=seqused_q,
            cache_seqlens=cache_seqlens,
            sequence_metadata=sequence_metadata,
            return_sequence_metadata=return_sequence_metadata,
        )
        optional_inputs = tuple(
            v
            for v in (
                seqused_gather_cmp_kv,
                block_table,
                cu_seqlens_qo,
                seqused_q,
                cache_seqlens,
                None if sequence_metadata is None else sequence_metadata.query_info,
            )
            if v is not None
        )
        validate_cache_layout("win_kv", win_kv, 544)
        if win_kv.dtype != torch.uint8:
            raise ValueError("win_kv must use uint8 cache records")
        if (
            cmp_kv.ndim != 4
            or cmp_kv.shape[0] != tokens
            or cmp_kv.shape[2:] != (1, 320)
            or cmp_kv.dtype != torch.uint8
        ):
            raise ValueError(
                "continuous KV cmp_kv must be packed FP4 uint8 [T,Kc,1,320]"
            )
        import torch_npu

        available = available_aic_count(hidden_states.device)
        validate_aic_grid(self.grid, available)
        # This kernel uses all-core barriers. A partial grid can hang on
        # SuperKernel replay even when both captured launches use that grid.
        if superkernel and self.grid != available:
            raise ValueError(
                f"SuperKernel requires grid={available} on the current stream, "
                f"got grid={self.grid}"
            )
        from cannbotdsl import dtypes

        if __package__:
            from .mega_mla_continuous_kernel import MegaMlaContinuousProgram
        else:
            from mega_mla_continuous_kernel import MegaMlaContinuousProgram
        for name, weight in (
            ("query_down_proj_weight", query_down_proj_weight),
            ("query_up_proj_weight", query_up_proj_weight),
            ("kv_proj_weight", kv_proj_weight),
        ):
            _validate_nz_weight(name, weight)
        first_nz = int(torch_npu.get_npu_format(woa)) == 29
        second_nz = int(torch_npu.get_npu_format(wob)) == 29
        for name, weight, nz in (("woa", woa, first_nz), ("wob", wob, second_nz)):
            if nz:
                _validate_nz_weight(name, weight)
        for tensor in (*tensors, *optional_inputs):
            if (
                tensor is not query_down_proj_weight
                and tensor is not query_up_proj_weight
                and tensor is not kv_proj_weight
            ):
                if tensor is woa and first_nz or tensor is wob and second_nz:
                    continue
                if int(torch_npu.get_npu_format(tensor)) not in (0, 2):
                    raise ValueError(
                        "mega_mla_continuous activations, KV, scales and RoPE must use ND storage"
                    )
        groups = heads // 8
        for value, shape, dtype in (
            (
                woa,
                (groups, 4096, 1024) if first_nz else (groups, 1024, 4096),
                torch.float8_e4m3fn,
            ),
            (
                descale_woa,
                (groups, 64, 1024, 2) if first_nz else (groups, 1024, 64, 2),
                torch.float8_e8m0fnu,
            ),
            (
                wob,
                (groups * 1024, 5120) if second_nz else (5120, groups * 1024),
                torch.float8_e4m3fn,
            ),
            (
                descale_wob,
                (groups * 16, 5120, 2) if second_nz else (5120, groups * 16, 2),
                torch.float8_e8m0fnu,
            ),
        ):
            if tuple(value.shape) != shape or value.dtype != dtype:
                raise ValueError(f"mega_mla_continuous output projection expected {dtype} {shape}")
        layout = MegaMlaContinuousWorkspace(tokens, heads)
        if out is not None and (
            not isinstance(out, torch.Tensor)
            or out.shape != (tokens, 5120)
            or out.dtype != torch.bfloat16
            or out.device != hidden_states.device
            or not out.is_contiguous()
        ):
            raise ValueError("out must be contiguous BF16 [T,5120] on the input device")
        if out is not None and int(torch_npu.get_npu_format(out)) not in (0, 2):
            raise ValueError("out must use ND storage")

        storage = layout.prepare_storage(
            hidden_states.device,
            workspace,
            (*tensors[:7], *tensors[8:], *optional_inputs),
            win_kv,
            out,
        )
        if out is None:
            out = torch.empty(
                (tokens, 5120), dtype=torch.bfloat16, device=hidden_states.device
            )
        metadata = sequence_metadata
        if return_sequence_metadata and sequence_metadata is None:
            metadata = allocate_sequence_metadata(
                config, hidden_states.device, (cu_seqlens_qo, seqused_q)
            )
        control = (
            seqused_gather_cmp_kv,
            block_table,
            cu_seqlens_qo,
            seqused_q,
            cache_seqlens,
            None if metadata is None else metadata.query_info,
        )
        arguments = list(tensors)
        if hidden_states_scale is not None:
            arguments[1] = hidden_states_scale.view(tokens, 80, 2)
        arguments[7] = win_kv.flatten(1, 2)
        arguments[8] = cmp_kv.view(tokens, cmp_kv.shape[1], 320)
        arguments[13] = descale_woa.view(torch.uint8)
        arguments[15] = descale_wob.view(torch.uint8)
        if not first_nz:
            arguments[12] = woa.view(groups * 1024, 4096)
            arguments[13] = arguments[13].view(groups * 1024, 64, 2)
        arguments += [
            *(window_cache_slots if v is None else v for v in control),
            out,
            *layout.arguments(storage),
        ]
        types = {
            torch.float32: dtypes.float32,
            torch.bfloat16: dtypes.bfloat16,
            torch.float8_e4m3fn: dtypes.float8_e4m3fn,
            torch.float8_e8m0fnu: dtypes.float8_e8m0,
            torch.uint8: dtypes.uint8,
            torch.int32: dtypes.int32,
        }
        formats = ["nd"] * len(arguments)
        for index in (3, 5, 17):
            formats[index] = "nz"
        formats[12] = "nz" if first_nz else "nd"
        formats[14] = "nz" if second_nz else "nd"
        # Empty ND tensors can be contiguous with noncanonical outer strides.
        descriptors = [
            (
                tuple(t.shape),
                types[t.dtype],
                tuple(t.stride()) if f == "nd" else None,
                f,
            )
            for t, f in zip(arguments, formats)
        ]
        compile_config, specs = _continuous_compile_contract(descriptors, config, dynamic_t)
        compile_tokens, compile_grid = _continuous_compile_geometry(
            tokens, self.grid, dynamic_t
        )
        key = (
            hidden_states.device,
            dynamic_t,
            superkernel,
            compile_grid,
            compile_config.signature,
            tuple(specs),
        )
        with self._lock:
            program = self._compiled.get(key)
            if program is None:
                implementation = MegaMlaContinuousProgram(
                    compile_tokens,
                    heads,
                    128 if dynamic_t else win_kv.shape[1],
                    (512 if cmp_kv.shape[1] else 0) if dynamic_t else cmp_kv.shape[1],
                    compile_grid,
                    MegaMlaContinuousWorkspace(compile_tokens, heads) if dynamic_t else layout,
                    first_nz=first_nz,
                    second_nz=second_nz,
                    sequence_config=compile_config,
                    dynamic_t=dynamic_t,
                    static_tiling=dynamic_t and tokens <= 128,
                )
                program = _compile_continuous_program(
                    implementation.run, specs, superkernel=superkernel
                )
                self._compiled[key] = program
            program(*arguments, *((config.batches, self.grid) if dynamic_t else ()))
        return (out, metadata) if return_sequence_metadata else out


def get_workspace_size_continuous(tokens, heads=64):
    return MegaMlaContinuousWorkspace(tokens, heads).nbytes


_OPS = {}
_LOCK = threading.RLock()


def mega_mla_continuous(
    hidden_states,
    hidden_states_scale,
    query_norm_weight,
    query_down_proj_weight,
    query_down_proj_scale,
    query_up_proj_weight,
    query_up_proj_scale,
    win_kv,
    cmp_kv,
    attn_sink,
    rope_cos,
    rope_sin,
    woa,
    descale_woa,
    wob,
    descale_wob,
    kv_norm_weight,
    kv_proj_weight,
    kv_proj_scale,
    window_cache_slots,
    win_kv_ranges,
    *,
    grid=None,
    out=None,
    workspace=None,
    seqused_gather_cmp_kv=None,
    block_table=None,
    cu_seqlens_qo=None,
    seqused_q=None,
    cache_seqlens=None,
    sequence_metadata=None,
    return_sequence_metadata=False,
    dynamic_t=True,
    superkernel=False,
):
    """Project Q/window KV, attend continuous window and gathered FP4 compressed KV.

    Set superkernel=True with grid=None to use all available core pairs.
    Actual fusion depends on the surrounding graph and its backend.
    """
    if grid is None:
        if (
            not isinstance(hidden_states, torch.Tensor)
            or hidden_states.device.type != "npu"
        ):
            raise ValueError("mega_mla_continuous requires NPU hidden_states")
        grid = available_aic_count(hidden_states.device)
    grid = validate_aic_grid(grid)
    with _LOCK:
        op = _OPS.get(grid)
        if op is None:
            op = _OPS[grid] = MegaMlaContinuousOp(grid)
    return op.run(
        hidden_states,
        hidden_states_scale,
        query_norm_weight,
        query_down_proj_weight,
        query_down_proj_scale,
        query_up_proj_weight,
        query_up_proj_scale,
        win_kv,
        cmp_kv,
        attn_sink,
        rope_cos,
        rope_sin,
        woa,
        descale_woa,
        wob,
        descale_wob,
        kv_norm_weight,
        kv_proj_weight,
        kv_proj_scale,
        window_cache_slots,
        win_kv_ranges,
        out=out,
        workspace=workspace,
        seqused_gather_cmp_kv=seqused_gather_cmp_kv,
        block_table=block_table,
        cu_seqlens_qo=cu_seqlens_qo,
        seqused_q=seqused_q,
        cache_seqlens=cache_seqlens,
        sequence_metadata=sequence_metadata,
        return_sequence_metadata=return_sequence_metadata,
        dynamic_t=dynamic_t,
        superkernel=superkernel,
    )


def clear_caches():
    """Release the mega_mla_continuous cache after destroying captured graphs using this entry."""
    with _LOCK:
        for op in _OPS.values():
            op.clear_caches()
        _OPS.clear()


mega_mla_continuous.clear_caches = clear_caches


def _graph_scale(scale):
    # Torch 2.7 cannot lower E8M0 graph inputs through auto-functionalization.
    # Accept their raw bytes and restore the dtype inside the opaque operator.
    if scale is not None and scale.dtype == torch.uint8:
        return scale.view(torch.float8_e8m0fnu)
    return scale


@torch.library.custom_op("cannbotdsl::mega_mla_continuous", mutates_args=("win_kv",))
def _continuous_graph(
    hidden_states: torch.Tensor,
    hidden_states_scale: Optional[torch.Tensor],
    query_norm_weight: torch.Tensor,
    query_down_proj_weight: torch.Tensor,
    query_down_proj_scale: torch.Tensor,
    query_up_proj_weight: torch.Tensor,
    query_up_proj_scale: torch.Tensor,
    win_kv: torch.Tensor,
    cmp_kv: torch.Tensor,
    attn_sink: torch.Tensor,
    rope_cos: torch.Tensor,
    rope_sin: torch.Tensor,
    woa: torch.Tensor,
    descale_woa: torch.Tensor,
    wob: torch.Tensor,
    descale_wob: torch.Tensor,
    kv_norm_weight: torch.Tensor,
    kv_proj_weight: torch.Tensor,
    kv_proj_scale: torch.Tensor,
    window_cache_slots: torch.Tensor,
    win_kv_ranges: torch.Tensor,
    seqused_gather_cmp_kv: Optional[torch.Tensor] = None,
    block_table: Optional[torch.Tensor] = None,
    cu_seqlens_qo: Optional[torch.Tensor] = None,
    seqused_q: Optional[torch.Tensor] = None,
    cache_seqlens: Optional[torch.Tensor] = None,
    *,
    grid: Optional[int] = None,
    dynamic_t: bool = True,
    superkernel: bool = False,
) -> torch.Tensor:
    """Keep validation, workspace allocation and compilation outside graph tracing."""
    return mega_mla_continuous(
        hidden_states, _graph_scale(hidden_states_scale), query_norm_weight,
        query_down_proj_weight, _graph_scale(query_down_proj_scale), query_up_proj_weight,
        _graph_scale(query_up_proj_scale), win_kv, cmp_kv, attn_sink, rope_cos, rope_sin,
        woa, _graph_scale(descale_woa), wob, _graph_scale(descale_wob), kv_norm_weight,
        kv_proj_weight, _graph_scale(kv_proj_scale), window_cache_slots, win_kv_ranges,
        grid=grid, seqused_gather_cmp_kv=seqused_gather_cmp_kv,
        block_table=block_table,
        cu_seqlens_qo=cu_seqlens_qo, seqused_q=seqused_q,
        cache_seqlens=cache_seqlens, dynamic_t=dynamic_t, superkernel=superkernel,
    )


@_continuous_graph.register_fake
def _continuous_graph_fake(hidden_states, *args, **kwargs):
    return hidden_states.new_empty((hidden_states.shape[0], 5120), dtype=torch.bfloat16)
