# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Compile-only Native profiles for the public mega_mla launch contracts."""

import json
from numbers import Integral
import os

import cannbotdsl as dsl
from cannbotdsl.aot import export

from ..mega_mla import MegaMlaOp, _mla_dynamic_contract
from .mega_mla_kernel import MegaMlaKernel
from .mega_mla_continuous import (
    MegaMlaContinuousWorkspace,
    _compile_continuous_program,
    _continuous_compile_contract,
    _continuous_compile_geometry,
)
from .mega_mla_continuous_kernel import MegaMlaContinuousProgram

from .attention_geometry import (
    choose_compressed_cache_decode_strategy,
    validate_attention_geometry,
    validate_query_heads,
)
from .attention_sequence_filter import AttentionSequenceFilter
from .attention_sequence_inputs import AttentionSequenceConfig
from .attention_workspace import AttentionWorkspaceLayout


def _native_profiles():
    """Enumerate finite profiles; unlisted runtime schemas retain normal JIT."""
    defaults = dict(
        tokens=16,
        heads=16,
        k=640,
        grid=32,
        page_size=128,
        compressed_page_size=128,
        win_len=128,
        window_pages=4,
        compressed_pages=42,
        window_page_stride=None,
        compressed_page_stride=None,
        cmp_decode_strategy="auto",
        batches=0,
        window_table_pages=None,
        compressed_table_pages=None,
        dynamic_shapes=True,
        input_quantized=False,
        query_metadata_mode="none",
    )
    # Numeric geometry below only materializes a representative contract.
    # Runtime T/B/K/cache/table extents and launch grid are dynamic.
    entries = [
        dict(
            heads=heads,
            input_quantized=quantized,
            cmp_decode_strategy=strategy,
            batches=batches,
            query_metadata_mode=metadata,
        )
        for heads in (8, 16, 64)
        for quantized in (False, True)
        for strategy in ("indexed", "predecode")
        for batches, metadata in ((0, "none"), (8, "none"), (8, "export"), (8, "reuse"))
    ]
    path = os.environ.get("CANNBOTDSL_DS41_PROFILES")
    if path:
        with open(path, encoding="utf-8") as stream:
            entries = json.load(stream).get("mega_mla", entries)
    if not isinstance(entries, list) or not entries:
        raise ValueError("mega_mla profiles must be a nonempty list")
    profiles, seen = [], set()
    for entry in entries:
        if not isinstance(entry, dict) or set(entry) - set(defaults):
            raise ValueError("Unknown or invalid mega_mla export profile fields")
        profile = dict(defaults, **entry)
        for name in (
            "tokens",
            "heads",
            "k",
            "grid",
            "page_size",
            "compressed_page_size",
            "win_len",
            "window_pages",
            "compressed_pages",
        ):
            value = profile[name]
            if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
                raise ValueError(f"mega_mla {name} must be a positive integer")
        validate_query_heads(profile["heads"])
        validate_attention_geometry(
            k=profile["k"],
            page_size=profile["page_size"],
            win_len=profile["win_len"],
            grid=profile["grid"],
            tokens=profile["tokens"],
        )
        batches = profile["batches"]
        if (
            isinstance(batches, bool)
            or not isinstance(batches, Integral)
            or batches < 0
        ):
            raise ValueError("mega_mla batches must be a nonnegative integer")
        for name, fallback, minimum in (
            (
                "window_page_stride",
                profile["page_size"] * 544,
                profile["page_size"] * 544,
            ),
            (
                "compressed_page_stride",
                profile["compressed_page_size"] * 320,
                profile["compressed_page_size"] * 320,
            ),
            ("window_table_pages", profile["window_pages"], 1),
            ("compressed_table_pages", profile["compressed_pages"], 1),
        ):
            value = profile[name]
            value = fallback if value is None else value
            if (
                isinstance(value, bool)
                or not isinstance(value, Integral)
                or value < minimum
            ):
                raise ValueError(f"Invalid mega_mla {name}")
            profile[name] = value
        profile["cmp_decode_strategy"] = choose_compressed_cache_decode_strategy(
            profile["tokens"],
            profile["compressed_pages"] * profile["compressed_page_size"],
            profile["k"] - profile["win_len"],
            profile["cmp_decode_strategy"],
            heads=profile["heads"],
            grid=profile["grid"],
            page_size=profile["compressed_page_size"],
            win_len=profile["win_len"],
            has_lengths=bool(batches),
        )
        if not isinstance(profile["dynamic_shapes"], bool) or not isinstance(
            profile["input_quantized"], bool
        ):
            raise ValueError("mega_mla dynamic_shapes/input_quantized must be bool")
        if (
            profile["query_metadata_mode"] not in ("none", "export", "reuse")
            or not batches
            and profile["query_metadata_mode"] != "none"
        ):
            raise ValueError("Invalid mega_mla metadata mode")
        key = tuple(profile.items())
        if key not in seen:
            seen.add(key)
            profiles.append(profile)
    return profiles


def _compile_native_profile(profile):
    """Build the same receiver, workspace layout and specs as the host entry."""
    t, h, k = profile["tokens"], profile["heads"], profile["k"]
    ps, cps, kw = (
        profile["page_size"],
        profile["compressed_page_size"],
        profile["win_len"],
    )
    nw, nc, batch = (
        profile["window_pages"],
        profile["compressed_pages"],
        profile["batches"],
    )
    strategy = profile["cmp_decode_strategy"]
    layout = AttentionWorkspaceLayout(
        t,
        h,
        k,
        nc,
        ps,
        strategy,
        filter_indices=bool(batch),
        grid=profile["grid"],
        win_len=kw,
        compressed_page_size=cps,
        dynamic_shapes=profile["dynamic_shapes"],
    )
    owner = MegaMlaOp(
        k,
        ps,
        kw,
        profile["grid"],
        tokens=t,
        heads=h,
        cmp_decode_strategy=strategy,
        dynamic_shapes=False,
    )
    if profile["dynamic_shapes"]:
        # Match the runtime receiver as well as its TensorSpecs. Numeric
        # prototype values must not remain in captured workspace/dispatch state.
        owner.grid = 32
    kernel_layout = (
        AttentionWorkspaceLayout(16, h, 640, 1, 128, strategy, dynamic_shapes=True)
        if profile["dynamic_shapes"]
        else layout
    )
    owner.kernel = MegaMlaKernel(
        640 if profile["dynamic_shapes"] else k,
        128 if profile["dynamic_shapes"] else ps,
        128 if profile["dynamic_shapes"] else kw,
        tokens=16 if profile["dynamic_shapes"] else t,
        heads=h,
        grid=32 if profile["dynamic_shapes"] else profile["grid"],
        gather_batch=owner.gather_batch,
        cmp_decode_strategy=strategy,
        workspace_layout=kernel_layout,
        compressed_page_size=128 if profile["dynamic_shapes"] else cps,
        dynamic_shapes=profile["dynamic_shapes"],
    )
    dt = dsl.dtypes
    shapes = [
        ((t, 5120), dt.float8_e4m3fn if profile["input_quantized"] else dt.bfloat16),
        ((1, 1280), dt.float32),
        ((1, 512), dt.float32),
        ((1280, 5120), dt.float8_e4m3fn),
        ((512, 5120), dt.float8_e4m3fn),
        ((h * 512, 1280), dt.float8_e4m3fn),
        ((1280, 80, 2), dt.float8_e8m0),
        ((512, 80, 2), dt.float8_e8m0),
        ((h * 512, 20, 2), dt.float8_e8m0),
        ((nw, ps, 1, 544), dt.uint8),
        ((nc, cps, 1, 320), dt.uint8),
        ((t, kw), dt.int32),
        ((t, k - kw), dt.int32),
        ((1, h), dt.float32),
        ((t, 32), dt.float32),
        ((t, 32), dt.float32),
        ((t,), dt.int32),
        (((batch, profile["window_table_pages"]) if batch else (t, kw)), dt.int32),
        (
            ((batch, profile["compressed_table_pages"]) if batch else (t, k - kw)),
            dt.int32,
        ),
        ((t, kw), dt.int32),
        ((t, k - kw), dt.int32),
        ((t, h, 512), dt.bfloat16),
        ((layout.nbytes // 4,), dt.float32),
        ((layout.nbytes // 2,), dt.bfloat16),
        ((layout.nbytes,), dt.float8_e4m3fn),
        ((layout.nbytes,), dt.float8_e8m0),
        ((layout.nbytes // 4,), dt.int32),
    ]
    entry = owner._launch_mega_mla
    if batch:
        config = AttentionSequenceConfig(
            t,
            batch,
            profile["query_metadata_mode"] != "reuse",
            profile["query_metadata_mode"] != "reuse",
            True,
            True,
            True,
            False,
            False,
            False,
            False,
            profile["query_metadata_mode"],
        )
        # Reused metadata replaces both Query vectors. Runtime passes
        # the window index tensor as a placeholder in those two slots.
        if config.query_metadata_mode == "reuse":
            shapes += [shapes[11], shapes[11]]
        else:
            shapes += [((batch + 1,), dt.int32), ((batch,), dt.int32)]
        shapes += [((batch,), dt.int32)] * 2
        entry = owner._launch_mega_mla_with_seqlens
        if config.extended_abi:
            shapes += [((t, 8), dt.int32)]
            entry = owner._launch_mega_mla_with_metadata
    else:
        config = AttentionSequenceConfig(
            t, 1, False, False, False, False, False, False, False, False, False
        )
    if profile["input_quantized"]:
        shapes += [((t, 80, 2), dt.float8_e8m0)]
    strides = {
        9: (profile["window_page_stride"], 544, 544, 1),
        10: (profile["compressed_page_stride"], 320, 320, 1),
    }
    if profile["dynamic_shapes"]:
        descriptors = [
            (shape, dtype, strides.get(i), "nz" if i in (3, 4, 5) else "nd")
            for i, (shape, dtype) in enumerate(shapes)
        ]
        config, specs = _mla_dynamic_contract(descriptors, config)
        owner.kernel.sequence_filter = AttentionSequenceFilter(config, 128, 128, 512)
        owner.kernel.sequence_filter.dynamic_shapes = True
    else:
        if batch:
            owner.kernel.sequence_filter = AttentionSequenceFilter(
                config, ps, kw, k - kw, compressed_page_size=cps
            )
        specs = [
            dsl.TensorSpec(
                shape,
                dtype,
                stride=strides.get(i),
                storage_format="nz" if i in (3, 4, 5) else "nd",
            )
            for i, (shape, dtype) in enumerate(shapes)
        ]
    return dsl.compile(entry, *specs)


def _continuous_native_profiles():
    """Finite layouts with an optional runtime T bucket; no device allocations."""
    defaults = dict(
        tokens=16,
        heads=64,
        grid=28,
        dynamic_t=True,
        superkernel=False,
        batches=1,
        page_size=128,
        window_pages=33,
        window_page_stride=None,
        cmp_capacity=512,
        cmp_lengths="batch",
        input_quantized=True,
        first_nz=True,
        second_nz=True,
        paged=False,
        table_pages=2,
        has_cu_q=False,
        has_used_q=False,
        has_used_win=False,
        query_metadata_mode="none",
    )
    modes = (
        dict(cmp_lengths="none"),
        dict(cmp_lengths="batch"),
        dict(cmp_lengths="query"),
        dict(paged=True),
        dict(paged=True, has_cu_q=True, has_used_q=True, has_used_win=True),
        dict(
            paged=True,
            has_cu_q=True,
            has_used_q=True,
            has_used_win=True,
            query_metadata_mode="export",
        ),
        dict(paged=True, has_used_win=True, query_metadata_mode="reuse"),
    )
    entries = [
        dict(heads=h, input_quantized=q, **mode)
        for h in (8, 16, 64)
        for q in (False, True)
        for mode in modes
    ]
    # Recipes Gather FA emits one length per query, including padding rows.
    entries.extend(
        dict(
            heads=h,
            input_quantized=False,
            cmp_lengths="query",
            paged=True,
            has_cu_q=True,
            has_used_q=True,
            has_used_win=True,
        )
        for h in (8, 16, 64)
    )
    path = os.environ.get("CANNBOTDSL_DS41_PROFILES")
    if path:
        with open(path, encoding="utf-8") as stream:
            entries = json.load(stream).get("mega_mla_continuous", entries)
    if not isinstance(entries, list) or not entries:
        raise ValueError("mega_mla_continuous profiles must be a nonempty list")
    profiles, seen = [], set()
    for entry in entries:
        if not isinstance(entry, dict) or set(entry) - set(defaults):
            raise ValueError(
                "Unknown or invalid mega_mla_continuous export profile fields"
            )
        p = dict(defaults, **entry)
        for name in (
            "tokens",
            "heads",
            "grid",
            "batches",
            "page_size",
            "window_pages",
            "table_pages",
        ):
            if (
                isinstance(p[name], bool)
                or not isinstance(p[name], Integral)
                or p[name] <= 0
            ):
                raise ValueError(
                    f"mega_mla_continuous {name} must be a positive integer"
                )
        for name in (
            "dynamic_t",
            "superkernel",
            "input_quantized",
            "first_nz",
            "second_nz",
            "paged",
            "has_cu_q",
            "has_used_q",
            "has_used_win",
        ):
            if not isinstance(p[name], bool):
                raise ValueError(f"mega_mla_continuous {name} must be boolean")
        validate_query_heads(p["heads"])
        if p["tokens"] % 2 or p["page_size"] not in (64, 128, 256):
            raise ValueError(
                "mega_mla_continuous requires even T and page size 64,128,256"
            )
        if p["tokens"] % p["batches"] and not p["has_cu_q"] and not p["dynamic_t"]:
            raise ValueError("fixed Query layout requires T divisible by batches")
        if p["has_used_win"] and not p["paged"]:
            raise ValueError("cache_seqlens requires paged window KV")
        if p["batches"] != 1 and not (
            p["cmp_lengths"] == "batch"
            or p["paged"]
            or p["has_cu_q"]
            or p["has_used_q"]
            or p["query_metadata_mode"] == "reuse"
        ):
            raise ValueError("batches requires a corresponding public sequence input")
        if (
            isinstance(p["cmp_capacity"], bool)
            or not isinstance(p["cmp_capacity"], Integral)
            or p["cmp_capacity"] < 0
            or p["cmp_lengths"] not in ("none", "query", "batch")
            or p["query_metadata_mode"] not in ("none", "export", "reuse")
        ):
            raise ValueError(
                "Invalid mega_mla_continuous compressed KV or metadata profile"
            )
        stride = p["window_page_stride"]
        stride = p["page_size"] * 544 if stride is None else stride
        if (
            isinstance(stride, bool)
            or not isinstance(stride, Integral)
            or stride < p["page_size"] * 544
        ):
            raise ValueError("Invalid mega_mla_continuous window_page_stride")
        p["window_page_stride"] = stride
        key = tuple(p.items())
        if key not in seen:
            seen.add(key)
            profiles.append(p)
    return profiles


def _compile_continuous_native_profile(p):
    """Use exactly the public continuous-KV receiver and its 34-argument compile contract."""
    t, h, b = p["tokens"], p["heads"], p["batches"]
    g, ps, kc = h // 8, p["page_size"], p["cmp_capacity"]
    dt = dsl.dtypes
    layout = MegaMlaContinuousWorkspace(t, h)
    config = AttentionSequenceConfig(
        t,
        b,
        p["has_cu_q"],
        p["has_used_q"],
        p["has_used_win"],
        p["cmp_lengths"] != "none",
        p["paged"],
        False,
        p["cmp_lengths"] == "query",
        False,
        False,
        p["query_metadata_mode"],
    )
    shapes = [
        ((t, 5120), dt.float8_e4m3fn if p["input_quantized"] else dt.bfloat16),
        ((t, 80, 2), dt.float8_e8m0)
        if p["input_quantized"]
        else ((t, 5120), dt.bfloat16),
        ((1, 1280), dt.float32),
        ((1280, 5120), dt.float8_e4m3fn),
        ((1280, 80, 2), dt.float8_e8m0),
        ((h * 512, 1280), dt.float8_e4m3fn),
        ((h * 512, 20, 2), dt.float8_e8m0),
        ((p["window_pages"], ps, 544), dt.uint8),
        ((t, kc, 320), dt.uint8),
        ((1, h), dt.float32),
        ((t, 32), dt.float32),
        ((t, 32), dt.float32),
        (((g, 4096, 1024) if p["first_nz"] else (g * 1024, 4096)), dt.float8_e4m3fn),
        (((g, 64, 1024, 2) if p["first_nz"] else (g * 1024, 64, 2)), dt.uint8),
        (((g * 1024, 5120) if p["second_nz"] else (5120, g * 1024)), dt.float8_e4m3fn),
        (((g * 16, 5120, 2) if p["second_nz"] else (5120, g * 16, 2)), dt.uint8),
        ((1, 512), dt.float32),
        ((512, 5120), dt.float8_e4m3fn),
        ((512, 80, 2), dt.float8_e8m0),
        ((t,), dt.int32),
        ((t, 2), dt.int32),
        (((b,) if p["cmp_lengths"] == "batch" else (t,)), dt.int32),
        (((b, p["table_pages"]) if p["paged"] else (t,)), dt.int32),
        (((b + 1,) if p["has_cu_q"] else (t,)), dt.int32),
        (((b,) if p["has_used_q"] else (t,)), dt.int32),
        (((b,) if p["has_used_win"] else (t,)), dt.int32),
        (((t, 8) if p["query_metadata_mode"] != "none" else (t,)), dt.int32),
        ((t, 5120), dt.bfloat16),
        ((layout.nbytes // 4,), dt.float32),
        ((layout.nbytes // 2,), dt.bfloat16),
        ((layout.nbytes,), dt.float8_e4m3fn),
        ((layout.nbytes,), dt.float8_e8m0),
        ((layout.nbytes // 4,), dt.int32),
        ((layout.nbytes,), dt.uint8),
    ]
    descriptors = []
    for index, (shape, dtype) in enumerate(shapes):
        nz = (
            index in (3, 5, 17)
            or index == 12
            and p["first_nz"]
            or index == 14
            and p["second_nz"]
        )
        stride = None
        if not nz:
            steps, step = [], 1
            for size in reversed(shape):
                steps.append(step)
                step *= max(1, size)
            stride = tuple(reversed(steps))
        if index == 7:
            stride = (p["window_page_stride"], 544, 1)
        descriptors.append((shape, dtype, stride, "nz" if nz else "nd"))
    config, specs = _continuous_compile_contract(descriptors, config, p["dynamic_t"])
    compile_tokens, compile_grid = _continuous_compile_geometry(
        t, p["grid"], p["dynamic_t"]
    )
    program = MegaMlaContinuousProgram(
        compile_tokens,
        h,
        128 if p["dynamic_t"] else ps,
        (512 if kc else 0) if p["dynamic_t"] else kc,
        compile_grid,
        MegaMlaContinuousWorkspace(compile_tokens, h) if p["dynamic_t"] else layout,
        first_nz=p["first_nz"],
        second_nz=p["second_nz"],
        sequence_config=config,
        dynamic_t=p["dynamic_t"],
        static_tiling=p["dynamic_t"] and t <= 128,
    )
    return _compile_continuous_program(program.run, specs, superkernel=p["superkernel"])


@export("mega_mla")
def export_mega_mla():
    """Collect Native variants without allocating tensors or launching kernels."""
    profiles = _native_profiles()
    continuous_profiles = _continuous_native_profiles()
    for profile in profiles:
        handle = _compile_native_profile(profile)
        handle.close()
    for profile in continuous_profiles:
        handle = _compile_continuous_native_profile(profile)
        handle.close()
