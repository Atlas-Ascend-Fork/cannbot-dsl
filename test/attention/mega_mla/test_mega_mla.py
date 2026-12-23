# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# fmt: off

"""Mega attention tests, CPU references, device probes and pressure profiling.

Run pytest on this file, or use the test / benchmark / benchmark-paged /
analyze-profile commands. Device-only dependencies are loaded on demand.
"""

import argparse
import ast
from contextlib import nullcontext
import csv
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import sys
import threading
import weakref
from types import SimpleNamespace

SAMPLE_DIR = Path(__file__).resolve().parents[3] / "samples/attention/mega_mla"
# Select an alternate implementation before any runtime module is imported.
if __name__ == "__main__" and sys.argv[1:2] in (["benchmark"], ["benchmark-paged"]):
    _source_parser = argparse.ArgumentParser(add_help=False)
    _source_parser.add_argument("--source", type=Path, default=SAMPLE_DIR)
    _source_args, _ = _source_parser.parse_known_args(sys.argv[2:])
    SAMPLE_DIR = _source_args.source.resolve()
if str(SAMPLE_DIR.parent) not in sys.path:
    sys.path.insert(0, str(SAMPLE_DIR.parent))

# Profile summaries must also work on hosts without PyTorch or CANN.
_PROFILE_ONLY = __name__ == "__main__" and sys.argv[1:2] == ["analyze-profile"]
if not _PROFILE_ONLY:
    import pytest
    import torch

    from mega_mla.impl import attention_inputs as public
    from mega_mla.impl.attention_geometry import (
        COMPRESSED_DECODE_STRATEGIES,
        HEAD_DIM,
        choose_compressed_cache_decode_strategy,
        use_native_attention,
        select_resident_projection,
        select_split_kv_parts,
        select_merge_rows,
        validate_aic_grid,
        validate_query_heads,
    )
    from mega_mla.impl.attention_sequence_inputs import (
        AttentionSequenceMetadata,
        validate_attention_sequences,
    )
    from mega_mla.impl.attention_workspace import AttentionWorkspaceLayout

ROOT = SAMPLE_DIR
IMPL_DIR = SAMPLE_DIR / "impl"


def _sample_file(filename):
    top = ROOT / filename
    return top if top.is_file() else IMPL_DIR / filename


# ============================================================================
# Profiling summary (standard-library-only command)
# ============================================================================


def analyze_profile(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("roots", nargs="+")
    parser.add_argument("--last", type=int, default=50)
    args = parser.parse_args(argv)
    for root in args.roots:
        files = sorted(Path(root).glob("**/op_summary_*.csv"))
        if not files:
            print(json.dumps(dict(root=root, error="no_op_summary")))
            continue
        rows = []
        for file in files:
            with file.open(newline="") as stream:
                for row in csv.DictReader(stream):
                    if row.get("Task Type") == "MIX_AIC" and any(
                        prefix in row.get("Op Name", "")
                        for prefix in (
                            "mega_mla",
                            "MegaMLA",  # Historical profiling data.
                            "deepseek_v4_1_attention_mega",
                        )
                    ):
                        row["_file"] = str(file)
                        rows.append(row)
        if not rows:
            print(json.dumps(dict(root=root, error="no_mega_tasks")))
            continue
        measured = rows[-args.last:]
        durations = [float(row["Task Duration(us)"]) for row in measured]
        fastest = min(measured, key=lambda row: float(row["Task Duration(us)"]))
        sampled = max(measured, key=lambda row: float(row.get("aic_mac_ratio") or 0))
        metrics = (
            "aic_mac_ratio",
            "aic_mte1_ratio",
            "aic_mte2_ratio",
            "aic_fixpipe_ratio",
            "aic_scalar_ratio",
            "aiv_vec_ratio",
            "aiv_mte2_ratio",
            "aiv_mte3_ratio",
            "aiv_scalar_ratio",
        )
        print(
            json.dumps(
                dict(
                    root=root,
                    total_tasks=len(rows),
                    n=len(measured),
                    min_us=min(durations),
                    median_us=statistics.median(durations),
                    mean_us=statistics.mean(durations),
                    max_us=max(durations),
                    p95_us=sorted(durations)[int(0.95 * (len(durations) - 1))],
                    fastest={key: float(fastest.get(key) or 0) for key in metrics},
                    sampled={key: float(sampled.get(key) or 0) for key in metrics},
                    csv=fastest["_file"],
                )
            )
        )


if _PROFILE_ONLY:
    analyze_profile(sys.argv[2:])
    raise SystemExit(0)


@pytest.mark.parametrize("tokens", [6, 8, 96, 128])
@pytest.mark.parametrize("heads", [8, 16, 64])
def test_continuous_workspace_phase_lifetimes(tokens, heads):
    """The real producer/consumer phases may alias only after their global join."""
    from mega_mla.impl.mega_mla_continuous import MegaMlaContinuousWorkspace

    layout = MegaMlaContinuousWorkspace(tokens, heads)
    regions = {
        name: (offset, offset + size)
        for name, shape, dtype, offset, size in layout.regions
    }
    phases = (
        ("qr", "kv", "x8", "sx", "safe_slots"),
        ("kv", "safe_slots", "qn8", "sqn", "qb"),
        ("qr", "qn8", "sqn", "qfull", "qb"),
        ("qb", "aq", "asc"),
        ("aq", "asc", "yq", "ysc"),
    )
    for phase in phases:
        for i, name in enumerate(phase):
            begin, end = regions[name]
            assert begin % 512 == 0 and end <= layout.nbytes
            for other in phase[i + 1:]:
                other_begin, other_end = regions[other]
                assert end <= other_begin or other_end <= begin, (name, other)
    storage, views = layout.allocate("cpu")
    assert views["qfull"].data_ptr() == views["aq"].data_ptr()
    assert "o" not in views
    # Aq is produced before all Query reads have finished.
    assert regions["qb"][1] <= regions["aq"][0]
    assert all(
        v.untyped_storage().data_ptr() == storage.untyped_storage().data_ptr()
        for v in views.values()
    )
    if tokens == 96 and heads == 64:
        assert layout.nbytes == 13201408
        old = AttentionWorkspaceLayout(
            96, 64, 640, 672, 128, "indexed", filter_indices=True, grid=28
        )
        assert layout.nbytes <= old.nbytes


@pytest.mark.parametrize(
    "tokens,heads", [(0, 64), (-1, 64), (True, 64), (1.0, 64), (96, 7), (96, True)]
)
def test_continuous_workspace_rejects_invalid_geometry(tokens, heads):
    from mega_mla.impl.mega_mla_continuous import MegaMlaContinuousWorkspace

    with pytest.raises(ValueError):
        MegaMlaContinuousWorkspace(tokens, heads)


def test_continuous_signature_has_kv_inputs_and_output_projection():
    import inspect
    from mega_mla.impl.mega_mla_continuous import mega_mla_continuous

    parameters = inspect.signature(mega_mla_continuous).parameters
    assert {
        "win_kv",
        "cmp_kv",
        "hidden_states_scale",
        "kv_norm_weight",
        "kv_proj_weight",
        "kv_proj_scale",
        "window_cache_slots",
        "win_kv_ranges",
        "seqused_gather_cmp_kv",
        "superkernel",
        "woa",
        "wob",
        "workspace",
        "out",
    } <= parameters.keys()
    assert not any(
        "index" in name.lower() or "topk" in name.lower() for name in parameters
    )


@pytest.fixture
def continuous_host_entry(monkeypatch):
    """Run real host validation/cache logic with CPU tensors and a recording launcher.

    As in functional_entry, only the NPU gate, private-format query and device
    compiler are replaced. Device precision is covered by the existing NPU test.
    """
    from contextvars import ContextVar
    from numbers import Integral
    import cannbotdsl as dsl
    from mega_mla.impl.attention_geometry import validate_cache_layout
    from mega_mla.impl.attention_sequence_inputs import (
        validate_continuous_attention_sequences,
        allocate_sequence_metadata,
    )
    from mega_mla.impl.mega_mla_continuous import (
        MegaMlaContinuousWorkspace,
        _compile_continuous_program,
    )

    tree = ast.parse((IMPL_DIR / "mega_mla_continuous.py").read_text(encoding="utf-8"))
    cls = next(
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "MegaMlaContinuousOp"
    )

    class HostOnly(ast.NodeTransformer):
        def visit(self, node):
            if isinstance(node, ast.If):
                if "hidden_states.device.type" in ast.unparse(node.test):
                    return None
            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                return None
            return self.generic_visit(node)

    cls = HostOnly().visit(cls)
    # Empty relative-import branches are no longer needed by the host runner.
    run = next(
        n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "run"
    )
    run.body = [
        n
        for n in run.body
        if not (isinstance(n, ast.If) and not n.body and not n.orelse)
    ]
    functions = [
        HostOnly().visit(n)
        for n in tree.body
        if isinstance(n, ast.FunctionDef)
        and n.name in ("mega_mla_continuous", "clear_caches", "_continuous_compile_geometry")
    ]
    programs, allocations, workspace_refs, formats = [], [], [], {}
    quota, fail_compile = [28], [False]
    policy = ContextVar("continuous_test_policy", default=None)

    def set_config(*, superkernel):
        policy.set(superkernel["enabled"])

    class Program:
        def __init__(self, specs):
            self.specs, self.calls, self.closed = specs, [], False

        def __call__(self, *args):
            self.calls.append(
                (args[0].data_ptr(), int(args[1].view(torch.uint8).flatten()[0]))
            )
            workspace_refs.append(weakref.ref(args[28]))
            args[27].fill_(float(args[0][0, 0]))

        def close(self):
            self.closed = True

    def compile_program(entry, *specs):
        if fail_compile[0]:
            raise RuntimeError("test compile failure")
        program = Program(specs)
        program.superkernel = policy.get()
        programs.append(program)
        return program

    monkeypatch.setattr(dsl, "compile", compile_program)
    real_allocate = MegaMlaContinuousWorkspace.allocate

    def allocate(layout, device, **kwargs):
        allocations.append(layout.nbytes)
        return real_allocate(layout, device, **kwargs)

    monkeypatch.setattr(MegaMlaContinuousWorkspace, "allocate", allocate)
    dtype_names = (
        "float32",
        "bfloat16",
        "float8_e4m3fn",
        "float8_e8m0",
        "uint8",
        "int32",
    )

    class HostTensorSpec(SimpleNamespace):
        def __hash__(self):
            return hash(tuple(self.__dict__.items()))

    namespace = dict(
        torch=torch,
        threading=threading,
        Integral=Integral,
        MegaMlaContinuousWorkspace=MegaMlaContinuousWorkspace,
        validate_aic_grid=validate_aic_grid,
        validate_query_heads=validate_query_heads,
        validate_cache_layout=validate_cache_layout,
        validate_continuous_attention_sequences=validate_continuous_attention_sequences,
        allocate_sequence_metadata=allocate_sequence_metadata,
        available_aic_count=lambda _: quota[0],
        _validate_nz_weight=lambda *_: None,
        torch_npu=SimpleNamespace(
            get_npu_format=lambda t: formats.get(t.data_ptr(), 2)
        ),
        dtypes=SimpleNamespace(**{n: n for n in dtype_names}),
        _compile_continuous_program=_compile_continuous_program,
        TensorSpec=lambda shape, dtype, **kw: HostTensorSpec(
            shape=shape, dtype=dtype, **kw
        ),
        MegaMlaContinuousProgram=lambda *a, **kw: SimpleNamespace(
            run=SimpleNamespace(setOpConfig=set_config)
        ),
        _OPS={},
        _LOCK=threading.RLock(),
    )
    namespace["_continuous_compile_contract"] = lambda descriptors, config, dynamic_t: (
        config,
        [
            namespace["TensorSpec"](shape, dtype, stride=stride, storage_format=fmt)
            for shape, dtype, stride, fmt in descriptors
        ],
    )
    exec(
        compile(
            ast.fix_missing_locations(
                ast.Module(body=[cls, *functions], type_ignores=[])
            ),
            "continuous_host_entry",
            "exec",
        ),
        namespace,
    )
    t = 8
    specs = (
        ((t, 5120), torch.float8_e4m3fn),
        ((t, 80, 2), torch.float8_e8m0fnu),
        ((1, 1280), torch.float32),
        ((1280, 5120), torch.float8_e4m3fn),
        ((1280, 80, 2), torch.float8_e8m0fnu),
        ((32768, 1280), torch.float8_e4m3fn),
        ((32768, 20, 2), torch.float8_e8m0fnu),
        ((t + 1, 33, 1, 544), torch.uint8),
        ((t, 129, 1, 320), torch.uint8),
        ((1, 64), torch.float32),
        ((t, 32), torch.float32),
        ((t, 32), torch.float32),
        ((8, 1024, 4096), torch.float8_e4m3fn),
        ((8, 1024, 64, 2), torch.float8_e8m0fnu),
        ((5120, 8192), torch.float8_e4m3fn),
        ((5120, 128, 2), torch.float8_e8m0fnu),
        ((1, 512), torch.float32),
        ((512, 5120), torch.float8_e4m3fn),
        ((512, 80, 2), torch.float8_e8m0fnu),
        ((t,), torch.int32),
        ((t, 2), torch.int32),
    )
    inputs = [torch.empty(shape, dtype=dtype) for shape, dtype in specs]
    inputs[0].fill_(3)
    inputs[1].view(torch.uint8).fill_(125)
    formats.update({inputs[i].data_ptr(): 29 for i in (3, 5, 17)})
    return SimpleNamespace(
        call=namespace["mega_mla_continuous"],
        clear=namespace["clear_caches"],
        cls=namespace["MegaMlaContinuousOp"],
        operators=namespace["_OPS"],
        inputs=inputs,
        programs=programs,
        allocations=allocations,
        workspace_refs=workspace_refs,
        formats=formats,
        quota=quota,
        fail_compile=fail_compile,
        policy=policy,
        layout=MegaMlaContinuousWorkspace(t, 64),
    )


@pytest.mark.parametrize("heads", [8, 16, 64])
@pytest.mark.parametrize("tokens", [8, 128])
def test_continuous_accepts_supported_head_geometry(continuous_host_entry, heads, tokens):
    from mega_mla.impl.mega_mla_continuous import MegaMlaContinuousWorkspace

    f = continuous_host_entry
    inputs = list(f.inputs)
    groups = heads // 8
    specs = {
        0: ((tokens, 5120), torch.float8_e4m3fn),
        1: ((tokens, 80, 2), torch.float8_e8m0fnu),
        5: ((heads * 512, 1280), torch.float8_e4m3fn),
        6: ((heads * 512, 20, 2), torch.float8_e8m0fnu),
        8: ((tokens, 129, 1, 320), torch.uint8),
        9: ((1, heads), torch.float32),
        10: ((tokens, 32), torch.float32),
        11: ((tokens, 32), torch.float32),
        12: ((groups, 1024, 4096), torch.float8_e4m3fn),
        13: ((groups, 1024, 64, 2), torch.float8_e8m0fnu),
        14: ((5120, groups * 1024), torch.float8_e4m3fn),
        15: ((5120, groups * 16, 2), torch.float8_e8m0fnu),
        19: ((tokens,), torch.int32),
        20: ((tokens, 2), torch.int32),
    }
    for index, (shape, dtype) in specs.items():
        inputs[index] = torch.empty(shape, dtype=dtype)
    inputs[0].fill_(3)
    inputs[1].view(torch.uint8).fill_(125)
    f.formats[inputs[5].data_ptr()] = 29
    result = f.call(*inputs)
    assert result.shape == (tokens, 5120)
    assert bool((result == 3).all())
    assert f.programs[0].specs[5].shape == (heads * 512, 1280)
    assert f.allocations == [MegaMlaContinuousWorkspace(tokens, heads).nbytes]


def test_continuous_function_object_outputs_workspace_and_cleanup(continuous_host_entry):
    import gc

    f = continuous_host_entry
    first = f.call(*f.inputs)
    supplied = torch.empty_like(first)
    workspace = _byte_workspace(f.layout.nbytes + 512)
    f.inputs[0].fill_(5)
    f.inputs[1].view(torch.uint8).fill_(126)
    result = f.operators[28].run(*f.inputs, out=supplied, workspace=workspace)
    third = f.call(*f.inputs, grid=28)
    assert result is supplied and first.data_ptr() != third.data_ptr()
    assert (
        bool((first == 3).all())
        and bool((result == 5).all())
        and bool((third == 5).all())
    )
    assert len(f.programs) == 1
    assert [scale for _, scale in f.programs[0].calls] == [125, 126, 126]
    assert f.programs[0].specs[7].stride == f.inputs[7].flatten(1, 2).stride()
    assert f.allocations == [f.layout.nbytes, f.layout.nbytes]
    gc.collect()
    # The supplied workspace remains caller-owned; temporary storage is not retained.
    assert f.workspace_refs[0]() is None and f.workspace_refs[2]() is None
    f.clear()
    assert not f.operators and f.programs[0].closed


@pytest.mark.parametrize(
    "bad",
    [
        "non_tensor",
        "odd_t",
        "heads",
        "input_dtype",
        "scale_shape",
        "norm_dtype",
        "noncontiguous",
        "device",
        "window_record",
        "compressed_dtype",
        "compressed_bf16",
        "compressed_record",
        "compressed_batch",
        "empty_kv",
        "activation_nz",
        "woa_shape",
        "wob_scale",
        "out_shape",
        "out_dtype",
        "out_nz",
        "out_overlap",
        "workspace_dtype",
        "workspace_short",
        "workspace_alignment",
        "workspace_overlap",
        "grid_quota",
    ],
)
def test_continuous_rejects_invalid_arguments_before_allocation(continuous_host_entry, bad):
    f = continuous_host_entry
    inputs, options, message = list(f.inputs), {}, ""
    if bad == "non_tensor":
        inputs[2], message = None, "must be tensors"
    elif bad == "odd_t":
        inputs[0], message = torch.empty(7, 5120), "positive even"
    elif bad == "heads":
        inputs[9], message = torch.empty(1, 7), "heads must be one of"
    elif bad == "input_dtype":
        inputs[0], message = inputs[0].float(), "expected"
    elif bad == "scale_shape":
        inputs[1], message = torch.empty(8, 159, dtype=torch.float8_e8m0fnu), "expected"
    elif bad == "norm_dtype":
        inputs[2], message = inputs[2].bfloat16(), "expected"
    elif bad == "noncontiguous":
        inputs[10], message = torch.empty(32, 8).T, "contiguous"
    elif bad == "device":
        inputs[2], message = torch.empty(1, 1280, device="meta"), "one NPU"
    elif bad == "window_record":
        inputs[7], message = (
            torch.empty(8, 33, 1, 543, dtype=torch.uint8),
            "win_kv must have shape",
        )
    elif bad == "compressed_dtype":
        inputs[8], message = inputs[8].to(torch.int8), "continuous KV"
    elif bad == "compressed_bf16":
        inputs[8], message = inputs[8].bfloat16(), "continuous KV"
    elif bad == "compressed_record":
        inputs[8], message = (
            torch.empty(8, inputs[8].shape[1], 1, 512, dtype=torch.uint8),
            "continuous KV",
        )
    elif bad == "compressed_batch":
        inputs[8], message = (
            torch.empty(2, inputs[8].shape[1], 1, 320, dtype=torch.uint8),
            "continuous KV",
        )
    elif bad == "empty_kv":
        inputs[7], message = (
            torch.empty(0, 128, 1, 544, dtype=torch.uint8),
            "win_kv must have shape",
        )
    elif bad == "activation_nz":
        f.formats[inputs[0].data_ptr()], message = 29, "ND storage"
    elif bad == "woa_shape":
        inputs[12], message = (
            torch.empty(8, 512, 4096, dtype=torch.float8_e4m3fn),
            "output projection expected",
        )
    elif bad == "wob_scale":
        inputs[15], message = inputs[15].view(torch.uint8), "output projection expected"
    elif bad == "out_shape":
        options["out"], message = (
            torch.empty(8, 64, 512, dtype=torch.bfloat16),
            "out must",
        )
    elif bad == "out_dtype":
        options["out"], message = torch.empty(8, 5120), "out must"
    elif bad == "out_nz":
        options["out"] = torch.empty(8, 5120, dtype=torch.bfloat16)
        f.formats[options["out"].data_ptr()], message = 29, "out must use ND"
    elif bad == "out_overlap":
        options["out"], message = (
            inputs[12].view(torch.bfloat16).flatten()[: 8 * 5120].view(8, 5120),
            "out must not overlap",
        )
    elif bad == "workspace_dtype":
        options["workspace"], message = torch.empty(f.layout.nbytes), "workspace must"
    elif bad == "workspace_short":
        options["workspace"], message = (
            _byte_workspace(f.layout.nbytes - 512),
            "workspace must",
        )
    elif bad == "workspace_alignment":
        options["workspace"], message = (
            _byte_workspace(f.layout.nbytes + 512)[1:],
            "workspace must",
        )
    elif bad == "workspace_overlap":
        raw = inputs[12].view(torch.uint8).flatten()
        offset = (-raw.data_ptr()) % 512
        options["workspace"], message = (
            raw[offset:offset + f.layout.nbytes],
            "workspace must not overlap",
        )
    elif bad == "grid_quota":
        options["grid"], message = f.quota[0] + 1, "exceeds"
    with pytest.raises(ValueError, match=message):
        f.call(*inputs, **options)
    assert not f.allocations and not f.programs


@pytest.mark.parametrize(
    "bad",
    [
        "kv_norm",
        "kv_weight",
        "kv_scale",
        "slots_shape",
        "ranges_dtype",
        "length_dtype",
        "length_shape",
        "length_device",
        "table_dtype",
        "query_lengths",
        "metadata_type",
        "cache_alias",
    ],
)
def test_continuous_retained_parameter_validation(continuous_host_entry, bad):
    f = continuous_host_entry
    values, options = list(f.inputs), {}
    if bad == "kv_norm":
        values[16] = torch.empty(1, 511)
    elif bad == "kv_weight":
        values[17] = torch.empty(511, 5120, dtype=torch.float8_e4m3fn)
    elif bad == "kv_scale":
        values[18] = values[18].view(torch.uint8)
    elif bad == "slots_shape":
        values[19] = torch.empty(7, dtype=torch.int32)
    elif bad == "ranges_dtype":
        values[20] = values[20].float()
    elif bad == "length_dtype":
        options["seqused_gather_cmp_kv"] = torch.empty(8)
    elif bad == "length_shape":
        options["seqused_gather_cmp_kv"] = torch.empty(3, dtype=torch.int32)
    elif bad == "length_device":
        options["seqused_gather_cmp_kv"] = torch.empty(
            8, dtype=torch.int32, device="meta"
        )
    elif bad == "table_dtype":
        options["block_table"] = torch.empty(2, 3)
    elif bad == "query_lengths":
        options["cu_seqlens_qo"] = torch.empty(2, 2, dtype=torch.int32)
    elif bad == "metadata_type":
        options["sequence_metadata"] = object()
    elif bad == "cache_alias":
        values[7] = (
            values[8].view(torch.uint8).flatten()[: 9 * 33 * 544].view(9, 33, 1, 544)
        )
    with pytest.raises(ValueError):
        f.call(*values, **options)
    assert not f.programs and not f.allocations


@pytest.mark.parametrize("length_shape", [(8,), (2,)])
def test_continuous_live_gathered_cmp_length_and_bf16_input(continuous_host_entry, length_shape):
    f = continuous_host_entry
    lengths = torch.ones(length_shape, dtype=torch.int32)
    f.call(*f.inputs, seqused_gather_cmp_kv=lengths)
    lengths.zero_()
    f.call(*f.inputs, seqused_gather_cmp_kv=lengths)
    assert len(f.programs) == 1
    assert f.programs[0].specs[21].shape == length_shape
    inputs = list(f.inputs)
    inputs[0] = torch.ones(8, 5120, dtype=torch.bfloat16)
    inputs[1] = None
    f.call(*inputs, seqused_gather_cmp_kv=lengths)
    assert len(f.programs) == 2


def test_continuous_query_metadata_export_reuse_and_stale_source(continuous_host_entry):
    f = continuous_host_entry
    used = torch.tensor([3, 2], dtype=torch.int32)
    out, metadata = f.call(*f.inputs, seqused_q=used, return_sequence_metadata=True)
    assert out.shape == (8, 5120) and metadata.tokens == 8 and metadata.batches == 2
    metadata.validate(8, torch.device("cpu"))
    f.call(*f.inputs, sequence_metadata=metadata)
    assert len(f.programs) == 2
    used[0] = 1
    with pytest.raises(ValueError, match="stale"):
        f.call(*f.inputs, sequence_metadata=metadata)


@pytest.mark.parametrize("grid", [0, -1, True, 1.5])
def test_continuous_constructor_rejects_invalid_grid(continuous_host_entry, grid):
    with pytest.raises(ValueError, match="positive integer"):
        continuous_host_entry.cls(grid)


@pytest.mark.parametrize("dynamic_t", [False, True])
def test_continuous_superkernel_cache_and_context(continuous_host_entry, dynamic_t):
    f = continuous_host_entry
    f.call(*f.inputs, dynamic_t=dynamic_t)
    op = f.operators[28]
    for enabled in (True, False, True):
        op.run(*f.inputs, dynamic_t=dynamic_t, superkernel=enabled)
        f.call(*f.inputs, dynamic_t=dynamic_t, superkernel=enabled)
    assert [p.superkernel for p in f.programs] == [False, True]
    assert [len(p.calls) for p in f.programs] == [3, 4]
    assert f.policy.get() is None
    f.clear()
    assert all(p.closed for p in f.programs)


@pytest.mark.parametrize("value", [1, None, "false"])
def test_continuous_reject_invalid_superkernel(continuous_host_entry, value):
    f = continuous_host_entry
    with pytest.raises(ValueError, match="superkernel"):
        f.call(*f.inputs, superkernel=value)
    assert not f.allocations and not f.programs


def test_continuous_superkernel_requires_full_grid(continuous_host_entry):
    f = continuous_host_entry
    f.quota[0] = 32
    with pytest.raises(ValueError, match="SuperKernel requires grid=32"):
        f.call(*f.inputs, grid=28, superkernel=True)
    assert not f.allocations and not f.programs
    f.call(*f.inputs, grid=28)
    f.call(*f.inputs, superkernel=True)
    assert set(f.operators) == {28, 32}
    assert [p.superkernel for p in f.programs] == [False, True]


def test_continuous_superkernel_graph_contract(continuous_host_entry):
    f = continuous_host_entry
    op = torch.ops.cannbotdsl.mega_mla_continuous.default
    assert [
        arg.name for arg in op._schema.arguments
        if arg.alias_info is not None and arg.alias_info.is_write
    ] == ["win_kv"]
    inputs = [
        (t.view(torch.uint8) if t.dtype == torch.float8_e8m0fnu else t).to("meta")
        for t in f.inputs
    ]
    for quantized in (True, False):
        if not quantized:
            inputs[0] = inputs[0].to(torch.bfloat16)
            inputs[1] = None
        result = op(*inputs, grid=28, superkernel=True)
        assert result.shape == inputs[0].shape
        assert result.dtype == torch.bfloat16 and result.device == inputs[0].device


def test_continuous_superkernel_scale_bytes():
    from mega_mla.impl.mega_mla_continuous import _graph_scale

    raw = torch.arange(256, dtype=torch.uint8)
    scale = _graph_scale(raw)
    assert scale.dtype == torch.float8_e8m0fnu
    assert scale.data_ptr() == raw.data_ptr()
    assert torch.equal(scale.view(torch.uint8), raw)
    assert _graph_scale(scale) is scale and _graph_scale(None) is None


def test_continuous_compile_failure_can_retry_and_release(continuous_host_entry):
    f = continuous_host_entry
    f.fail_compile[0] = True
    with pytest.raises(RuntimeError, match="test compile failure"):
        f.call(*f.inputs, grid=28, superkernel=True)
    assert f.policy.get() is None
    assert not f.operators[28]._compiled
    f.fail_compile[0] = False
    f.call(*f.inputs, grid=28)
    assert len(f.programs) == 1
    f.clear()
    assert f.programs[0].closed


@pytest.mark.parametrize("entry", ["function_default", "function_explicit", "object"])
def test_continuous_public_entries_require_npu(continuous_host_entry, entry):
    import mega_mla.impl.mega_mla_continuous as continuous

    continuous.clear_caches()
    try:
        with pytest.raises(ValueError, match="NPU"):
            if entry == "object":
                continuous.MegaMlaContinuousOp(28).run(*continuous_host_entry.inputs)
            else:
                options = {} if entry == "function_default" else {"grid": 28}
                continuous.mega_mla_continuous(*continuous_host_entry.inputs, **options)
    finally:
        continuous.clear_caches()


# ============================================================================
# Independent CPU cache, projection and attention references
# ============================================================================

D = 512
FP8_DATA, FP8_SCALE, FP8_RECORD = 512, 32, 544
FP4_DATA, FP4_SCALE, FP4_RECORD = 256, 64, 320
_FP4_VALUES = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


def _e8m0_scale(
    x: torch.Tensor, qmax: float, group: int
) -> tuple[torch.Tensor, torch.Tensor]:
    amax = x.float().abs().reshape(*x.shape[:-1], D // group, group).amax(-1)
    exponent = torch.ceil(torch.log2(torch.clamp_min(amax / qmax, 1e-4)))
    exponent = exponent.clamp(-127, 127).to(torch.int32)
    scale = torch.exp2(exponent.float())
    return scale, (exponent + 127).to(torch.uint8)


def _pack_page(data: torch.Tensor, scale: torch.Tensor, record: int) -> torch.Tensor:
    blocks, page = data.shape[:2]
    return torch.cat((data, scale), -1).reshape(blocks, page, 1, record)


def quantize_fp8(x: torch.Tensor) -> torch.Tensor:
    """BF16/FP32 [..., 512] -> uint8 [..., 544], page-major planes."""
    if x.ndim != 4 or x.shape[-2:] != (1, D):
        raise ValueError("expected [blocks,page,1,512]")
    y = x.squeeze(-2).float()
    s, _ = _e8m0_scale(y, 448.0, 32)
    q = (y.reshape(*y.shape[:-1], 16, 32) / s[..., None]).clamp(-448, 448)
    data = q.reshape(*y.shape).to(torch.float8_e4m3fn).view(torch.uint8)
    return _pack_page(data, s.to(torch.bfloat16).view(torch.uint8), FP8_RECORD)


def quantize_fp4(x: torch.Tensor) -> torch.Tensor:
    """BF16/FP32 [..., 512] -> packed E2M1 and BF16 scale."""
    if x.ndim != 4 or x.shape[-2:] != (1, D):
        raise ValueError("expected [blocks,page,1,512]")
    y = x.squeeze(-2).float()
    s, _ = _e8m0_scale(y, 6.0, 16)
    v = (y.reshape(*y.shape[:-1], 32, 16) / s[..., None]).reshape(*y.shape)
    mag = _FP4_VALUES.to(v.device)
    dist = (v.abs().unsqueeze(-1) - mag).abs()
    min_dist = dist.amin(-1, keepdim=True)
    even = torch.arange(8, device=v.device) % 2 == 0
    code = (
        torch.where(dist == min_dist, torch.where(even, 0, 1), 2)
        .argmin(-1)
        .to(torch.uint8)
    )
    code |= torch.signbit(v).to(torch.uint8) << 3
    data = code[..., 0::2] | (code[..., 1::2] << 4)
    return _pack_page(data, s.to(torch.bfloat16).view(torch.uint8), FP4_RECORD)


def _planes(
    cache: torch.Tensor, data_bytes: int, scale_bytes: int
) -> tuple[torch.Tensor, torch.Tensor]:
    blocks, page, heads, record = cache.shape
    if heads != 1 or record != data_bytes + scale_bytes or cache.dtype != torch.uint8:
        raise ValueError("cache shape/dtype mismatch")
    rows = cache.reshape(blocks, page, record)
    return rows[..., :data_bytes], rows[..., data_bytes:]


def dequantize_fp8(cache: torch.Tensor) -> torch.Tensor:
    data, scales = _planes(cache, FP8_DATA, FP8_SCALE)
    v = data.view(torch.float8_e4m3fn).float().reshape(*data.shape[:2], 16, 32)
    s = scales.contiguous().view(torch.bfloat16).float()
    return (v * s[..., None]).reshape(*data.shape[:2], 1, D).to(torch.bfloat16)


def dequantize_fp4(cache: torch.Tensor) -> torch.Tensor:
    data, scales = _planes(cache, FP4_DATA, FP4_SCALE)
    codes = torch.empty((*data.shape[:2], D), dtype=torch.uint8, device=data.device)
    codes[..., 0::2] = data & 15
    codes[..., 1::2] = data >> 4
    mag = _FP4_VALUES.to(data.device)[(codes & 7).long()]
    v = torch.where((codes & 8) != 0, -mag, mag)
    s = scales.contiguous().view(torch.bfloat16).float()
    return (
        (v.reshape(*data.shape[:2], 32, 16) * s[..., None])
        .reshape(*data.shape[:2], 1, D)
        .to(torch.bfloat16)
    )


def physical_index(block: int, offset: int, page: int) -> int:
    if block < 0 or not 0 <= offset < page:
        raise ValueError("invalid block/offset")
    return block * page + offset


def _native_cache_tensor(value, padding, offset=0, device=None):
    """Build the caller's native allocation, with sentinel page gaps and prefix."""
    pages, rows, heads, record = value.shape
    assert heads == 1 and padding >= 0 and offset >= 0
    pitch = rows * record + padding
    backing = torch.full(
        (offset + pages * pitch + 64,),
        193,
        dtype=torch.uint8,
        device=value.device if device is None else device,
    )
    view = backing.as_strided(
        (pages, rows, 1, record), (pitch, record, record, 1), offset
    )
    view.copy_(value.to(view.device))
    return view, backing


def _assert_cache_padding(view, backing):
    actual = backing.cpu()
    padding = torch.ones(actual.numel(), dtype=torch.bool)
    for page in range(view.shape[0]):
        begin = view.storage_offset() + page * view.stride(0)
        padding[begin:begin + view.shape[1] * view.shape[3]] = False
    assert torch.all(actual[padding] == 193), "cache padding or prefix was overwritten"


def valid_cmp_indices(indices, lengths=None):
    valid = indices >= 0
    if lengths is not None:
        expanded = lengths.repeat_interleave(indices.shape[0] // lengths.numel())
        valid &= torch.arange(indices.shape[1])[None, :] < expanded[:, None]
    return valid


def decode_selected_cmp(cache, indices, lengths=None):
    valid = valid_cmp_indices(indices, lengths)
    result = torch.zeros((*indices.shape, 512), dtype=torch.bfloat16)
    if not valid.any():
        return result
    records = cache.reshape(-1, 320)[indices[valid].long()]
    packed = records[:, :256].to(torch.int32)
    codes = torch.stack((packed & 15, packed >> 4), -1).reshape(-1, 512)
    magnitude = codes & 7
    # E2M1 finite magnitudes, derived from exponent/mantissa instead of a LUT.
    absolute = torch.where(
        magnitude < 2,
        magnitude.float() * 0.5,
        (1.0 + (magnitude & 1).float() * 0.5)
        * torch.exp2((magnitude >> 1).float() - 1.0),
    )
    values = torch.where((codes & 8) != 0, -absolute, absolute)
    scales = records[:, 256:].contiguous().view(torch.bfloat16).float()
    result[valid] = (
        (values.reshape(-1, 32, 16) * scales[:, :, None])
        .reshape(-1, 512)
        .to(torch.bfloat16)
    )
    return result


def _mx_round(x):
    """Independent CPU projection quantization: exponent bits, groups of 32."""
    import torch

    grouped = x.float().reshape(*x.shape[:-1], -1, 32)
    amax = grouped.abs().amax(-1)
    # For finite positive FP32, these are the biased exponent bits; zero=0.
    biased = torch.where(amax > 0, torch.floor(torch.log2(amax)) + 127, 0)
    exponent = (biased - 8).clamp_min(0) - 127
    scale = torch.exp2(exponent)
    q = (grouped / scale[..., None]).clamp(-448, 448).to(torch.float8_e4m3fn)
    return (q.float() * scale[..., None]).reshape_as(x)


def _rope_cpu(x, cos, sin):
    import torch

    y = x.float().clone()
    even, odd = y[..., -64::2].clone(), y[..., -63::2].clone()
    y[..., -64::2] = even * cos - odd * sin
    y[..., -63::2] = even * sin + odd * cos
    return y.to(torch.bfloat16)


def _rms_reference(accumulator, gamma):
    """Round the completed FP32 projection to BF16 before FP32 RMS math."""
    import torch

    rounded = accumulator.to(torch.bfloat16).float()
    return (
        rounded * torch.rsqrt(rounded.square().mean(-1, keepdim=True) + 1e-20) * gamma
    )


def _attention_reference(q, gathered, invalid, sink):
    import torch

    if gathered.shape[1] == 0:
        return torch.zeros_like(q, dtype=torch.bfloat16)
    score = (q.float() @ gathered.float().transpose(1, 2)).masked_fill(
        invalid[:, None, :], -1.7e38
    )
    maximum = torch.maximum(score.amax(-1, keepdim=True), sink[:, :, None])
    exp = torch.exp(score - maximum)
    prob = (
        exp / (exp.sum(-1, keepdim=True) + torch.exp(sink[:, :, None] - maximum))
    ).to(torch.bfloat16)
    return (prob.float() @ gathered.float()).to(torch.bfloat16)


# ============================================================================
# Independent CPU sequence and page-table references
# ============================================================================


def filter_sequences(
    indices_in_kvcache,
    extra_indices_in_kvcache,
    slot,
    page_size,
    win_pages,
    cmp_pages,
    *,
    cu_seqlens_qo=None,
    seqused_q=None,
    cache_seqlens=None,
    extra_cache_seqlens=None,
    block_table=None,
    extra_block_table=None,
    topk_length=None,
    extra_topk_length=None,
    compressed_page_size=None,
):
    t = slot.numel()
    if cu_seqlens_qo is not None:
        spans = cu_seqlens_qo.tolist()
        batches = len(spans) - 1
    else:
        first = next(
            v
            for v in (seqused_q, cache_seqlens, extra_cache_seqlens, block_table)
            if v is not None
        )
        batches = first.shape[0]
        spans = [b * (t // batches) for b in range(batches + 1)]
    outputs = [
        torch.full_like(indices_in_kvcache, -1),
        torch.full_like(extra_indices_in_kvcache, -1),
    ]
    safe_slot = torch.full_like(slot, -1)
    routes = (
        (
            indices_in_kvcache,
            block_table,
            cache_seqlens,
            topk_length,
            win_pages,
            page_size,
        ),
        (
            extra_indices_in_kvcache,
            extra_block_table,
            extra_cache_seqlens,
            extra_topk_length,
            cmp_pages,
            page_size if compressed_page_size is None else compressed_page_size,
        ),
    )
    for b, (start, stop) in enumerate(zip(spans, spans[1:])):
        active = stop - start if seqused_q is None else int(seqused_q[b])
        active = max(0, min(active, stop - start))
        for row in range(start, start + active):
            s = int(slot[row])
            if page_size <= s < win_pages * page_size:
                safe_slot[row] = s
            for out, (idx, table, used, topk, pages, route_page_size) in zip(
                outputs, routes
            ):
                n = (
                    idx.shape[1]
                    if topk is None
                    else int(topk[row if topk.numel() == t else b])
                )
                n = max(0, min(n, idx.shape[1]))
                capacity = (
                    pages if table is None else table.shape[1]
                ) * route_page_size
                limit = (
                    capacity if used is None else max(0, min(int(used[b]), capacity))
                )
                logical = idx[row, :n].long()
                valid = (logical >= 0) & (logical < limit)
                cols = torch.arange(n)[valid]
                logical = logical[valid]
                if table is None:
                    out[row, cols] = logical.to(torch.int32)
                else:
                    physical_pages = table[b, logical // route_page_size].long()
                    valid_pages = (physical_pages >= 0) & (physical_pages < pages)
                    out[row, cols[valid_pages]] = (
                        physical_pages[valid_pages] * route_page_size
                        + logical[valid_pages] % route_page_size
                    ).to(torch.int32)
    return *outputs, safe_slot


def query_metadata_reference(tokens, cu_seqlens_qo, seqused_q):
    spans = cu_seqlens_qo.tolist()
    result = torch.empty(tokens, 8, dtype=torch.int32)
    for batch, (start, end) in enumerate(zip(spans, spans[1:])):
        used = (
            end - start
            if seqused_q is None
            else max(0, min(int(seqused_q[batch]), end - start))
        )
        for row in range(start, end):
            result[row] = torch.tensor(
                [
                    batch,
                    start,
                    end - start,
                    used,
                    row - start,
                    int(row - start < used),
                    0,
                    0,
                ]
            )
    return result


# ============================================================================
# Shared CPU fixture
# ============================================================================


@pytest.fixture(autouse=True)
def _restore_torch_threads():
    previous = torch.get_num_threads()
    try:
        yield
    finally:
        if torch.get_num_threads() != previous:
            torch.set_num_threads(previous)


@pytest.fixture
def business(monkeypatch):
    # The CPU test cannot query NPU private formats. Everything else, including
    # tensor shape/dtype/views/allocation/alias checks, uses actual PyTorch.
    monkeypatch.setattr(public, "_validate_nz_weight", lambda *_: None)
    op = SimpleNamespace(
        mode="attn",
        dynamic_shapes=True,
        rope_dim=64,
        grid=28,
        page_size=128,
        win_len=128,
        tokens=None,
        expected_k=None,
        heads=16,
    )
    t = 8
    args = dict(
        hidden_states=torch.empty(t, 5120, dtype=torch.bfloat16),
        query_norm_weight=torch.empty(1, 1280),
        kv_norm_weight=torch.empty(1, 512),
        query_down_proj_weight=torch.empty(1280, 5120, dtype=torch.float8_e4m3fn),
        kv_proj_weight=torch.empty(512, 5120, dtype=torch.float8_e4m3fn),
        query_up_proj_weight=torch.empty(8192, 1280, dtype=torch.float8_e4m3fn),
        query_down_proj_scale=torch.empty(1280, 80, 2, dtype=torch.float8_e8m0fnu),
        kv_proj_scale=torch.empty(512, 80, 2, dtype=torch.float8_e8m0fnu),
        query_up_proj_scale=torch.empty(8192, 20, 2, dtype=torch.float8_e8m0fnu),
        k_cache=torch.zeros(2, 128, 1, 544, dtype=torch.uint8),
        extra_k_cache=torch.zeros(5, 128, 1, 320, dtype=torch.uint8),
        indices_in_kvcache=torch.zeros(t, 128, dtype=torch.int32),
        extra_indices_in_kvcache=torch.zeros(t, 512, dtype=torch.int32),
        attn_sink=torch.empty(1, 16),
        rope_cos=torch.empty(t, 32),
        rope_sin=torch.empty(t, 32),
        window_cache_slots=torch.empty(t, dtype=torch.int32),
    )
    return op, args


# ============================================================================
# Memory pressure before each benchmark target
# ============================================================================


class BenchmarkCachePressure:
    """Apply unrelated ReduceSum read pressure; not a hardware cache flush."""

    def __init__(self, size_mib=256):
        if size_mib <= 0:
            raise ValueError("cache pressure size must be positive")
        self.size_mib = size_mib
        self.buffer = torch.ones(
            size_mib * 1024 * 1024 // 4, dtype=torch.float32, device="npu"
        )
        self.reduced = torch.empty((), dtype=torch.float32, device="npu")
        torch.npu.synchronize()

    def apply(self):
        torch.sum(self.buffer, dim=0, out=self.reduced)
        # Complete pressure before the target so target task time excludes it.
        torch.npu.synchronize()


# ============================================================================
# Lazy device probes
# ============================================================================


@lru_cache(maxsize=1)
def _device_probes():
    """Load DSL probe definitions only when an AOT/NPU case needs them."""
    global \
        MemLoc, \
        Tensor, \
        dtypes, \
        tile_slice, \
        vec_sync_all, \
        Buffer, \
        host, \
        kernel, \
        get_block_idx, \
        get_block_num, \
        get_subblock_id, \
        mem_copy, \
        vec_store_bypass, \
        vf, \
        MegaMlaKernel, \
        Fp4CacheDecoder, \
        Fp8CacheDecoder
    global CacheByteOffsetPlan, is_aic
    from cannbotdsl import MemLoc, Tensor, dtypes, tile_slice, vec_sync_all
    from cannbotdsl import is_aic
    from mega_mla.impl.sparse_mla_attention import CacheByteOffsetPlan

    from cannbotdsl import make_layout
    from cannbotdsl.buffer import Buffer

    from cannbotdsl.lang import host, kernel
    from cannbotdsl.lang.vf import vf

    from cannbotdsl.ops.arch import get_block_idx, get_block_num, get_subblock_id

    from cannbotdsl.ops.memcpy import mem_copy

    from cannbotdsl.ops.scalar import vec_store_bypass

    from mega_mla.impl.mega_mla_kernel import MegaMlaKernel

    from mega_mla.impl.cache_decode import Fp4CacheDecoder, Fp8CacheDecoder

    from mega_mla.impl.sparse_mla_attention import MqsmlaKernel as MainlineMlaCore, SparseMlaAttention
    from mega_mla.impl.attention_pipeline import _SplitKvAttention, _SplitKvAttentionMerge
    from cannbotdsl import global_sync_all
    from cannbotdsl.ops.sync import onchip_rewind

    class OnlineAttentionProbe:
        def __init__(self, grid):
            self.grid = grid

        @kernel
        def online_attention(
            self,
            q: Tensor,
            win: Tensor,
            cmp: Tensor,
            wi: Tensor,
            ci: Tensor,
            sink: Tensor,
            out: Tensor,
            partial: Tensor,
            stats: Tensor,
            zero: Tensor,
        ):
            tokens, heads = q.shape[0], q.shape[1]
            engine = _SplitKvAttention(
                tokens, heads, 1, wi.shape[1] + ci.shape[1], wi.shape[1]
            )
            engine.run(
                q,
                win.flatten(1, 2),
                cmp.flatten(1, 2),
                wi,
                ci,
                sink,
                partial,
                stats,
                get_block_idx(),
                zero,
            )
            vec_sync_all()
            global_sync_all(flag_ids=(0, 1, 2))
            onchip_rewind(reset_sync_id=True)
            merge = _SplitKvAttentionMerge(heads, tokens, 1, self.grid * 2)
            for row in range(
                get_block_idx() * 2 + get_subblock_id(),
                tokens * heads // merge.rows,
                self.grid * 2,
            ):
                merge.run(partial, stats, out, row)

        @host
        def run(self, q, win, cmp, wi, ci, sink, out, partial, stats, zero):
            self.online_attention[self.grid](
                q, win, cmp, wi, ci, sink, out, partial, stats, zero
            )

    class WindowCacheScaleProbe:
        def __init__(self):
            self.core = MegaMlaKernel(640, 128, 128, tokens=8, grid=32)

        @kernel
        def probe_window_cache_scales(self, x: Tensor, data: Tensor, scale: Tensor):
            x_ub = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((1, 512)))
            data_ub = Buffer(MemLoc.UB, dtypes.int8, make_layout((1, 512)))
            scale_ub = Buffer(MemLoc.UB, dtypes.int16, make_layout((1, 16)))
            for row in range(get_block_idx(), x.shape[0], get_block_num()):
                mem_copy(x_ub, tile_slice(x, (1, 512), (row, 0)))
                vec_sync_all()
                with vf(mode="simd"):
                    self.core._quantize_window_cache_row_vf(x_ub, data_ub, scale_ub)
                vec_sync_all()
                mem_copy(tile_slice(data, (1, 64), (row, 0)), data_ub[0:1, 0:64])
                mem_copy(tile_slice(scale, (1, 2), (row, 0)), scale_ub[0:1, 0:2])

        @host
        def run(self, x, data, scale):
            self.probe_window_cache_scales[64](x, data, scale)

    class WindowCacheRecordProbe:
        def __init__(self):
            self.core = MegaMlaKernel(640, 128, 128, tokens=8, grid=32)

        @kernel
        def probe_window_cache_records(
            self, x: Tensor, cache_bytes: Tensor, cache_words: Tensor
        ):
            x_ub = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((1, 512)))
            data_ub = Buffer(MemLoc.UB, dtypes.int8, make_layout((1, 512)))
            scale_ub = Buffer(MemLoc.UB, dtypes.int16, make_layout((1, 16)))
            for row in range(x.shape[0]):
                mem_copy(x_ub, tile_slice(x, (1, 512), (row, 0)))
                vec_sync_all()
                with vf(mode="simd"):
                    self.core._quantize_window_cache_row_vf(x_ub, data_ub, scale_ub)
                vec_sync_all()
                mem_copy(cache_bytes[0:1, row * 544:row * 544 + 512], data_ub)
                mem_copy(
                    cache_bytes[0:1, row * 544 + 512:row * 544 + 544],
                    scale_ub.view(dtypes.int8),
                )

        @host
        def run(self, x, cache_bytes, cache_words):
            self.probe_window_cache_records[1](x, cache_bytes, cache_words)

        @kernel
        def probe_native_window_decode(self, src: Tensor, dst: Tensor):
            raw = Buffer(MemLoc.UB, dtypes.int8, make_layout((16, 800)))
            out = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((16, 512)))
            mem_copy(raw[0:16, 0:544], src.view(dtypes.int8))
            vec_sync_all()
            for row in range(16):
                Fp8CacheDecoder().decode(raw, out, row, 0)
            vec_sync_all()
            mem_copy(dst, out)

        @host
        def run_decode(self, src, dst):
            self.probe_native_window_decode[1](src, dst)

    class CompressedCacheDecodeProbe:
        def __init__(self, unroll):
            self.decoder = Fp4CacheDecoder(unroll)

        @kernel
        def probe_compressed_cache_decode(self, src: Tensor, dst: Tensor):
            raw = Buffer(MemLoc.UB, dtypes.uint8, make_layout((1, 320)))
            out = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((1, 512)))
            for row in range(get_block_idx(), src.shape[0], get_block_num()):
                mem_copy(raw, tile_slice(src, (1, 320), (row, 0)))
                vec_sync_all()
                self.decoder.decode(raw, out, 0)
                vec_sync_all()
                mem_copy(tile_slice(dst, (1, 512), (row, 0)), out)
                vec_sync_all()

        @host
        def run(self, src, dst):
            self.probe_compressed_cache_decode[1](src, dst)

    class MainlineCacheDecodeProbe:
        _antiquant_vf_fp8_g32 = MainlineMlaCore._antiquant_vf_fp8_g32
        _antiquant_vf_fp4_g16 = MainlineMlaCore._antiquant_vf_fp4_g16
        _v0_store = MainlineMlaCore._v0_store

        def __init__(self, compressed):
            self.compressed = compressed

        @kernel
        def probe_mainline_cache_decode(self, src: Tensor, dst: Tensor):
            raw = Buffer(MemLoc.UB, dtypes.uint8, make_layout((16, 544)))
            out = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((32, 17, 16)))
            mem_copy(raw[0:16, 0:src.shape[1]], src)
            vec_sync_all()
            if self.compressed:
                self._antiquant_vf_fp4_g16(raw, out)
            else:
                self._antiquant_vf_fp8_g32(raw, out)
            vec_sync_all()
            mem_copy(dst, out)

        @host
        def run(self, src, dst):
            self.probe_mainline_cache_decode[1](src, dst)

    class CacheByteOffsetPlanProbe:
        @kernel
        def probe_cache_byte_offset_plan(self, wi: Tensor, ci: Tensor, dst: Tensor):
            if is_aic():
                # Force a mixed Cube/Vector launch, as in the real prologue.
                # An AIV-only probe has no paired subblock1 and tests half a row.
                cube_l1 = Buffer(MemLoc.L1, dtypes.int32, make_layout((1, 128)))
                mem_copy(cube_l1, wi[0:1, 0:128])
            else:
                plan = CacheByteOffsetPlan()
                plan.prepare(wi, ci, dst, wi.shape[0], 28)
                for step in range((wi.shape[0] + 27) // 28):
                    plan.run_row(step)
                vec_sync_all()

        @host
        def run(self, wi, ci, dst):
            self.probe_cache_byte_offset_plan[28](wi, ci, dst)

    class MainlineAttentionProbe:
        def __init__(self, ordered=False):
            self.ordered = ordered

        @kernel
        def probe_mainline_attention(
            self,
            q: Tensor,
            win: Tensor,
            cmp: Tensor,
            wi: Tensor,
            ci: Tensor,
            sink: Tensor,
            zero: Tensor,
            out: Tensor,
        ):
            core = SparseMlaAttention(64, 32, 128, True, self.ordered)
            core.run(
                q, win.flatten(1, 2), cmp.flatten(1, 2), wi, ci, sink, out, zero, 96, 28
            )

        @host
        def run(self, q, win, cmp, wi, ci, sink, zero, out):
            self.probe_mainline_attention[28](q, win, cmp, wi, ci, sink, zero, out)

    class QueryProjectionRopeTileProbe:
        _round_query_projection_tile = MegaMlaKernel._round_query_projection_tile
        _scale_query_projection_tile = MegaMlaKernel._scale_query_projection_tile
        _rope_scale_query_projection_tile = (
            MegaMlaKernel._rope_scale_query_projection_tile
        )

        def __init__(self, rotary):
            self.rotary = rotary

        @kernel
        def probe_query_projection_rope_tile(
            self, src: Tensor, co: Tensor, si: Tensor, dst: Tensor
        ):
            if get_subblock_id() == 0:
                raw = Buffer(MemLoc.UB, dtypes.float32, make_layout((48, 256)))
                rounded = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((48, 256)))
                tail = Buffer(MemLoc.UB, dtypes.float32, make_layout((48, 64)))
                cos = Buffer(MemLoc.UB, dtypes.float32, make_layout((48, 32)))
                sin = Buffer(MemLoc.UB, dtypes.float32, make_layout((48, 32)))
                rotary = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((48, 64)))
                result = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((48, 256)))
                mem_copy(raw, src)
                mem_copy(cos, co[0:48, 0:32])
                mem_copy(sin, si[0:48, 0:32])
                self._round_query_projection_tile(raw, rounded)
                if self.rotary:
                    self._rope_scale_query_projection_tile(
                        rounded, tail, cos, sin, rotary, result
                    )
                else:
                    self._scale_query_projection_tile(rounded, result)
                mem_copy(dst, result)

        @host
        def run(self, src, co, si, dst):
            self.probe_query_projection_rope_tile[1](src, co, si, dst)

    class AttentionSequenceRouteProbe:
        """Exercise both route widths without projection/attention workspaces."""

        def __init__(
            self, config, cmp_len, grid, win_pages=4, cmp_pages=84, grouped=False
        ):
            from mega_mla.impl.attention_sequence_filter import AttentionSequenceFilter

            self.filter = AttentionSequenceFilter(config, 128, 128, cmp_len)
            self.grid, self.win_pages, self.cmp_pages = grid, win_pages, cmp_pages
            self.grouped = grouped

        @kernel
        def probe_attention_sequence_routes(
            self,
            wi: Tensor,
            ci: Tensor,
            wl: Tensor,
            cl: Tensor,
            wt: Tensor,
            ct: Tensor,
            cq: Tensor,
            uq: Tensor,
            uw: Tensor,
            uc: Tensor,
            slots: Tensor,
            wo: Tensor,
            co: Tensor,
            so: Tensor,
            meta: Tensor,
        ):
            if self.grouped:
                self.filter.run_grouped(
                    wi,
                    ci,
                    wl,
                    cl,
                    wt,
                    ct,
                    cq,
                    uq,
                    uw,
                    uc,
                    slots,
                    wo,
                    co,
                    so,
                    get_block_idx(),
                    self.grid,
                    self.win_pages,
                    self.cmp_pages,
                )
            else:
                self.filter.run(
                    wi,
                    ci,
                    wl,
                    cl,
                    wt,
                    ct,
                    cq,
                    uq,
                    uw,
                    uc,
                    slots,
                    wo,
                    co,
                    so,
                    get_block_idx(),
                    get_block_num(),
                    self.win_pages,
                    self.cmp_pages,
                    meta,
                )

        @host
        def run(self, wi, ci, wl, cl, wt, ct, cq, uq, uw, uc, slots, wo, co, so, meta):
            self.probe_attention_sequence_routes[self.grid](
                wi, ci, wl, cl, wt, ct, cq, uq, uw, uc, slots, wo, co, so, meta
            )

    return SimpleNamespace(
        WindowCacheScaleProbe=WindowCacheScaleProbe,
        WindowCacheRecordProbe=WindowCacheRecordProbe,
        CompressedCacheDecodeProbe=CompressedCacheDecodeProbe,
        MainlineCacheDecodeProbe=MainlineCacheDecodeProbe,
        MainlineAttentionProbe=MainlineAttentionProbe,
        CacheByteOffsetPlanProbe=CacheByteOffsetPlanProbe,
        QueryProjectionRopeTileProbe=QueryProjectionRopeTileProbe,
        AttentionSequenceRouteProbe=AttentionSequenceRouteProbe,
        OnlineAttentionProbe=OnlineAttentionProbe,
    )


# ============================================================================
# Public inputs, outputs and workspace contracts
# ============================================================================


def test_private_mapping_and_storage_aliases(business):
    op, values = business
    args, out = public.prepare_attention_arguments(op, **values)
    assert len(args) == 27
    for slot, name in enumerate(
        (
            "hidden_states",
            "query_norm_weight",
            "kv_norm_weight",
            "query_down_proj_weight",
            "kv_proj_weight",
            "query_up_proj_weight",
            "query_down_proj_scale",
            "kv_proj_scale",
            "query_up_proj_scale",
            "k_cache",
            "extra_k_cache",
            "indices_in_kvcache",
            "extra_indices_in_kvcache",
            "attn_sink",
            "rope_cos",
            "rope_sin",
            "window_cache_slots",
        )
    ):
        assert args[slot] is values[name]
    assert args[21] is out and out.shape == (8, 16, 512)
    assert args[22] is op._workspace_storage and args[22].dtype == torch.float32
    root = args[22].untyped_storage().data_ptr()
    for alias, dtype in zip(
        args[22:27],
        (
            torch.float32,
            torch.bfloat16,
            torch.float8_e4m3fn,
            torch.float8_e8m0fnu,
            torch.int32,
        ),
    ):
        assert alias.dtype == dtype and alias.data_ptr() == root
        assert alias.numel() * alias.element_size() == op._workspace_layout.nbytes
    for name, shape, dtype, offset, size in op._workspace_layout.regions:
        view = op._workspace[name]
        assert view.untyped_storage().data_ptr() == root
        assert view.data_ptr() == root + offset
        assert tuple(view.shape) == shape and view.numel() * view.element_size() == size
        assert (
            offset % 512 == 0
            and offset + size <= args[22].numel() * args[22].element_size()
        )
    assert op._workspace["qr"].dtype == op._workspace["kv"].dtype == torch.float32
    assert op._workspace["zero"].shape == (1, 512)
    assert op._workspace["zero"].dtype == torch.bfloat16
    assert out.untyped_storage().data_ptr() != root


@pytest.mark.parametrize("shape", [(8, 160), (8, 80, 2)])
def test_prequantized_input_preserves_workspace_and_storage(business, shape):
    op, values = business
    public.prepare_attention_arguments(op, **values)
    size = op._workspace_layout.nbytes
    workspace = _byte_workspace(size)
    values["hidden_states"] = values["hidden_states"].to(torch.float8_e4m3fn)
    scale = torch.full(shape, 127, dtype=torch.uint8).view(torch.float8_e8m0fnu)
    args, _ = public.prepare_attention_arguments(
        op, **values, hidden_states_scale=scale, workspace=workspace
    )
    assert args[0] is values["hidden_states"]
    assert op._workspace_layout.nbytes == size
    assert args[22].data_ptr() == workspace.data_ptr()
    assert torch.equal(
        scale.view(torch.uint8), torch.full(shape, 127, dtype=torch.uint8)
    )


@pytest.mark.parametrize(
    "bad", ["missing", "bf16", "dtype", "shape", "stride", "device", "type", "overlap"]
)
def test_prequantized_input_rejected_before_launch(business, bad):
    op, values = business
    public.prepare_attention_arguments(op, **values)
    workspace = _byte_workspace(op._workspace_layout.nbytes)
    if bad != "bf16":
        values["hidden_states"] = values["hidden_states"].to(torch.float8_e4m3fn)
    scale = torch.empty((8, 80, 2), dtype=torch.float8_e8m0fnu)
    if bad == "missing":
        scale = None
    elif bad == "dtype":
        scale = torch.empty((8, 80, 2))
    elif bad == "shape":
        scale = scale[:, :-1].contiguous()
    elif bad == "stride":
        scale = torch.empty((160, 8), dtype=torch.float8_e8m0fnu).t()
    elif bad == "device":
        scale = torch.empty((8, 80, 2), dtype=torch.float8_e8m0fnu, device="meta")
    elif bad == "type":
        scale = 1
    elif bad == "overlap":
        scale = workspace[: 8 * 160].view(torch.float8_e8m0fnu).view(8, 80, 2)
    with pytest.raises(ValueError):
        public.prepare_attention_arguments(
            op, **values, hidden_states_scale=scale, workspace=workspace
        )


def _byte_workspace(nbytes, device="cpu"):
    storage = torch.empty(nbytes + 511, dtype=torch.uint8, device=device)
    offset = -storage.data_ptr() % 512
    return storage[offset:offset + nbytes]


def test_reuse_and_independent_outputs(business):
    op, values = business
    nbytes = public.get_workspace_size(8, 16, 640, 5, grid=28)
    workspace = _byte_workspace(nbytes)
    first, out0 = public.prepare_attention_arguments(op, **values, workspace=workspace)
    ptrs = {name: v.data_ptr() for name, v in op._workspace.items()}
    second, out1 = public.prepare_attention_arguments(op, **values, workspace=workspace)
    assert ptrs == {name: v.data_ptr() for name, v in op._workspace.items()}
    assert out0.data_ptr() != out1.data_ptr()
    assert first[22].data_ptr() == second[22].data_ptr() == workspace.data_ptr()
    _, result = public.prepare_attention_arguments(
        op, **values, out=out0, workspace=workspace
    )
    assert result is out0


@pytest.mark.parametrize("strategy", ["auto", "indexed", "predecode"])
@pytest.mark.parametrize("seqlens", [False, True])
def test_workspace_size_binding_and_no_default_reuse(business, strategy, seqlens):
    op, values = business
    op.cmp_decode_strategy = strategy
    options = dict(seqused_q=torch.full((2,), 4, dtype=torch.int32)) if seqlens else {}
    nbytes = public.get_workspace_size(
        8, 16, 640, 5, grid=28, cmp_decode_strategy=strategy, has_seqlens=seqlens
    )
    workspace = _byte_workspace(nbytes + 512)
    args, out = public.prepare_attention_arguments(
        op, **values, **options, workspace=workspace
    )
    assert op._workspace_layout.nbytes == nbytes
    assert (
        args[22].data_ptr() == workspace.data_ptr() and args[22].numel() * 4 == nbytes
    )
    first, _ = public.prepare_attention_arguments(op, **values, **options)
    second, _ = public.prepare_attention_arguments(op, **values, **options)
    assert first[22].data_ptr() != second[22].data_ptr()
    assert first[22].data_ptr() != workspace.data_ptr()


@pytest.mark.parametrize(
    "bad",
    ["short", "dtype", "rank", "stride", "alignment", "device", "object", "overlap"],
)
def test_caller_workspace_rejected_before_launch(business, bad):
    op, values = business
    nbytes = public.get_workspace_size(8, 16, 640, 5, grid=28)
    workspace = _byte_workspace(nbytes + 512)
    if bad == "short":
        workspace = workspace[: nbytes - 1]
    elif bad == "dtype":
        workspace = workspace.view(torch.float32)
    elif bad == "rank":
        workspace = workspace.view(2, -1)
    elif bad == "stride":
        workspace = _byte_workspace(nbytes * 2)[::2]
    elif bad == "alignment":
        workspace = workspace[1:]
    elif bad == "device":
        workspace = torch.empty(nbytes, dtype=torch.uint8, device="meta")
    elif bad == "object":
        workspace = object()
    elif bad == "overlap":
        values["extra_k_cache"] = workspace[: 5 * 128 * 320].view(5, 128, 1, 320)
    with pytest.raises(ValueError, match="workspace"):
        public.prepare_attention_arguments(op, **values, workspace=workspace)


def test_public_workspace_query_and_disjoint_views(business):
    from mega_mla import get_workspace_size

    op, values = business
    size = get_workspace_size(8, 16, 640, 5, grid=28)
    backing = _byte_workspace(size + 8 * 16 * 512 * 2)
    out = backing[size:].view(torch.bfloat16).view(8, 16, 512)
    args, result = public.prepare_attention_arguments(
        op, **values, workspace=backing[:size], out=out, workspace_views=False
    )
    assert result is out and args[22].data_ptr() == backing.data_ptr()
    assert op._workspace is None


@pytest.mark.parametrize("target", ["out", "k_cache"])
def test_writable_inputs_cannot_alias_read_only_cache(business, target):
    op, values = business
    backing = values["extra_k_cache"].flatten()
    if target == "out":
        values["out"] = backing[:8 * 16 * 512 * 2].view(torch.bfloat16).view(8, 16, 512)
    else:
        values["k_cache"] = backing[:2 * 128 * 544].view(2, 128, 1, 544)
    with pytest.raises(ValueError, match="overlap"):
        public.prepare_attention_arguments(op, **values)


def test_geometry_changes_reallocate(business):
    op, values = business
    public.prepare_attention_arguments(op, **values)
    old_work = op._workspace
    values["extra_indices_in_kvcache"] = torch.zeros(8, 640, dtype=torch.int32)
    args, _ = public.prepare_attention_arguments(op, **values)
    assert op._workspace is not old_work and op._workspace["seq_cmp_idx"].shape == (
        8,
        640,
    )
    old_work = op._workspace
    values["extra_k_cache"] = torch.zeros(6, 128, 1, 320, dtype=torch.uint8)
    args, _ = public.prepare_attention_arguments(op, **values)
    assert op._workspace is not old_work and op._workspace["cmp_dec"].shape == (
        6,
        128,
        512,
    )


@pytest.mark.parametrize(
    "name,shape,dtype",
    [
        ("rope_cos", (8, 64), torch.float32),
        ("rope_sin", (8, 64), torch.float32),
        ("rope_cos", (7, 32), torch.float32),
        ("rope_sin", (8, 32), torch.bfloat16),
        ("k_cache", (2, 128, 1, 512), torch.uint8),
        ("extra_k_cache", (5, 128, 1, 320), torch.int8),
        ("indices_in_kvcache", (8, 64), torch.int32),
        ("extra_indices_in_kvcache", (8, 511), torch.int32),
        ("attn_sink", (1, 64), torch.float32),
        ("window_cache_slots", (7,), torch.int32),
        ("query_down_proj_weight", (1280, 5120), torch.int8),
        ("kv_proj_weight", (512, 5120), torch.int8),
        ("query_up_proj_weight", (8192, 1280), torch.int8),
    ],
)
def test_bad_inputs_rejected_before_workspace(business, name, shape, dtype):
    op, values = business
    values[name] = torch.empty(shape, dtype=dtype)
    with pytest.raises(ValueError):
        public.prepare_attention_arguments(op, **values)
    assert not hasattr(op, "_workspace")


@pytest.mark.parametrize("compressed_page_size", [64, 128])
@pytest.mark.parametrize("strategy", ["predecode", "indexed"])
@pytest.mark.parametrize(
    "window_padding,compressed_padding,offset", [(0, 0, 0), (64, 96, 64), (32, 17, 128)]
)
def test_native_cache_layout_preserved(
    business, compressed_page_size, strategy, window_padding, compressed_padding, offset
):
    op, values = business
    op.cmp_decode_strategy = strategy
    win, win_backing = _native_cache_tensor(values["k_cache"], window_padding, offset)
    cmp, cmp_backing = _native_cache_tensor(
        torch.zeros(5, compressed_page_size, 1, 320, dtype=torch.uint8),
        compressed_padding,
        offset,
    )
    values["k_cache"], values["extra_k_cache"] = win, cmp
    args, _ = public.prepare_attention_arguments(op, **values)
    assert args[9] is win and args[10] is cmp
    expected = (1, 1, 512) if strategy == "indexed" else (5, compressed_page_size, 512)
    assert op._workspace["cmp_dec"].shape == expected
    _assert_cache_padding(win, win_backing)
    _assert_cache_padding(cmp, cmp_backing)


@pytest.mark.parametrize("field", ["k_cache", "extra_k_cache"])
@pytest.mark.parametrize("kind", ["overlap", "row_gap", "record_gap", "zero_rows"])
def test_native_cache_rejects_unsupported_layout_before_allocation(
    business, field, kind
):
    op, values = business
    value = values[field]
    pages, rows, _, record = value.shape
    if kind == "zero_rows":
        bad = torch.empty(pages, 0, 1, record, dtype=torch.uint8)
    else:
        stride = (
            (rows * record - record, record, record, 1)
            if kind == "overlap"
            else (
                (rows * (record + 32), record + 32, record, 1)
                if kind == "row_gap"
                else (rows * record * 2, record * 2, record * 2, 2)
            )
        )
        bad = torch.empty(
            pages * rows * (record + 32) * 2, dtype=torch.uint8
        ).as_strided(value.shape, stride)
    values[field] = bad
    with pytest.raises(ValueError):
        public.prepare_attention_arguments(op, **values)
    assert not hasattr(op, "_workspace_storage")


def test_native_compressed_page_size_switches_workspace(business):
    op, values = business
    op.cmp_decode_strategy = "predecode"
    public.prepare_attention_arguments(op, **values)
    prior = op._workspace_storage
    values["extra_k_cache"] = torch.zeros(5, 64, 1, 320, dtype=torch.uint8)
    public.prepare_attention_arguments(op, **values)
    assert op._workspace_storage is not prior
    assert op._workspace["cmp_dec"].shape == (5, 64, 512)


def test_noncontiguous_coefficients_rejected(business):
    op, values = business
    values["rope_cos"] = torch.empty(8, 64)[:, ::2]
    with pytest.raises(ValueError, match="rope_cos"):
        public.prepare_attention_arguments(op, **values)


@pytest.mark.parametrize("n", [1, 4, 8])
def test_lengths_and_overallocated_rows(business, n):
    op, values = business
    values["rope_cos"] = torch.empty(16, 32)
    values["rope_sin"] = torch.empty(16, 32)
    values["window_cache_slots"] = torch.empty(16, dtype=torch.int32)
    values["indices_in_kvcache"] = torch.zeros(16, 128, dtype=torch.int32)
    length = torch.zeros(n, dtype=torch.int32)
    args, _ = public.prepare_attention_arguments(
        op, **values, topk_length=length, extra_topk_length=length
    )
    assert args[14].shape == (16, 32) and op._workspace["qb"].shape[0] == 8


@pytest.mark.parametrize(
    "kwargs",
    [
        {"topk_length": torch.zeros(3, dtype=torch.int32)},
        {"extra_topk_length": torch.zeros(8, dtype=torch.int64)},
        {
            "topk_length": torch.zeros(4, dtype=torch.int32),
            "extra_topk_length": torch.zeros(8, dtype=torch.int32),
        },
        {"out": torch.empty(8, 16, 512)},
    ],
)
def test_bad_optional_inputs_rejected(business, kwargs):
    op, values = business
    with pytest.raises(ValueError):
        public.prepare_attention_arguments(op, **values, **kwargs)
    assert not hasattr(op, "_workspace")


def test_public_signature_has_no_intermediates():
    source = (Path(public.__file__).parent.parent / "mega_mla.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    cls = next(
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "MegaMlaOp"
    )
    run = next(
        n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "run"
    )
    assert [a.arg for a in run.args.args] == [
        "self",
        "hidden_states",
        "query_norm_weight",
        "kv_norm_weight",
        "query_down_proj_weight",
        "kv_proj_weight",
        "query_up_proj_weight",
        "query_down_proj_scale",
        "kv_proj_scale",
        "query_up_proj_scale",
        "k_cache",
        "extra_k_cache",
        "indices_in_kvcache",
        "extra_indices_in_kvcache",
        "attn_sink",
        "rope_cos",
        "rope_sin",
        "window_cache_slots",
    ]
    assert run.args.vararg is None
    assert [a.arg for a in run.args.kwonlyargs] == [
        "out",
        "workspace",
        "topk_length",
        "extra_topk_length",
        "block_table",
        "extra_block_table",
        "cu_seqlens_qo",
        "seqused_q",
        "cache_seqlens",
        "extra_cache_seqlens",
        "sequence_metadata",
        "return_sequence_metadata",
        "hidden_states_scale",
    ]
    function = next(
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "mega_mla"
    )
    assert [a.arg for a in function.args.args] == [a.arg for a in run.args.args[1:]]
    assert function.args.vararg is None
    assert [a.arg for a in function.args.kwonlyargs] == [
        *[a.arg for a in run.args.kwonlyargs],
        "grid",
        "cmp_decode_strategy",
        "dynamic_shapes",
    ]


@pytest.mark.parametrize("batch", [1, 2, 4, 8])
def test_block_tables_are_passed_without_host_conversion(business, batch):
    op, values = business
    win_table = torch.zeros(batch, 2, dtype=torch.int32)
    cmp_table = torch.zeros(batch, 4, dtype=torch.int32)
    args, _ = public.prepare_attention_arguments(
        op, **values, block_table=win_table, extra_block_table=cmp_table
    )
    assert args[17] is win_table and args[18] is cmp_table
    assert (
        args[11] is values["indices_in_kvcache"]
        and args[12] is values["extra_indices_in_kvcache"]
    )
    assert (
        public.validate_cache_block_tables(
            win_table, cmp_table, 8, values["hidden_states"].device
        )
        == 8 // batch
    )


@pytest.mark.parametrize(
    "win,cmp",
    [
        (None, torch.zeros(2, 4, dtype=torch.int32)),
        (torch.zeros(2, 2, dtype=torch.int32), None),
        (torch.zeros(3, 2, dtype=torch.int32), torch.zeros(3, 4, dtype=torch.int32)),
        (torch.zeros(2, 2, dtype=torch.int32), torch.zeros(4, 4, dtype=torch.int32)),
        (torch.zeros(2, 0, dtype=torch.int32), torch.zeros(2, 4, dtype=torch.int32)),
        (torch.zeros(0, 2, dtype=torch.int32), torch.zeros(0, 4, dtype=torch.int32)),
        (torch.zeros(2, dtype=torch.int32), torch.zeros(2, 4, dtype=torch.int32)),
        (torch.zeros(2, 2, dtype=torch.int64), torch.zeros(2, 4, dtype=torch.int32)),
        (
            torch.zeros(2, 4, dtype=torch.int32)[:, ::2],
            torch.zeros(2, 4, dtype=torch.int32),
        ),
    ],
)
def test_invalid_block_tables_rejected_before_allocation(business, win, cmp):
    op, values = business
    with pytest.raises(ValueError, match="block_table"):
        public.prepare_attention_arguments(
            op, **values, block_table=win, extra_block_table=cmp
        )
    assert not hasattr(op, "_workspace")


@pytest.mark.parametrize("d", [64, 512])
@pytest.mark.parametrize("inverse", [False, True])
@pytest.mark.parametrize("heads", [8, 16, 64])
def test_compact_coefficients_match_duplicated_reference(d, inverse, heads):
    """Independent CPU layout check, including BF16 rounding and Q scaling."""
    torch.manual_seed(123)
    x = torch.randn(8, heads, d).to(torch.bfloat16).float()
    theta = torch.randn(8, 1, 32)
    cos, sin = theta.cos(), theta.sin()
    legacy_cos, legacy_sin = cos.repeat_interleave(2, -1), sin.repeat_interleave(2, -1)
    even, odd = x[..., -64::2], x[..., -63::2]
    sgn = 1.0 if inverse else -1.0
    compact = x.clone()
    compact[..., -64::2] = even * cos + sgn * (odd * sin)
    compact[..., -63::2] = odd * cos - sgn * (even * sin)
    legacy = x.clone()
    legacy[..., -64::2] = even * legacy_cos[..., ::2] + sgn * (
        odd * legacy_sin[..., ::2]
    )
    legacy[..., -63::2] = odd * legacy_cos[..., ::2] - sgn * (
        even * legacy_sin[..., ::2]
    )
    assert torch.equal(compact.to(torch.bfloat16), legacy.to(torch.bfloat16))
    assert torch.equal(
        (compact.to(torch.bfloat16).float() / d**0.5).to(torch.bfloat16),
        (legacy.to(torch.bfloat16).float() / d**0.5).to(torch.bfloat16),
    )
    assert torch.equal(compact[..., :-64], x[..., :-64])


def _set_heads(op, values, heads):
    op.heads = heads
    values["query_up_proj_weight"] = torch.empty(
        heads * 512, 1280, dtype=torch.float8_e4m3fn
    )
    values["query_up_proj_scale"] = torch.empty(
        heads * 512, 20, 2, dtype=torch.float8_e8m0fnu
    )
    values["attn_sink"] = torch.empty(1, heads)


@pytest.mark.parametrize("heads", [8, 16, 64])
@pytest.mark.parametrize("tokens", [1, 8, 16, 33, 64])
def test_head_dependent_inputs_and_workspaces(business, heads, tokens):
    op, values = business
    _set_heads(op, values, heads)
    for name in (
        "hidden_states",
        "indices_in_kvcache",
        "extra_indices_in_kvcache",
        "rope_cos",
        "rope_sin",
        "window_cache_slots",
    ):
        old = values[name]
        values[name] = torch.empty((tokens, *old.shape[1:]), dtype=old.dtype)
    args, out = public.prepare_attention_arguments(op, **values)
    assert out.shape == (tokens, heads, 512)
    assert out.dtype == torch.bfloat16
    assert op._workspace["qfull"].shape == (tokens, heads * 512)
    assert op._workspace["qb"].shape == (tokens, heads, 512)
    assert not set(op._workspace) & {"kg", "s", "p"}
    assert op._workspace["qr"].shape == (tokens, 1280)
    assert op._workspace["kv"].shape == op._workspace["kvn"].shape == (tokens, 512)
    if "partial_o" in op._workspace:
        assert op._workspace["partial_o"].shape[::2] == (tokens, heads)
    assert args[14].shape == (tokens, 32)
    expected_cmp = (5, 128, 512)
    assert op._workspace["cmp_dec"].shape == expected_cmp


@pytest.mark.parametrize("heads", [8, 16, 64])
@pytest.mark.parametrize(
    "name", ["query_up_proj_weight", "query_up_proj_scale", "attn_sink", "out"]
)
def test_reject_head_mismatch_before_allocation(business, heads, name):
    op, values = business
    _set_heads(op, values, heads)
    wrong = 16 if heads != 16 else 64
    shape, dtype = {
        "query_up_proj_weight": ((wrong * 512, 1280), torch.float8_e4m3fn),
        "query_up_proj_scale": ((wrong * 512, 20, 2), torch.float8_e8m0fnu),
        "attn_sink": ((1, wrong), torch.float32),
        "out": ((8, wrong, 512), torch.bfloat16),
    }[name]
    values[name] = torch.empty(shape, dtype=dtype)
    with pytest.raises(ValueError, match=name):
        public.prepare_attention_arguments(op, **values)
    assert not hasattr(op, "_workspace")


def test_workspace_identity_includes_heads(business):
    op, values = business
    first, out0 = public.prepare_attention_arguments(op, **values)
    key0 = op._workspace_key
    first_qfull = op._workspace["qfull"]
    _set_heads(op, values, 64)
    second, out1 = public.prepare_attention_arguments(op, **values)
    assert key0 != op._workspace_key
    assert first_qfull.data_ptr() != op._workspace["qfull"].data_ptr()
    assert out0.shape == (8, 16, 512) and out1.shape == (8, 64, 512)
    assert op._workspace["qfull"].shape == (8, 32768)
    workspace = _byte_workspace(op._workspace_layout.nbytes)
    public.prepare_attention_arguments(op, **values, workspace=workspace)
    assert op._workspace["qfull"].data_ptr() == workspace.data_ptr() + next(
        offset
        for name, _, _, offset, _ in op._workspace_layout.regions
        if name == "qfull"
    )


@pytest.mark.parametrize("strategy,pages", [("predecode", 5), ("indexed", 32769)])
@pytest.mark.parametrize("filter_indices", [False, True])
@pytest.mark.parametrize("grid", [28, 32])
@pytest.mark.parametrize(
    "tokens,heads,k",
    [
        (1, 8, 640),
        (8, 16, 2176),
        (33, 16, 640),
        (128, 64, 640),
    ],
)
def test_workspace_regions_are_disjoint_and_aligned(
    strategy, pages, tokens, heads, k, filter_indices, grid
):
    from mega_mla.impl.attention_workspace import AttentionWorkspaceLayout

    layout = AttentionWorkspaceLayout(
        tokens, heads, k, pages, 128, strategy, filter_indices=filter_indices, grid=grid
    )
    storage, views = layout.allocate("cpu")
    bound = layout.bind(*layout.arguments(storage))
    end = 0
    byte_storage = storage.view(torch.uint8)
    byte_storage.fill_(0xA5)
    for tag, (name, shape, dtype, offset, size) in enumerate(layout.regions, 1):
        assert offset >= end and offset % 512 == 0
        assert offset + size <= layout.nbytes
        assert views[name].data_ptr() == storage.data_ptr() + offset
        assert bound[name].data_ptr() == views[name].data_ptr()
        assert bound[name].dtype == views[name].dtype and bound[name].shape == shape
        views[name].view(torch.uint8).fill_(tag)
        end = offset + size
    for tag, (name, shape, dtype, offset, size) in enumerate(layout.regions, 1):
        assert torch.all(byte_storage[offset:offset + size] == tag)
    assert storage.numel() * storage.element_size() == layout.nbytes
    assert layout.nbytes % 512 == 0
    if strategy == "indexed":
        assert views["cmp_dec"].numel() == 512
    parts = select_split_kv_parts(heads, tokens, grid, k, indexed=strategy == "indexed")
    assert not set(views) & {"kg", "s", "p"}
    assert views["zero"].shape == (1, 512)
    if "partial_o" not in views:
        # After the global query join, this existing region has enough space
        # for each AIV's private zero record without growing the allocation.
        assert views["qfull"].numel() >= 2 * grid * 512
    if "partial_o" in views:
        partial, state = views["partial_o"], views["softmax_stats"]
        assert partial.shape == (tokens, parts, heads, 512)
        assert state.shape == (tokens, parts, heads, 8)
        assert partial.dtype == state.dtype == torch.float32


def test_device_entry_has_typed_private_workspace_aliases():
    tree = ast.parse(
        (Path(public.__file__).parent / "mega_mla_kernel.py").read_text(
            encoding="utf-8"
        )
    )
    cls = next(
        n
        for n in tree.body
        if isinstance(n, ast.ClassDef) and n.name == "MegaMlaKernel"
    )
    kernel = next(
        n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "mega_mla"
    )
    assert [a.arg for a in kernel.args.args] == [
        "self",
        "hidden_states_gm",
        "query_norm_weight_gm",
        "kv_norm_weight_gm",
        "query_down_proj_weight_gm",
        "kv_proj_weight_gm",
        "query_up_proj_weight_gm",
        "query_down_proj_scale_gm",
        "kv_proj_scale_gm",
        "query_up_proj_scale_gm",
        "k_cache_gm",
        "extra_k_cache_gm",
        "indices_in_kvcache_gm",
        "extra_indices_in_kvcache_gm",
        "attn_sink_gm",
        "rope_cos_gm",
        "rope_sin_gm",
        "window_cache_slots_gm",
        "block_table_gm",
        "extra_block_table_gm",
        "topk_length_gm",
        "extra_topk_length_gm",
        "out_gm",
        "workspace_gm",
        "workspace_bf16_gm",
        "workspace_fp8_gm",
        "workspace_e8m0_gm",
        "workspace_int32_gm",
        "hidden_states_scale_gm",
        "batch_count",
    ]


# ============================================================================
# Scheduling, ownership and resource budgets
# ============================================================================


GRID_COUNTS = (1, 2, 3, 7, 14, 20, 27, 28, 29, 31, 32)


@pytest.mark.parametrize("physical_cores", [28, 32])
def test_all_device_grid_counts(physical_cores):
    for grid in range(1, physical_cores + 1):
        assert validate_aic_grid(grid, physical_cores) == grid
        public.validate_attention_geometry(grid=grid)
    with pytest.raises(ValueError, match="physical AIC count"):
        validate_aic_grid(physical_cores + 1, physical_cores)


@pytest.mark.parametrize("grid", [0, -1, True, False, 1.0, 28.0, "8"])
def test_invalid_device_grid_counts(grid):
    with pytest.raises(ValueError, match="positive integer"):
        validate_aic_grid(grid, 28)


def test_overlarge_grid_rejected_before_workspace(business, monkeypatch):
    op, values = business
    op.grid = 29
    values["hidden_states"] = SimpleNamespace(
        ndim=2, shape=(8, 5120), device=SimpleNamespace(type="npu")
    )
    monkeypatch.setattr(public, "available_aic_count", lambda _: 28)
    with pytest.raises(ValueError, match="current stream AIC/AIV launch limit 28"):
        public.prepare_attention_arguments(op, **values)
    assert not hasattr(op, "_workspace_storage")


@pytest.mark.parametrize("grid", [1, 2, 3, 7, 14, 27, 28, 29, 31, 32])
@pytest.mark.parametrize("m_tiles", [1, 2])
@pytest.mark.parametrize("wait_for_clear", [False, True])
def test_projection_tasks_cover_all_outputs(grid, m_tiles, wait_for_clear):
    tree = ast.parse((IMPL_DIR / "mega_mla_kernel.py").read_text(encoding="utf-8"))
    cls = next(
        n
        for n in tree.body
        if isinstance(n, ast.ClassDef) and n.name == "MegaMlaKernel"
    )
    methods = [
        n
        for n in cls.body
        if isinstance(n, ast.FunctionDef)
        and n.name in ("_run_qa_kv_projection", "_compute_qa_kv_projection_task")
    ]
    for method in methods:
        method.decorator_list = []
    node = ast.ClassDef(
        name="Projection", bases=[], keywords=[], body=methods, decorator_list=[]
    )
    namespace = dict(
        const_expr=bool,
        _create_projection_pipeline=lambda *a, **kw: None,
        _bind_projection_pipeline=lambda *a: None,
        BN1=128,
        BK1=256,
        KL1_1=512,
        HID=5120,
        PIPE=SimpleNamespace(S="scalar"),
        _P0_CLEAR_READY_FLAG=4,
    )
    current_block, waits = [0], []
    namespace["cube_sync_block_wait"] = lambda pipe, flag, mode: waits.append(
        (current_block[0], pipe, flag, mode)
    )
    exec(
        compile(
            ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[])),
            "projection_owners",
            "exec",
        ),
        namespace,
    )
    obj = namespace["Projection"]()
    obj.grid = grid
    obj.dynamic_tokens = False
    obj.resident_projection = False
    obj.proj = SimpleNamespace(
        p1_m=16, p1_m_tiles=m_tiles, n1_blocks=10, n3_blocks=4, k1="qa", k3="kv"
    )
    calls = []
    tile = next(
        n
        for n in cls.body
        if isinstance(n, ast.FunctionDef)
        and n.name == "_compute_split_k_projection_tile"
    )
    guard = next(
        n
        for n in tile.body
        if isinstance(n, ast.If) and "wait_for_clear" in ast.unparse(n.test)
    )
    mmads = [
        n.lineno
        for n in ast.walk(tile)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name)
        and n.func.id == "matmul"
    ]
    assert max(mmads) < guard.lineno < tile.body[-1].lineno
    wait_program = compile(
        ast.fix_missing_locations(ast.Module(body=[guard], type_ignores=[])),
        "first_atomic_clear_wait",
        "exec",
    )

    def compute_tile(engine, out, a, b, sa, sb, mi, ni, split, wait_for_clear, task):
        calls.append((engine, mi, ni, split))
        exec(
            wait_program,
            {
                **namespace,
                "self": obj,
                "mi": mi,
                "task": task,
                "wait_for_clear": wait_for_clear,
            },
        )

    obj._compute_split_k_projection_tile = compute_tile
    for block in range(grid):
        current_block[0] = block
        obj._run_qa_kv_projection(*([None] * 8), block, wait_for_clear)
    expected = [
        (engine, mi, ni, split)
        for engine, columns in (("qa", 10), ("kv", 4))
        for mi in range(m_tiles)
        for ni in range(columns)
        for split in range(2)
    ]
    assert sorted(calls) == sorted(expected)
    assert sorted(waits) == (
        [(block, "scalar", 4, 2) for block in range(grid)] if wait_for_clear else []
    )


@pytest.mark.parametrize("tokens", [1, 8, 96, 129])
@pytest.mark.parametrize("grid", [1, 32])
@pytest.mark.parametrize("mode", ["attn", "proj"])
@pytest.mark.parametrize("cache_rank", [2, 4])
def test_p2_paired_query_kv_row_ownership(tokens, grid, mode, cache_rank):
    tree = ast.parse((IMPL_DIR / "mega_mla_kernel.py").read_text(encoding="utf-8"))
    stage = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "_run_projection_stages"
    )
    dispatch = next(
        node
        for node in stage.body
        if isinstance(node, ast.If)
        and "get_subblock_id()" in ast.unparse(node.test)
        and any(
            isinstance(call, ast.Call)
            and isinstance(call.func, ast.Attribute)
            and call.func.attr == "_rms_norm_quantize_query"
            for call in ast.walk(node)
        )
    )
    calls, subblock = [], [0]

    def query(*args):
        assert args[:4] == ("qr_gm", "query_norm_weight_gm", "qn8_gm", "sqn_gm")
        calls.append(("q", *args[-4:]))

    def plain_kv(*args):
        assert args[:3] == ("kv_gm", "kv_norm_weight_gm", "kvn_gm")
        calls.append(("kv", *args[-4:]))

    def cache_kv(*args):
        assert args[:2] == ("kv_gm", "kv_norm_weight_gm")
        calls.append(("kv", *args[-2:], tokens, 512))

    fast_calls = []

    def query_rows2(*args):
        fast_calls.append("q")
        query(*args)

    def cache_rows2(*args):
        fast_calls.append("kv")
        cache_kv(*args)

    obj = SimpleNamespace(
        mode=mode,
        tokens=tokens,
        grid=grid,
        proj=SimpleNamespace(
            m=tokens,
            _rms_norm_quantize_query=query,
            _rms_norm_quantize_query_rows2=query_rows2,
            _rms_norm_key_value=plain_kv,
        ),
        _rms_norm_rope_quantize_window_cache=cache_kv,
        _rms_norm_rope_quantize_window_rows2=cache_rows2,
    )
    names = (
        "qr_gm",
        "query_norm_weight_gm",
        "qn8_gm",
        "sqn_gm",
        "kv_gm",
        "kv_norm_weight_gm",
        "kvn_gm",
        "rope_cos_gm",
        "rope_sin_gm",
        "window_cache_slots_gm",
        "wkc_gm",
    )
    ns = {name: name for name in names}
    ns.update(
        self=obj,
        proj=obj.proj,
        const_expr=bool,
        QLORA=1280,
        KVD=512,
        nblk=grid,
        get_subblock_id=lambda: subblock[0],
    )
    program = compile(
        ast.fix_missing_locations(ast.Module(body=[dispatch], type_ignores=[])),
        "p2_paired_row_ownership",
        "exec",
    )
    for block in range(grid):
        ns["block"] = block
        for subblock[0] in (0, 1):
            exec(program, ns)
    for role, width in (("q", 1280), ("kv", 512)):
        owners = [
            (owner, stride, rows, n)
            for kind, owner, stride, rows, n in calls
            if kind == role
        ]
        assert owners == [(block, grid, tokens, width) for block in range(grid)]
        rows = [
            row
            for owner, stride, _, _ in owners
            for row in range(owner, tokens, stride)
        ]
        assert sorted(rows) == list(range(tokens))
    assert fast_calls.count("q") == (grid if tokens >= 2 * grid else 0)
    assert fast_calls.count("kv") == (
        grid if tokens >= 2 * grid and mode == "attn" else 0
    )

    # Execute the actual transfer loops with VF arithmetic removed: each
    # logical row and active cache slot must have exactly one producer.
    class Scratch:
        def reinterpret(self, *args):
            return self

    class Cache(str):
        def __new__(cls, rank, page=None):
            value = super().__new__(cls, "cache")
            value.shape = (
                (2, 128 * 544)
                if rank == 2
                else ((2, 128, 544) if rank == 3 else (2, 128, 1, 544))
            )
            value.page = page
            value.dtype = 4 if rank == 2 else 2
            return value

        def __getitem__(self, key):
            assert isinstance(key, tuple) and len(key) == len(self.shape)
            return Cache(2, page=key[0])

    def view(gm, shape, pos):
        if isinstance(gm, Cache):
            assert len(gm.shape) == 2, "select a physical page before its row offset"
        return gm, shape, pos

    class NoVectorMath(ast.NodeTransformer):
        def visit(self, node):
            if isinstance(node, ast.With):
                return ast.copy_location(ast.Pass(), node)
            return self.generic_visit(node)

    qtree = ast.parse((IMPL_DIR / "qkv_projection.py").read_text(encoding="utf-8"))
    qfn = next(
        n
        for n in ast.walk(qtree)
        if isinstance(n, ast.FunctionDef) and n.name == "_rms_norm_quantize_query_rows2"
    )
    kvfn = next(
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.FunctionDef)
        and n.name == "_rms_norm_rope_quantize_window_rows2"
    )
    written = {"y": [], "scale": [], "cache": []}

    def copy_rows(dst, src, **kwargs):
        if isinstance(dst, tuple) and dst[0] in written:
            tag, shape, pos = dst
            row = pos[0]
            if tag == "cache":
                row = (
                    tag.page * 128 + pos[0]
                    if tag.page is not None
                    else pos[0] * 128 + pos[1]
                )
            written[tag].append(row)

    env = dict(
        from_tensor=lambda tensor, *args, **kwargs: tensor,
        Buffer=lambda *args: Scratch(),
        MemLoc=SimpleNamespace(UB=0),
        dtypes=SimpleNamespace(
            float32=0, bfloat16=1, uint8=2, int16=3, int8=4, int64=int
        ),
        make_layout=lambda shape: shape,
        tile_view=view,
        const_expr=bool,
        copy_options=lambda **kwargs: None,
        mem_copy=copy_rows,
        vec_sync_all=lambda: None,
        D=512,
        VECTOR_CHUNK_ELEMENTS=64,
        L2_CACHE_DISABLE=4,
    )
    store = next(
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.FunctionDef) and n.name == "_store_window_record"
    )
    for fn in (qfn, kvfn, store):
        fn.decorator_list = []
        exec(
            compile(
                ast.fix_missing_locations(
                    ast.Module(body=[NoVectorMath().visit(fn)], type_ignores=[])
                ),
                "rms_rows2_transfer_ownership",
                "exec",
            ),
            env,
        )
    slots = [-1 if row % 7 == 0 else 128 + row for row in range(tokens)]
    owner = SimpleNamespace(
        tokens=tokens, page_size=128, dynamic_tokens=cache_rank != 2
    )
    owner._store_window_record = lambda cache, record, slot: env[
        "_store_window_record"
    ](owner, cache, record, slot)
    for block in range(grid):
        env["_rms_norm_quantize_query_rows2"](
            owner, "q", "g", "y", "scale", block, grid, tokens, 1280
        )
        env["_rms_norm_rope_quantize_window_rows2"](
            owner, "kv", "g", "cos", "sin", slots, Cache(cache_rank), block, grid
        )
    assert sorted(written["y"]) == sorted(written["scale"]) == list(range(tokens))
    assert sorted(written["cache"]) == sorted(slot for slot in slots if slot >= 128)


def _constructor(filename, class_name, namespace=None):
    """Execute only the actual host constructor, without loading DSL/JIT code."""
    tree = ast.parse((_sample_file(filename)).read_text(encoding="utf-8"))
    cls = next(
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == class_name
    )
    methods = {n.name: n for n in cls.body if isinstance(n, ast.FunctionDef)}
    selected = {"__init__"}
    pending = ["__init__"]
    while pending:
        method = methods[pending.pop()]
        for call in ast.walk(method):
            if (
                isinstance(call, ast.Call)
                and isinstance(call.func, ast.Attribute)
                and isinstance(call.func.value, ast.Name)
                and call.func.value.id == "self"
                and call.func.attr in methods
                and not methods[call.func.attr].decorator_list
                and call.func.attr not in selected
            ):
                selected.add(call.func.attr)
                pending.append(call.func.attr)
    node = ast.ClassDef(
        name=class_name,
        bases=[],
        keywords=[],
        body=[method for name, method in methods.items() if name in selected],
        decorator_list=[],
    )
    module = ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[]))
    ns = {
        "validate_query_heads": validate_query_heads,
        "HEAD_DIM": HEAD_DIM,
        "validate_attention_geometry": public.validate_attention_geometry,
        "use_native_attention": use_native_attention,
        "select_resident_projection": select_resident_projection,
        "select_split_kv_parts": select_split_kv_parts,
        "COMPRESSED_DECODE_STRATEGIES": COMPRESSED_DECODE_STRATEGIES,
        "get_mem_size": lambda name: 512 * 1024 if name == "l1" else 253952,
        "SOFTMAX_UB_RESERVE_BYTES": 16 * 1024,
        **(namespace or {}),
    }
    exec(compile(module, filename, "exec"), ns)
    return ns[class_name]


@pytest.fixture
def functional_entry(business, monkeypatch):
    """Exercise the actual function host path with the existing CPU validator."""
    created, synchronized, workspace_refs, forwarded_scales = [], [], [], []
    fail_launch = [False]
    context = [torch.device("cpu"), SimpleNamespace(npu_stream=0), 28]
    base = _constructor("mega_mla.py", "MegaMlaOp")

    class Launcher(base):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            created.append(self)

        def _compile_and_run(self, *args, **kwargs):
            forwarded_scales.append(kwargs.get("hidden_states_scale"))
            self._compiled_launches.setdefault(
                (self.heads, tuple(args[0].shape)), object()
            )
            workspace_refs.append(weakref.ref(args[22]))
            if fail_launch[0]:
                raise RuntimeError("test launch failure")
            args[21].fill_(float(args[0][0, 0]))

    names = {
        "_function_context",
        "clear_caches",
        "mega_mla",
    }
    tree = ast.parse((ROOT / "mega_mla.py").read_text(encoding="utf-8"))
    # Execute the actual run/finally lifecycle; replace only the NPU-only gate
    # and device launch so allocator ownership is tested with real CPU tensors.
    run = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef)
        and node.name == "run"
        and any(isinstance(n, ast.Try) for n in node.body)
    )
    run.body = [
        node
        for node in run.body
        if not (
            isinstance(node, ast.If)
            and "hidden_states.device.type" in ast.unparse(node.test)
        )
    ]
    run_ns = dict(prepare_attention_arguments=public.prepare_attention_arguments)
    exec(
        compile(
            ast.fix_missing_locations(ast.Module(body=[run], type_ignores=[])),
            "public_run",
            "exec",
        ),
        run_ns,
    )
    Launcher.run = run_ns["run"]
    module = ast.Module(
        body=[
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name in names
        ],
        type_ignores=[],
    )
    ns = dict(
        threading=threading,
        _FUNCTION_STATE=threading.local(),
        MegaMlaOp=Launcher,
        AttentionSequenceMetadata=AttentionSequenceMetadata,
        validate_query_heads=validate_query_heads,
        validate_attention_geometry=public.validate_attention_geometry,
        COMPRESSED_DECODE_STRATEGIES=COMPRESSED_DECODE_STRATEGIES,
    )
    exec(compile(ast.fix_missing_locations(module), "function_entry", "exec"), ns)
    actual_context = ns["_function_context"]
    ns["_function_context"] = lambda inputs, grid: (
        *context[:2],
        context[2] if grid is None else grid,
    )
    monkeypatch.setattr(
        torch, "npu", SimpleNamespace(device=lambda _: nullcontext()), raising=False
    )

    def stream(handle=0):
        return SimpleNamespace(
            npu_stream=handle,
            synchronize=lambda: synchronized.append((context[0], handle)),
        )

    context[1] = stream()
    return SimpleNamespace(
        call=ns["mega_mla"],
        clear=ns["clear_caches"],
        actual_context=actual_context,
        state=ns["_FUNCTION_STATE"],
        created=created,
        context=context,
        stream=stream,
        synchronized=synchronized,
        workspace_refs=workspace_refs,
        forwarded_scales=forwarded_scales,
        fail_launch=fail_launch,
        inputs=business[1],
    )


@pytest.mark.parametrize("heads", [8, 16, 64])
def test_function_entry_geometry_outputs_and_live_inputs(
    functional_entry, business, heads
):
    f = functional_entry
    _set_heads(*business, heads)
    f.inputs["hidden_states"].fill_(3)
    first = f.call(**f.inputs)
    assert f.created[0]._workspace_storage is None and f.workspace_refs[-1]() is None
    f.inputs["hidden_states"].fill_(7)
    second = f.call(**f.inputs)
    assert len(f.created) == 1 and all(ref() is None for ref in f.workspace_refs)
    assert f.created[0].heads == heads and f.created[0].grid == 28
    assert first.shape == (8, heads, 512) and torch.all(first == 3)
    assert torch.all(second == 7) and first.data_ptr() != second.data_ptr()
    supplied = torch.empty_like(first)
    assert f.call(**f.inputs, out=supplied) is supplied and torch.all(supplied == 7)


@pytest.mark.parametrize("heads", [8, 16, 64])
@pytest.mark.parametrize("flat_scale", [False, True])
def test_function_entry_prequantized_public_contract(
    functional_entry, business, heads, flat_scale
):
    f = functional_entry
    _set_heads(*business, heads)
    f.inputs["hidden_states"] = torch.full((8, 5120), 0.25, dtype=torch.float8_e4m3fn)
    shape = (8, 160) if flat_scale else (8, 80, 2)
    scale = torch.full(shape, 125, dtype=torch.uint8).view(torch.float8_e8m0fnu)
    first = f.call(**f.inputs, hidden_states_scale=scale)
    scale.view(torch.uint8).fill_(126)
    second = f.call(**f.inputs, hidden_states_scale=scale)
    assert first.shape == second.shape == (8, heads, 512)
    assert first.data_ptr() != second.data_ptr()
    assert all(value is scale for value in f.forwarded_scales)
    assert len(f.created) == 1 and f.created[0]._workspace_storage is None
    f.clear()


@pytest.mark.parametrize("heads", [8, 16, 64])
def test_function_entry_metadata_export_reuse_and_staleness(
    functional_entry, business, heads
):
    f = functional_entry
    _set_heads(*business, heads)
    f.inputs["hidden_states"].fill_(1)
    options = _meta()
    out, metadata = f.call(**f.inputs, **options, return_sequence_metadata=True)
    assert isinstance(metadata, AttentionSequenceMetadata)
    assert out.shape == (8, heads, 512) and metadata.query_info.shape == (8, 8)
    assert all(launcher._workspace_storage is None for launcher in f.created)
    layer_options = {
        name: value
        for name, value in options.items()
        if name not in ("cu_seqlens_qo", "seqused_q")
    }
    reused = f.call(**f.inputs, **layer_options, sequence_metadata=metadata)
    assert reused.shape == out.shape and reused.data_ptr() != out.data_ptr()
    options["seqused_q"].add_(1)
    with pytest.raises(ValueError, match="stale"):
        f.call(**f.inputs, **layer_options, sequence_metadata=metadata)
    f.clear()


def test_function_entry_stream_device_isolation_and_cleanup(functional_entry):
    f = functional_entry
    f.inputs["hidden_states"].zero_()
    f.call(**f.inputs)
    f.context[1] = f.stream(1)
    f.call(**f.inputs)
    assert all(op._workspace_storage is None for op in f.created)
    assert all(ref() is None for ref in f.workspace_refs)
    assert f.created[0]._compiled_launches is f.created[1]._compiled_launches
    f.context[0], f.context[1] = torch.device("cpu:1"), f.stream(0)
    f.call(**f.inputs)
    assert f.created[2]._compiled_launches is not f.created[0]._compiled_launches
    f.clear()
    assert len(f.synchronized) == 3 and not f.state.launchers and not f.state.programs


def test_function_entry_thread_isolation(functional_entry):
    f = functional_entry
    f.inputs["hidden_states"].zero_()
    barrier, errors = threading.Barrier(2), []

    def invoke():
        try:
            barrier.wait(timeout=10)
            f.call(**f.inputs)
        except Exception as error:
            errors.append(error)

    workers = [threading.Thread(target=invoke) for _ in range(2)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(timeout=30)
    assert not errors and all(not worker.is_alive() for worker in workers)
    assert (
        len(f.created) == 2
        and f.created[0]._compiled_launches is not f.created[1]._compiled_launches
    )


def test_function_entry_rejects_bad_input_without_retaining_state(functional_entry):
    f = functional_entry
    with pytest.raises(ValueError, match="NPU"):
        f.actual_context(f.inputs["hidden_states"], None)
    original = f.inputs["query_norm_weight"]
    f.inputs["query_norm_weight"] = torch.empty(1, 12)
    with pytest.raises(ValueError, match="query_norm_weight"):
        f.call(**f.inputs)
    assert not f.state.launchers
    f.inputs["query_norm_weight"] = original
    f.inputs["hidden_states"].zero_()
    f.call(**f.inputs)
    assert len(f.state.launchers) == 1


def test_function_workspace_lifetime_and_program_reuse(functional_entry):
    f = functional_entry
    f.inputs["hidden_states"].fill_(2)
    nbytes = public.get_workspace_size(8, 16, 640, 5, grid=28)
    workspace = _byte_workspace(nbytes)
    replacement = _byte_workspace(nbytes + 512)
    reference = weakref.ref(workspace)
    for scratch in (workspace, replacement, workspace):
        output = f.call(**f.inputs, workspace=scratch)
        assert torch.all(output == 2)
        assert f.created[0]._workspace_storage is None
        assert f.created[0]._workspace is None
    assert len(f.created) == 1 and len(f.created[0]._compiled_launches) == 1
    assert all(ref() is None for ref in f.workspace_refs)
    del scratch, workspace
    assert reference() is None
    f.fail_launch[0] = True
    with pytest.raises(RuntimeError, match="test launch failure"):
        f.call(**f.inputs, workspace=replacement)
    assert f.created[0]._workspace_storage is None and f.created[0]._workspace is None
    assert f.created[0]._sequence_metadata_result is None


@pytest.mark.parametrize("dynamic", [True, False])
def test_function_rejects_non_bool_on_cache_hit(functional_entry, dynamic):
    f = functional_entry
    f.inputs["hidden_states"].zero_()
    f.call(**f.inputs, dynamic_shapes=dynamic)
    with pytest.raises(ValueError, match="dynamic_shapes"):
        f.call(**f.inputs, dynamic_shapes=int(dynamic))


def test_dynamic_compile_cache_and_topk_groups(business, monkeypatch):
    """Vary table and TopK group counts independently of the compiled program."""
    import importlib

    module = importlib.import_module("mega_mla.mega_mla")
    specs, calls = [], []
    monkeypatch.setattr(module, "MegaMlaKernel", lambda *a, **kw: SimpleNamespace())
    monkeypatch.setattr(module, "_mla_batch_consistency_enabled", lambda: False)
    monkeypatch.setattr(
        module._dsl, "compile",
        lambda entry, *args: specs.append(args) or (lambda *values: calls.append(values[-2:])),
    )
    op = module.MegaMlaOp(heads=16, grid=28, cmp_decode_strategy="indexed")
    _, inputs = business
    for batch, groups, columns in ((4, 2, 512), (2, 4, 640), (2, 8, 512)):
        table = torch.zeros(batch, 3, dtype=torch.int32)
        lengths = torch.ones(groups, dtype=torch.int32)
        inputs["extra_indices_in_kvcache"] = torch.zeros(8, columns, dtype=torch.int32)
        args, _ = public.prepare_attention_arguments(
            op, **inputs, block_table=table, extra_block_table=table,
            topk_length=lengths, extra_topk_length=lengths,
        )
        op._compile_and_run(
            *args, topk_length=lengths, extra_topk_length=lengths,
            cache_batch_stride=8 // batch,
        )
    assert calls == [(4, 28), (2, 28), (2, 28)]
    assert len(specs) == 2
    assert specs[0][19].shape == specs[0][20].shape
    assert specs[0][19].shape[0] != specs[0][17].shape[0]
    assert specs[1][19].shape[0] == specs[1][0].shape[0]


@pytest.mark.parametrize("entry", ["original", "continuous"])
def test_packed_query_only_dynamic_contract(entry):
    from mega_mla.mega_mla import _mla_dynamic_contract
    from mega_mla.impl.mega_mla_continuous import _continuous_compile_contract

    dsl = _dsl()
    cfg = validate_attention_sequences(
        8, torch.device("cpu"), cu_seqlens_qo=torch.tensor([0, 3, 8], dtype=torch.int32)
    )
    descriptors = [((8, 16, 512), dsl.dtypes.int32, None, "nd")] * 31
    if entry == "original":
        _, specs = _mla_dynamic_contract(descriptors, cfg)
        rows = specs[27].shape[0]
    else:
        _, specs = _continuous_compile_contract(descriptors + descriptors[:3], cfg, True)
        rows = specs[23].shape[0]
    assert isinstance(rows, dsl.Dim)
    assert rows.min == 2


def test_dynamic_function_schemas_do_not_keep_scratch(functional_entry):
    f = functional_entry
    f.inputs["hidden_states"].zero_()
    for columns in (512, 640, 768, 512):
        values = dict(
            f.inputs,
            extra_indices_in_kvcache=torch.zeros(8, columns, dtype=torch.int32),
        )
        f.call(**values)
    assert len(f.created) == len(f.state.launchers) == 1
    assert all(
        op._workspace is None and op._workspace_storage is None for op in f.created
    )
    assert all(ref() is None for ref in f.workspace_refs)


@pytest.mark.parametrize(
    "name",
    [
        "mega_mla",
        "mega_mla_with_metadata",
        "MegaMLA",
        "MegaMLA_with_metadata",
        "deepseek_v4_1_attention_mega_kernel",
    ],
)
def test_profile_parser_accepts_function_kernel_names(tmp_path, capsys, name):
    path = tmp_path / "op_summary_test.csv"
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=["Task Type", "Op Name", "Task Duration(us)"]
        )
        writer.writeheader()
        for op, duration in ((name, 30), ("unrelated_kernel", 900), (name, 34)):
            writer.writerow(
                {"Task Type": "MIX_AIC", "Op Name": op, "Task Duration(us)": duration}
            )
    analyze_profile([str(tmp_path), "--last", "2"])
    result = json.loads(capsys.readouterr().out)
    assert result["n"] == 2 and result["median_us"] == 32


@pytest.mark.parametrize("heads", [8, 16, 64])
def test_public_constructor_heads(heads):
    op_cls = _constructor("mega_mla.py", "MegaMlaOp")
    assert op_cls(heads=heads).heads == heads
    assert op_cls().heads == 16


@pytest.mark.parametrize("heads", [0, -8, 1, 32, 128, True, 8.0, "16", None])
def test_invalid_heads_rejected(heads):
    op_cls = _constructor("mega_mla.py", "MegaMlaOp")
    with pytest.raises(ValueError, match="heads"):
        op_cls(heads=heads)


@pytest.mark.parametrize("heads", [8, 16, 64])
def test_wqb_factory_and_n256_tiles(heads):
    tree = ast.parse((IMPL_DIR / "qkv_projection.py").read_text(encoding="utf-8"))
    mk2 = next(
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "_make_query_expansion_matmul"
    )
    ns = dict(
        validate_query_heads=validate_query_heads,
        HEAD_DIM=512,
        QLORA=1280,
        BN2=256,
        BK2=128,
        KL1_2=256,
        SKL1_2=1280,
        CUBES=32,
        Mxfp8MatmulKernel=lambda *a, **kw: SimpleNamespace(args=a, kwargs=kw),
    )
    exec(
        compile(
            ast.Module(body=[mk2], type_ignores=[]),
            "_make_query_expansion_matmul",
            "exec",
        ),
        ns,
    )
    proj_cls = _constructor(
        "qkv_projection.py",
        "QkvProjectionKernel",
        {
            **ns,
            "HID": 5120,
            "KVD": 512,
            "BN1": 128,
            "_make_qa_kv_projection_matmul": lambda *a, **kw: None,
        },
    )
    proj = proj_cls(8, heads)
    assert proj.k2.args[:3] == (8, heads * 512, 1280)
    assert proj.n2_blocks == {8: 16, 16: 32, 64: 128}[heads]
    assert proj.n1_blocks == 10 and proj.n3_blocks == 4
    for tokens in (1, 6, 8, 32, 64, 72, 96, 100, 128, 129):
        selected = proj_cls(tokens, heads)
        assert tokens % selected.p1_m == 0
        assert selected.p1_m_tiles * selected.p1_m == tokens
        assert selected.p1_m == max(
            x for x in range(1, min(64, tokens) + 1) if tokens % x == 0
        )
    resident = proj_cls(96, heads, resident_m=96)
    assert resident.p1_m == 96 and resident.p1_m_tiles == 1
    assert resident.m_tiles == 1
    assert resident.k2.args[:5] == (96, heads * 512, 1280, 96, 256)
    assert resident.k2.kwargs["full_load"] is True
    for grid in range(1, 33):
        tiles = [
            i
            for core in range(grid)
            for i in range(core, proj.m_tiles * proj.n2_blocks, grid)
        ]
        assert sorted(tiles) == list(range(proj.m_tiles * proj.n2_blocks))


@pytest.mark.parametrize("heads", [8, 64])
@pytest.mark.parametrize("grid", (1, 7, 27, 28, 32))
@pytest.mark.parametrize("tokens", [1, 13, 27, 33, 64, 192])
def test_online_kv_ownership(heads, grid, tokens):
    parts = select_split_kv_parts(heads, tokens, grid, 640)
    tile_n = (
        128 if use_native_attention(heads, 128, True, tokens=tokens, grid=grid) else 64
    )
    total = 640 // tile_n
    owners = [
        (job // parts, tile)
        for core in range(grid)
        for job in range(core, tokens * parts, grid)
        for tile in range(job % parts, total, parts)
    ]
    assert sorted(owners) == [(t, n) for t in range(tokens) for n in range(total)]
    assert parts >= 1 and (parts == 1 or tokens * parts <= grid)


@pytest.mark.parametrize(
    "heads,tokens,grid",
    [(8, 8, 32), (8, 8, 28), (16, 6, 32), (64, 8, 32), (64, 8, 28), (64, 192, 1)],
)
def test_merge_batches_preserve_ownership_and_ub_budget(heads, tokens, grid):
    parts = select_split_kv_parts(heads, tokens, grid, 640)
    rows = select_merge_rows(tokens, heads, parts, 2 * grid, 253952)
    load = (tokens * heads + 2 * grid - 1) // (2 * grid)
    coverage = [
        group * rows + row
        for vec in range(2 * grid)
        for group in range(vec, tokens * heads // rows, 2 * grid)
        for row in range(rows)
    ]
    assert sorted(coverage) == list(range(tokens * heads))
    assert (tokens * heads + 2 * grid * rows - 1) // (2 * grid * rows) * rows <= load
    assert rows * (parts * (512 * 4 + 8 * 4 + 4) + 512 * 2) <= 253952 - 16 * 1024


@pytest.mark.parametrize(
    "tokens,grid,k,expected",
    [
        (96, 28, 640, True),
        (192, 1, 640, False),
        (8, 32, 4224, False),
        (96, 28, 2176, False),
    ],
)
def test_native_index_cache_is_bounded(tokens, grid, k, expected):
    assert (
        use_native_attention(64, 128, True, tokens=tokens, grid=grid, k=k) is expected
    )
    layout = AttentionWorkspaceLayout(tokens, 64, k, 42, 128, "indexed", grid=grid)
    names = {name for name, *_ in layout.regions}
    if not expected:
        assert "partial_o" in names and "softmax_stats" in names


@pytest.mark.parametrize("page_size", [64, 128])
@pytest.mark.parametrize("length_stride", [0, 2])
@pytest.mark.parametrize("batch_stride", [0, 2])
def test_physical_index_normalization(page_size, length_stride, batch_stride):
    tree = ast.parse((IMPL_DIR / "paged_cache.py").read_text(encoding="utf8"))
    cls = next(
        n
        for n in tree.body
        if isinstance(n, ast.ClassDef) and n.name == "PhysicalIndexNormalizer"
    )
    run = next(
        n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "run"
    )
    run.decorator_list = []
    source = torch.tensor(
        [[-1, 0, page_size - 1, page_size, 2 * page_size, 3 * page_size, -7, 1]] * 4
    )
    lengths = torch.tensor([8, 3])
    table = torch.tensor([[3, -1, 4], [2, 0, 1]])
    actual = torch.full_like(source, 12345)
    writes = []

    def store(index, value):
        actual[index] = value
        writes.append(index)

    namespace = dict(
        const_expr=bool, dtypes=SimpleNamespace(int32=int), vec_store_bypass=store
    )
    exec(
        compile(
            ast.Module(body=[run], type_ignores=[]), "physical_index_normalizer", "exec"
        ),
        namespace,
    )
    for worker in range(7):
        namespace["run"](
            None,
            source,
            lengths,
            table,
            SimpleNamespace(ptr=lambda index: index),
            4,
            8,
            page_size,
            length_stride,
            batch_stride,
            4,
            worker,
            7,
        )
    expected = source.clone()
    if batch_stride:
        logical_page = source.clamp_min(0) // page_size
        physical_page = table[
            torch.arange(4)[:, None] // batch_stride, logical_page.clamp_max(2)
        ]
        valid = (
            (source >= 0)
            & (logical_page < 3)
            & (physical_page >= 0)
            & (physical_page < 4)
        )
        expected = torch.where(
            valid, physical_page * page_size + source % page_size, -1
        )
        expected = torch.where(source < 0, source, expected)
    if length_stride:
        expected[
            torch.arange(8)[None, :]
            >= lengths.repeat_interleave(length_stride)[:, None]
        ] = -1
    assert torch.equal(actual, expected)
    assert sorted(writes) == [(row, col) for row in range(4) for col in range(8)]


@pytest.mark.parametrize("heads", [8, 64])
@pytest.mark.parametrize("tokens", [6, 64, 128])
@pytest.mark.parametrize("grid", [28, 32])
def test_resident_projection_uses_resource_bounds(heads, tokens, grid):
    rows = select_resident_projection(heads, tokens, grid)
    if rows:
        assert tokens % rows == 0 and rows % 32 == 0
        assert rows // 2 * 4224 <= 256 * 1024 - 32 * 1024
        assert 4 * (rows + 128) * 512 + 2 * 80 * (rows + 128) <= 512 * 1024
        assert 4 * (rows + 256) * 256 + 2 * 40 * (rows + 256) <= 512 * 1024
        assert heads * 512 // 256 >= grid
    expected = (
        (min(tokens, 96) if tokens <= 96 else 64) if heads >= 16 and tokens >= 32 else 0
    )
    assert rows == expected
    for changed in (
        {"mode": "proj"},
        {"rope_dim": 32},
        {"ub_bytes": 32 * 1024},
        {"l1_bytes": 128 * 1024},
    ):
        assert not select_resident_projection(heads, tokens, grid, **changed)


@pytest.mark.parametrize("heads", [8, 64])
@pytest.mark.parametrize("grid", (1, 7, 27, 28, 32))
@pytest.mark.parametrize("tokens", [1, 2, 7, 8, 15, 16, 27, 31, 32])
def test_vector_rows_have_unique_owners(heads, grid, tokens):
    tree = ast.parse((IMPL_DIR / "mega_mla_kernel.py").read_text(encoding="utf-8"))
    cls = next(
        n
        for n in tree.body
        if isinstance(n, ast.ClassDef) and n.name == "MegaMlaKernel"
    )
    state = SimpleNamespace(tokens=tokens, heads=heads, dynamic_tokens=False)
    partition = next(
        n
        for n in cls.body
        if isinstance(n, ast.FunctionDef) and n.name == "_query_partition"
    )
    partition.decorator_list = []
    scope = {"const_expr": lambda value: value}
    exec(
        compile(ast.Module(body=[partition], type_ignores=[]), "query_owners", "exec"),
        scope,
    )
    for workers in (grid, 2 * grid):
        state.query_workers = workers
        selected = []
        for worker in range(workers):
            begin, end, stride, part, parts = scope["_query_partition"](state, worker)
            assert parts > 0 and 0 <= part < parts
            selected.extend(
                (token, head)
                for token in range(begin, end, stride)
                for head in range(part, heads, parts)
            )
        assert sorted(selected) == [
            (token, head) for token in range(tokens) for head in range(heads)
        ]


@pytest.mark.parametrize("grid", (1, 7, 27, 28, 32))
@pytest.mark.parametrize("tokens", [1, 2, 7, 15, 27, 31, 33, 64, 129])
def test_gather_nondivisible_token_ownership(grid, tokens):
    # Execute the ownership statements from the real JIT body on the CPU.
    tree = ast.parse((IMPL_DIR / "mega_mla_kernel.py").read_text(encoding="utf-8"))
    cls = next(
        n
        for n in tree.body
        if isinstance(n, ast.ClassDef) and n.name == "MegaMlaKernel"
    )
    fn = next(
        n
        for n in cls.body
        if isinstance(n, ast.FunctionDef) and n.name == "_prepare_query"
    )
    begin = next(
        i
        for i, n in enumerate(fn.body)
        if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == "vec_id"
    )
    end = next(
        i
        for i, n in enumerate(fn.body)
        if isinstance(n, ast.For) and ast.unparse(n.target) == "tok"
    )
    code = compile(
        ast.Module(body=fn.body[begin:end], type_ignores=[]), "gather_owners", "exec"
    )
    partition = next(
        n
        for n in cls.body
        if isinstance(n, ast.FunctionDef) and n.name == "_query_partition"
    )
    partition.decorator_list = []
    scope = {"const_expr": bool}
    exec(
        compile(ast.Module(body=[partition], type_ignores=[]), "query_owners", "exec"),
        scope,
    )
    state = SimpleNamespace(
        tokens=tokens,
        grid=grid,
        dual_aiv=True,
        query_workers=2 * grid,
        dynamic_tokens=False,
    )
    state._query_partition = lambda worker: scope["_query_partition"](state, worker)
    owned = []
    groups = []
    for vec in range(2 * grid):
        ns = dict(
            self=state,
            const_expr=bool,
            block=vec // 2,
            nblk=grid,
            get_subblock_id=lambda: vec % 2,
        )
        exec(code, ns)
        visits = list(range(ns["tok_begin"], ns["tok_end"], ns["tok_stride"]))
        assert len(visits) <= (tokens + 2 * grid - 1) // (2 * grid)
        groups.extend((tok, ns["parts"]) for tok in visits)
        for tok in visits:
            owned.extend((tok, row) for row in range(ns["part"], 16, ns["parts"]))
    assert sorted(owned) == [(tok, row) for tok in range(tokens) for row in range(16)]
    assert max(n for _, n in groups) - min(n for _, n in groups) <= 1


def test_no_fixed_h_global_and_retired_attention_paths():
    source = "\n".join(
        (_sample_file(name)).read_text(encoding="utf-8")
        for name in ("mega_mla_kernel.py", "attention_pipeline.py")
    )
    tree = ast.parse(source)
    assert not any(isinstance(n, ast.Name) and n.id == "H" for n in ast.walk(tree))
    for name in (
        "attention_matmul.py",
        "compressed_cache_gather.py",
        "dual_cache_vector_attention.py",
    ):
        assert not (_sample_file(name)).exists()
    assert "_SmallKAttention" not in source


@pytest.mark.parametrize("heads", [8, 64])
@pytest.mark.parametrize("grid", (1, 7, 27, 28, 32))
@pytest.mark.parametrize("tokens", [1, 6, 11, 16, 32, 96, 128])
def test_main_constructor_propagates_head_geometry(heads, grid, tokens):
    def inert(*args, **kwargs):
        return SimpleNamespace(args=args, kwargs=kwargs)

    ns = dict(
        D=512,
        L2_CACHE_DISABLE=4,
        COMPRESSED_DECODE_UNROLL=1,
        COMPRESSED_DECODE_DEPTH=2,
        Fp4CacheDecoder=inert,
        QkvProjectionKernel=lambda *a, **kw: SimpleNamespace(
            args=a, k2=SimpleNamespace(base_m=kw.get("resident_m") or 16)
        ),
        CompactRotaryEmbeddingKernel=inert,
    )
    cls = _constructor("mega_mla_kernel.py", "MegaMlaKernel", ns)
    for strategy in ("indexed", "predecode"):
        obj = cls(
            640,
            128,
            128,
            heads=heads,
            tokens=tokens,
            grid=grid,
            cmp_decode_strategy=strategy,
        )
        assert obj.heads == heads and obj.proj.args == (tokens, heads)
        assert obj.split_kv_parts == select_split_kv_parts(
            heads, tokens, grid, 640, indexed=strategy == "indexed"
        )
        assert obj.native_attention == (
            use_native_attention(
                heads, 128, strategy == "indexed", tokens=tokens, grid=grid
            )
            and obj.split_kv_parts == 1
        )
        assert obj.resident_projection == bool(
            select_resident_projection(heads, tokens, grid, ub_bytes=253952)
        )
        assert not any(
            hasattr(obj, name)
            for name in ("qk", "pv", "attn", "compressed_cache_gather", "cv_tile_m")
        )


@pytest.mark.parametrize(
    "filename,class_name",
    [
        ("mega_mla_kernel.py", "MegaMlaKernel"),
        ("qkv_projection.py", "QkvProjectionKernel"),
    ],
)
def test_p1_selects_l0b_double_buffer_and_p3_unchanged(filename, class_name):
    tree = ast.parse((_sample_file(filename)).read_text(encoding="utf-8"))
    cls = next(
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == class_name
    )
    selected = []
    for fn in cls.body:
        if not isinstance(fn, ast.FunctionDef):
            continue
        for call in ast.walk(fn):
            if (
                isinstance(call, ast.Call)
                and ast.unparse(call.func) == "_create_projection_pipeline"
            ):
                depth = next(
                    (k.value for k in call.keywords if k.arg == "l0b_depth"), None
                )
                if depth is not None:
                    assert isinstance(depth, ast.Constant) and depth.value == 2
                    selected.append(fn.name)
    # Main mega already selected depth=2 for WqB before this change.
    assert selected == (
        ["_run_qa_kv_projection", "_run_projection_stages", "_dynamic_mega_mla"]
        if class_name == "MegaMlaKernel"
        else ["_run_qa_kv_projection"]
    )


def test_real_channel_factory_l0b_budget_and_default():
    tree = ast.parse((IMPL_DIR / "qkv_projection.py").read_text(encoding="utf-8"))
    fn = next(
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "_create_projection_pipeline"
    )
    ns = dict(
        get_scale_k_len=lambda _: 80,
        make_layout=lambda shape, *args, **kw: shape,
        MemLoc=SimpleNamespace(L1="L1", L0A="L0A", L0B="L0B", L0C="L0C"),
        Float8E4M3FN="fp8",
        Float8E8M0="e8m0",
        dtypes=SimpleNamespace(int8="i8", float32="f32"),
        RingBuffer=lambda loc, dtype, shape, **kw: SimpleNamespace(
            loc=loc, shape=shape, dtype=dtype, **kw
        ),
        Buffer=lambda loc, dtype, shape, **kw: SimpleNamespace(
            loc=loc, shape=shape, dtype=dtype, depth=1, **kw
        ),
        copy_options=lambda **kw: kw,
    )
    shared = ast.parse((IMPL_DIR / "mxfp8_matmul.py").read_text(encoding="utf-8"))
    factory = next(
        n
        for n in shared.body
        if isinstance(n, ast.FunctionDef) and n.name == "make_mx_channels"
    )
    exec(
        compile(
            ast.Module(body=[factory, fn], type_ignores=[]),
            "_create_projection_pipeline",
            "exec",
        ),
        ns,
    )
    for m in (16, 64, 96):
        pipeline = ns["_create_projection_pipeline"](
            m, 128, 256, 512, 2560, l0b_depth=2
        )
        assert pipeline["l1_b"].dtype == "fp8" and pipeline["l1_b"].depth == 4
        assert pipeline["l1_a"].depth == 4
        assert (
            sum(
                item.depth * math.prod(item.shape)
                for item in pipeline.values()
                if item.loc == "L1"
            )
            <= 512 * 1024
        )
        p1 = pipeline["l0b"]
        assert (p1.loc, p1.dtype, p1.shape, p1.depth) == ("L0B", "fp8", (128, 256), 2)
        assert p1.shape[0] * p1.shape[1] * p1.depth == 64 * 1024
    p3 = ns["_create_projection_pipeline"](16, 256, 128, 256, 1280)["l0b"]
    assert p3.depth == 1 and p3.shape == (256, 128)


@pytest.mark.parametrize("width", [512, 1280])
def test_rms_reference_rounds_before_reduce_and_numerator(width):
    # BF16 halfway values deliberately distinguish RN-even from FP32-direct RMS.
    values = torch.tensor([1 + 2**-8, 1 + 3 * 2**-8, -1 - 2**-8, -1 - 3 * 2**-8])
    accumulator = values.repeat(width // 4).reshape(1, width)
    gamma = torch.linspace(0.5, 1.5, width).reshape(1, width)
    rounded = torch.tensor([1.0, 1 + 2**-6, -1.0, -1 - 2**-6])
    rounded = rounded.repeat(width // 4).reshape(1, width)
    torch.testing.assert_close(
        accumulator.to(torch.bfloat16).float(), rounded, rtol=0, atol=0
    )
    expected = (
        rounded * torch.rsqrt(rounded.square().mean(-1, keepdim=True) + 1e-20) * gamma
    )
    actual = _rms_reference(accumulator, gamma)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    direct = (
        accumulator
        * torch.rsqrt(accumulator.square().mean(-1, keepdim=True) + 1e-20)
        * gamma
    )
    assert (actual - direct).abs().max() > 1e-3


@pytest.mark.parametrize(
    "method_name,math_method_name",
    [
        ("_rms_norm_quantize_query", "_rms_norm_quantize_query_row_vf"),
        ("_rms_norm_key_value_row_ub", "_rms_norm_key_value_row_vf"),
    ],
)
def test_rms_source_contract_preserves_rounded_input(method_name, math_method_name):
    tree = ast.parse((IMPL_DIR / "qkv_projection.py").read_text(encoding="utf-8"))
    cls = next(
        n
        for n in tree.body
        if isinstance(n, ast.ClassDef) and n.name == "QkvProjectionKernel"
    )
    fn = next(
        n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == method_name
    )
    bf16 = next(
        n
        for n in fn.body
        if isinstance(n, ast.Assign)
        and isinstance(n.targets[0], ast.Name)
        and n.targets[0].id == "h_bf16_ub"
    )
    assert isinstance(bf16.value, ast.Call) and bf16.value.func.id == "Buffer"
    assert ast.unparse(bf16.value.args[0]) == "MemLoc.UB"
    assert ast.unparse(bf16.value.args[1]) == "dtypes.bfloat16"
    assert ast.unparse(bf16.value.args[2]) == "make_layout((1, n))"
    math_fn = next(
        n
        for n in cls.body
        if isinstance(n, ast.FunctionDef) and n.name == math_method_name
    )
    calls = [n for n in ast.walk(math_fn) if isinstance(n, ast.Call)]
    narrow = next(
        n
        for n in calls
        if ast.unparse(n.func) == "rr.vcast"
        and ast.unparse(n.args[0]) == "rr.vload(h_ub, c * VECTOR_CHUNK_ELEMENTS)"
    )
    assert ast.unparse(narrow.args[1]) == "dtypes.bfloat16"
    assert any(
        k.arg == "rounding"
        and isinstance(k.value, ast.Constant)
        and k.value.value == "rn"
        for k in narrow.keywords
    )
    unpack = next(
        n
        for n in calls
        if ast.unparse(n.func) == "rr.vload_unpack"
        and ast.unparse(n.args[0]) == "h_bf16_ub"
    )
    assert any(
        k.arg == "unpack_mode" and ast.unparse(k.value) == "rr.UnpackMode.B16_TO_B32"
        for k in unpack.keywords
    )
    xf = next(
        n
        for n in ast.walk(math_fn)
        if isinstance(n, ast.Assign)
        and isinstance(n.targets[0], ast.Name)
        and n.targets[0].id == "xf"
    )
    assert ast.unparse(xf.value.func) == "rr.vcast"
    assert ast.unparse(xf.value.args[0].func) == "rr.vload_unpack"
    assert ast.unparse(xf.value.args[1]) == "dtypes.float32"
    packed = next(
        n
        for n in calls
        if ast.unparse(n.func) == "rr.vstore_pack"
        and ast.unparse(n.args[0]) == "h_bf16_ub"
    )
    barriers = [
        n.lineno
        for n in calls
        if ast.unparse(n.func) == "rr.vmem_bar" and n.args[0].value == "vst_vld"
    ]
    assert any(packed.lineno < line < unpack.lineno for line in barriers)
    assert any(
        ast.unparse(n.func) == "rr.vload" and ast.unparse(n.args[0]) == "xf_ub"
        for n in calls
    )
    # No new GM destination/copy or extra all-core synchronization in the helper.
    assert not any(ast.unparse(n.func) == "global_sync_all" for n in calls)
    assert not any(
        ast.unparse(n.func) == "mem_copy" and "h_bf16_ub" in ast.unparse(n)
        for n in calls
    )


@pytest.mark.parametrize("tile_m", [8, 16, 64])
@pytest.mark.parametrize("indexed", [False, True])
def test_online_live_memory_fits_hardware(tile_m, indexed):
    allocations = []

    def channel(loc, dtype, shape, depth=1, **kwargs):
        obj = SimpleNamespace(loc=loc, shape=shape, dtype=dtype, depth=depth)
        allocations.append(obj)
        return obj

    ns = dict(
        D=512,
        make_layout=lambda shape, **kw: shape,
        Buffer=channel,
        RingBuffer=channel,
        get_subblock_id=lambda: 0,
        _SplitKvCodec=lambda: None,
        MemLoc=SimpleNamespace(L1="L1", L0A="L0A", L0B="L0B", L0C="L0C", UB="UB"),
        dtypes=SimpleNamespace(bfloat16=2, float32=4, int32=4, uint8=1),
    )
    _constructor("attention_pipeline.py", "_SplitKvAttention", ns)(
        8, tile_m, 4, indexed=indexed
    )
    for loc, limit in (
        ("L1", 512 * 1024),
        ("L0A", 64 * 1024),
        ("L0B", 64 * 1024),
        ("L0C", 256 * 1024),
        ("UB", 253952),
    ):
        assert (
            sum(
                math.prod(a.shape) * a.dtype * a.depth
                for a in allocations
                if a.loc == loc
            )
            <= limit
        )


# ============================================================================
# Compressed-cache policy and CPU decoding
# ============================================================================


@pytest.mark.parametrize(
    "t,kc,rows,expected",
    [
        (8, 512, 640, "predecode"),
        (8, 512, 4096, "predecode"),
        (8, 512, 4224, "indexed"),
        (8, 2048, 16384, "predecode"),
        (8, 2048, 16512, "indexed"),
        (1, 512, 4096, "predecode"),
        (1, 512, 4224, "indexed"),
        (64, 512, 32768, "predecode"),
        (64, 512, 32896, "indexed"),
    ],
)
def test_policy_crossover(t, kc, rows, expected):
    assert choose_compressed_cache_decode_strategy(t, rows, kc) == expected


@pytest.mark.parametrize("policy", ["predecode", "indexed"])
def test_explicit_policy(policy):
    for rows in (128, 131072):
        assert choose_compressed_cache_decode_strategy(8, rows, 2048, policy) == policy


@pytest.mark.parametrize(
    "args",
    [
        (8, 640, 512, "invalid"),
        (0, 640, 512, "auto"),
        (8, 0, 512, "auto"),
        (8, 640, 0, "auto"),
        (True, 640, 512, "auto"),
        (8, 640, 512.0, "auto"),
    ],
)
def test_bad_policy_geometry(args):
    with pytest.raises(ValueError):
        choose_compressed_cache_decode_strategy(*args)


@pytest.mark.parametrize("heads", [8, 64])
@pytest.mark.parametrize("tokens", [6, 64, 128])
@pytest.mark.parametrize("grid", [28, 32])
def test_decode_policy_has_no_shape_specific_switch(heads, tokens, grid):
    boundary = max(4096, tokens * 512)
    geometry = dict(heads=heads, grid=grid, page_size=128, win_len=128)
    assert (
        choose_compressed_cache_decode_strategy(tokens, boundary, 512, **geometry)
        == "predecode"
    )
    assert (
        choose_compressed_cache_decode_strategy(tokens, boundary + 1, 512, **geometry)
        == "indexed"
    )
    assert (
        choose_compressed_cache_decode_strategy(
            tokens, boundary, 512, has_lengths=True, **geometry
        )
        == "predecode"
    )


def test_uniform_policy_with_length_metadata(business):
    op, values = business
    values["extra_indices_in_kvcache"] = torch.zeros(8, 2048, dtype=torch.int32)
    values["extra_k_cache"] = torch.zeros(128, 128, 1, 320, dtype=torch.uint8)
    for lengths in (
        {},
        {"extra_topk_length": torch.full((2,), 2048, dtype=torch.int32)},
        {},
    ):
        public.prepare_attention_arguments(op, **values, **lengths)
        assert op.selected_cmp_decode_strategy == "predecode"
        assert op._workspace["cmp_dec"].shape == (128, 128, 512)


def test_auto_workspace_short_long_short(business):
    op, values = business
    op.cmp_decode_strategy = "auto"
    args, _ = public.prepare_attention_arguments(op, **values)
    assert op.selected_cmp_decode_strategy == "predecode"
    assert op._workspace["cmp_dec"].shape == (5, 128, 512)
    values["extra_k_cache"] = torch.zeros(33, 128, 1, 320, dtype=torch.uint8)
    args, _ = public.prepare_attention_arguments(op, **values)
    assert op.selected_cmp_decode_strategy == "indexed"
    assert op._workspace["cmp_dec"].shape == (1, 1, 512)
    assert not set(op._workspace) & {"kg", "s", "p"}
    values["extra_k_cache"] = torch.zeros(5, 128, 1, 320, dtype=torch.uint8)
    args, _ = public.prepare_attention_arguments(op, **values)
    assert op.selected_cmp_decode_strategy == "predecode"
    assert op._workspace["cmp_dec"].shape == (5, 128, 512)


def test_same_geometry_forced_strategy_reallocates(business):
    op, values = business
    op.cmp_decode_strategy = "predecode"
    public.prepare_attention_arguments(op, **values)
    old = op._workspace
    op.cmp_decode_strategy = "indexed"
    public.prepare_attention_arguments(op, **values)
    assert old is not op._workspace
    assert op._workspace["cmp_dec"].numel() == 512


@pytest.mark.parametrize("length_kind", ["none", "batch", "token", "zero"])
@pytest.mark.parametrize("seed", [19, 31, 47])
def test_selected_decode_matches_full_reference(length_kind, seed):
    torch.manual_seed(seed)
    pages, ps, t, kc = 5, 128, 8, 512
    cache = torch.randint(0, 256, (pages, ps, 1, 320), dtype=torch.uint8)
    scales = torch.exp2(torch.randint(-12, 13, (pages, ps, 32)).float())
    cache[..., 256:] = scales.to(torch.bfloat16).view(torch.uint8).unsqueeze(2)
    idx = torch.randint(0, pages * ps, (t, kc), dtype=torch.int32)
    idx[:, :8] = torch.tensor([0, 127, 128, 639, 128, -1, -7, 0])
    lengths = {
        "none": None,
        "batch": torch.tensor([0, 257], dtype=torch.int32),
        "token": torch.tensor([0, 1, 127, 128, 129, 257, 511, 512], dtype=torch.int32),
        "zero": torch.zeros(t, dtype=torch.int32),
    }[length_kind]
    valid = valid_cmp_indices(idx, lengths)
    # Masked positive out-of-range entries must never be dereferenced.
    idx[~valid] = pages * ps + 100
    idx[:, 5:7] = -1
    valid = valid_cmp_indices(idx, lengths)
    full = dequantize_fp4(cache).reshape(-1, 512)
    safe = torch.where(valid, idx, 0).long()
    expected = full[safe]
    expected[~valid] = 0
    actual = decode_selected_cmp(cache, idx, lengths)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


# ============================================================================
# Sequence metadata and general page-table routing
# ============================================================================


def _meta():
    return dict(
        cu_seqlens_qo=torch.tensor([0, 2, 2, 5, 8], dtype=torch.int32),
        seqused_q=torch.tensor([1, 0, 2, 1], dtype=torch.int32),
        cache_seqlens=torch.tensor([129, 0, 256, 1], dtype=torch.int32),
        extra_cache_seqlens=torch.tensor([257, 0, 512, 128], dtype=torch.int32),
        block_table=torch.tensor([[1, 0], [-1, -1], [0, 1], [1, 0]], dtype=torch.int32),
        extra_block_table=torch.tensor(
            [[4, 2, 0, 1], [-1] * 4, [1, 3, 2, 4], [2, 1, 0, 4]], dtype=torch.int32
        ),
    )


def test_sequence_args_and_workspace_reuse(business, monkeypatch):
    op, values = business
    meta = _meta()
    # Metadata validation must never synchronize NPU values back to host.
    monkeypatch.setattr(torch.Tensor, "cpu", lambda *_: pytest.fail("unexpected D2H"))
    monkeypatch.setattr(
        torch.Tensor, "tolist", lambda *_: pytest.fail("unexpected metadata read")
    )
    legacy, _ = public.prepare_attention_arguments(op, **values)
    original_layout = op._workspace_layout
    args, _ = public.prepare_attention_arguments(op, **values, **meta)
    assert len(legacy) == 27 and len(args) == 31
    assert all(
        args[27 + i] is meta[n]
        for i, n in enumerate(
            ("cu_seqlens_qo", "seqused_q", "cache_seqlens", "extra_cache_seqlens")
        )
    )
    assert op._workspace_layout.regions == original_layout.regions
    assert op._workspace["seq_win_idx"].shape == (8, 128)
    assert op._workspace["seq_cmp_idx"].shape == (8, 512)
    assert op._workspace["seq_slot"].shape == (8,)
    workspace = _byte_workspace(op._workspace_layout.nbytes)
    public.prepare_attention_arguments(op, **values, **meta, workspace=workspace)
    assert op._workspace_storage.data_ptr() == workspace.data_ptr()
    legacy_again, _ = public.prepare_attention_arguments(op, **values)
    assert len(legacy_again) == 27 and op._sequence_config is None
    assert op._workspace_layout.regions == original_layout.regions


@pytest.mark.parametrize("spans", [[0, 1, 3, 8], [0, 0, 0, 0, 1, 1, 1, 2, 5, 8]])
def test_unequal_and_empty_batch_metadata(business, spans):
    op, values = business
    b = len(spans) - 1
    args, _ = public.prepare_attention_arguments(
        op,
        **values,
        cu_seqlens_qo=torch.tensor(spans, dtype=torch.int32),
        block_table=torch.ones(b, 2, dtype=torch.int32),
        extra_block_table=torch.ones(b, 4, dtype=torch.int32),
    )
    assert len(args) == 31 and op._sequence_config.batches == b


@pytest.mark.parametrize(
    "name", ["cu_seqlens_qo", "seqused_q", "cache_seqlens", "extra_cache_seqlens"]
)
@pytest.mark.parametrize(
    "bad",
    [
        torch.zeros(4, dtype=torch.int64),
        torch.zeros(2, 2, dtype=torch.int32),
        torch.zeros(8, dtype=torch.int32)[::2],
        torch.empty(0, dtype=torch.int32),
    ],
)
def test_invalid_sequence_metadata_rejected_before_allocation(business, name, bad):
    op, values = business
    meta = _meta()
    meta[name] = bad
    with pytest.raises(ValueError, match=name):
        public.prepare_attention_arguments(op, **values, **meta)
    assert not hasattr(op, "_workspace")


def test_batch_mismatch_and_kv_lengths_without_tables(business):
    op, values = business
    with pytest.raises(ValueError, match="same B"):
        public.prepare_attention_arguments(
            op, **values, **(_meta() | {"seqused_q": torch.zeros(3, dtype=torch.int32)})
        )
    for name in ("cache_seqlens", "extra_cache_seqlens"):
        with pytest.raises(ValueError, match="both block tables"):
            public.prepare_attention_arguments(
                op, **values, **{name: torch.ones(4, dtype=torch.int32)}
            )
    with pytest.raises(ValueError, match="cu_seqlens_qo"):
        public.prepare_attention_arguments(
            op, **values, seqused_q=torch.ones(3, dtype=torch.int32)
        )


def test_independent_topk_batch_or_query_modes(business):
    op, values = business
    public.prepare_attention_arguments(
        op,
        **values,
        **_meta(),
        topk_length=torch.ones(4, dtype=torch.int32),
        extra_topk_length=torch.ones(8, dtype=torch.int32),
    )
    assert (
        not op._sequence_config.win_topk_per_query
        and op._sequence_config.cmp_topk_per_query
    )
    with pytest.raises(ValueError, match="topk_length"):
        public.prepare_attention_arguments(
            op, **values, **_meta(), topk_length=torch.ones(2, dtype=torch.int32)
        )


def test_oracle_explicit_page_and_length_boundaries():
    # B=3, a zero-query request in the middle; Q1/Q3 padded, Q0/Q2 active.
    idx = torch.tensor([[0, 1, 2, 3, 4, -1, 2**30]] * 4, dtype=torch.int32)
    cu = torch.tensor([0, 2, 2, 4], dtype=torch.int32)
    used_q = torch.tensor([1, 0, 1], dtype=torch.int32)
    tables = torch.tensor([[2, 1], [-1, -1], [1, 2]], dtype=torch.int32)
    win, cmp, slot = filter_sequences(
        idx,
        idx,
        torch.tensor([4, 5, 6, 7], dtype=torch.int32),
        2,
        3,
        3,
        cu_seqlens_qo=cu,
        seqused_q=used_q,
        cache_seqlens=torch.tensor([3, 0, 1], dtype=torch.int32),
        extra_cache_seqlens=torch.tensor([4, 0, 4], dtype=torch.int32),
        block_table=tables,
        extra_block_table=tables,
        topk_length=torch.tensor([7, 0, 7], dtype=torch.int32),
        extra_topk_length=torch.tensor([2, 7, 3, 7], dtype=torch.int32),
    )
    assert win.tolist() == [
        [4, 5, 2, -1, -1, -1, -1],
        [-1] * 7,
        [2, -1, -1, -1, -1, -1, -1],
        [-1] * 7,
    ]
    assert cmp.tolist() == [
        [4, 5, -1, -1, -1, -1, -1],
        [-1] * 7,
        [2, 3, 4, -1, -1, -1, -1],
        [-1] * 7,
    ]
    # Q2 has an out-of-pool slot; Q1/Q3 must not scatter despite valid slots.
    assert slot.tolist() == [4, -1, -1, -1]


def test_common_query_metadata_export_and_cross_layer_reuse(business):
    op, values = business
    raw = _meta()
    args, _ = public.prepare_attention_arguments(
        op, **values, **raw, return_sequence_metadata=True
    )
    metadata = op._sequence_metadata_result
    assert len(args) == 32 and args[31] is metadata.query_info
    assert tuple(metadata.query_info.shape) == (8, 8)
    assert (
        metadata.query_info.untyped_storage().data_ptr()
        != op._workspace_storage.data_ptr()
    )
    # Simulate raw device stores, which do not bump Tensor's host version.
    metadata.query_info.data.fill_(17)
    old = metadata.query_info.clone()
    public.prepare_attention_arguments(
        op, **values, **raw, return_sequence_metadata=True
    )
    assert (
        op._sequence_metadata_result.query_info.data_ptr()
        != metadata.query_info.data_ptr()
    )
    torch.testing.assert_close(metadata.query_info, old, rtol=0, atol=0)
    # Another layer may use different indices, tables, KV lengths and page pool.
    layer = {
        name: value
        for name, value in raw.items()
        if name not in ("cu_seqlens_qo", "seqused_q")
    }
    layer["extra_block_table"] = layer["extra_block_table"].roll(1, 1)
    layer["extra_cache_seqlens"] = torch.ones(4, dtype=torch.int32)
    args, _ = public.prepare_attention_arguments(
        op, **values, **layer, sequence_metadata=metadata
    )
    assert (
        op._sequence_config.query_metadata_mode == "reuse"
        and args[31] is metadata.query_info
    )
    assert (
        args[12] is values["extra_indices_in_kvcache"]
        and args[18] is layer["extra_block_table"]
    )
    raw["seqused_q"].add_(0)
    with pytest.raises(ValueError, match="stale"):
        public.prepare_attention_arguments(
            op, **values, **layer, sequence_metadata=metadata
        )


def test_metadata_validation_has_no_d2h(business, monkeypatch):
    op, values = business
    metadata = AttentionSequenceMetadata(torch.empty(8, 8, dtype=torch.int32), 8, 4)
    monkeypatch.setattr(torch.Tensor, "cpu", lambda *_: pytest.fail("unexpected D2H"))
    monkeypatch.setattr(
        torch.Tensor, "tolist", lambda *_: pytest.fail("unexpected host read")
    )
    public.prepare_attention_arguments(op, **values, sequence_metadata=metadata)
    with pytest.raises(ValueError, match="replaces"):
        public.prepare_attention_arguments(
            op, **values, **_meta(), sequence_metadata=metadata
        )


@pytest.mark.ascendc_toolchain
@pytest.mark.parametrize(
    "heads,tokens,paged,strategy,packed,grid,k,slot_rows",
    [
        (16, 8, True, "indexed", True, 28, 640, 8),
        (64, 8, True, "predecode", True, 28, 640, 8),
        (16, 64, True, "indexed", True, 28, 640, 64),
        (16, 1, False, "indexed", True, 28, 640, 1),
        (16, 8, True, "indexed", False, 28, 640, 8),
        # Keep T fixed while varying the caller's slot capacity.
        (8, 8, False, "indexed", False, 28, 640, 8),
        (8, 8, False, "indexed", False, 28, 640, 65536),
        # One P0 filter worker owns all 14 rows. Grouped indices exceed UB.
        (8, 14, False, "indexed", True, 1, 3840, 14),
        # At T=16 the single-core schedule switches from one to two filter workers.
        (8, 15, False, "indexed", True, 1, 3328, 15),
        (8, 16, False, "indexed", True, 1, 3328, 16),
    ],
)
def test_sequence_mega_codegen(heads, tokens, paged, strategy, packed, grid, k, slot_rows):
    if shutil.which("bisheng") is None:
        pytest.skip("CANN bisheng unavailable; no AOT result")
    dsl = pytest.importorskip("cannbotdsl")
    from mega_mla.impl.mega_mla_kernel import MegaMlaKernel
    from mega_mla.mega_mla import MegaMlaOp
    from mega_mla.impl.attention_sequence_filter import AttentionSequenceFilter

    t, h, b, nc = tokens, heads, 3 if packed else 4, 42
    cu = torch.zeros(b + 1, dtype=torch.int32)
    used = torch.zeros(b, dtype=torch.int32)
    wi, ci = torch.zeros(b, 2, dtype=torch.int32), torch.zeros(b, 8, dtype=torch.int32)
    cfg = validate_attention_sequences(
        t,
        torch.device("cpu"),
        cu_seqlens_qo=cu if packed else None,
        seqused_q=used,
        cache_seqlens=used if paged else None,
        extra_cache_seqlens=used if paged else None,
        block_table=wi if paged else None,
        extra_block_table=ci if paged else None,
        topk_length=used,
        extra_topk_length=torch.zeros(t, dtype=torch.int32),
    )
    layout = AttentionWorkspaceLayout(t, h, k, nc, 128, strategy, filter_indices=True, grid=grid)
    dt = dsl.dtypes
    shapes = [
        ((t, 5120), dt.bfloat16),
        ((1, 1280), dt.float32),
        ((1, 512), dt.float32),
        ((1280, 5120), dt.float8_e4m3fn),
        ((512, 5120), dt.float8_e4m3fn),
        ((h * 512, 1280), dt.float8_e4m3fn),
        ((1280, 80, 2), dt.float8_e8m0),
        ((512, 80, 2), dt.float8_e8m0),
        ((h * 512, 20, 2), dt.float8_e8m0),
        ((4, 128, 1, 544), dt.uint8),
        ((nc, 128, 1, 320), dt.uint8),
        ((t, 128), dt.int32),
        ((t, k - 128), dt.int32),
        ((1, h), dt.float32),
        ((t, 32), dt.float32),
        ((t, 32), dt.float32),
        ((slot_rows,), dt.int32),
        ((b, 2) if paged else (t, 128), dt.int32),
        ((b, 8) if paged else (t, k - 128), dt.int32),
        ((b,), dt.int32),
        ((t,), dt.int32),
        ((t, h, 512), dt.bfloat16),
        ((layout.nbytes // 4,), dt.float32),
        ((layout.nbytes // 2,), dt.bfloat16),
        ((layout.nbytes,), dt.float8_e4m3fn),
        ((layout.nbytes,), dt.float8_e8m0),
        ((layout.nbytes // 4,), dt.int32),
        ((b + 1,) if packed else (t, 128), dt.int32),
        ((b,), dt.int32),
        ((b,) if paged else (t, 128), dt.int32),
        ((b,) if paged else (t, 128), dt.int32),
    ]
    op = MegaMlaOp(grid=grid, heads=h, cmp_decode_strategy=strategy, dynamic_shapes=False)
    op.kernel = MegaMlaKernel(
        k,
        128,
        128,
        tokens=t,
        grid=grid,
        heads=h,
        cmp_decode_strategy=strategy,
        workspace_layout=layout,
    )
    op.kernel.sequence_filter = AttentionSequenceFilter(cfg, 128, 128, k - 128)
    fn = dsl.compile(
        op._launch_mega_mla_with_seqlens,
        *(
            dsl.TensorSpec(s, d, storage_format="nz" if i in (3, 4, 5) else "nd")
            for i, (s, d) in enumerate(shapes)
        ),
    )
    try:
        assert Path(fn.so_path).is_file()
    finally:
        fn.close()


@pytest.mark.npu
@pytest.mark.parametrize(
    "columns", [1, 64, 65, 8193]
)
@pytest.mark.parametrize("mode", ["none", "export", "reuse"])
def test_general_page_table_routes_device(columns, mode):
    _exercise_general_page_routes(columns, mode, 8, 512)


@pytest.mark.npu
@pytest.mark.parametrize("columns,mode", [(257, "export"), (8193, "reuse")])
def test_general_page_table_routes_t64_device(columns, mode):
    _exercise_general_page_routes(columns, mode, 64, 2048)


@pytest.mark.npu
@pytest.mark.parametrize("mode", ["none", "export", "reuse"])
def test_general_page_table_sparse_segments_device(mode):
    # Selected pages occupy segments 0, 1 and 4; segments 2/3 stay empty.
    _exercise_general_page_routes(32769, mode, 8, 512, sparse=True)


@pytest.mark.npu
@pytest.mark.parametrize("columns", [1, 65, 8192])
def test_grouped_sequence_page_routes_device(columns):
    _exercise_general_page_routes(columns, "none", 96, 512, grouped=True)


def _exercise_general_page_routes(
    columns, mode, tokens, cmp_len, sparse=False, grouped=False
):
    dsl = pytest.importorskip("cannbotdsl")
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU unavailable")
    AttentionSequenceRouteProbe = _device_probes().AttentionSequenceRouteProbe
    torch.npu.set_device(0)
    torch.manual_seed(133 + columns)
    capacity = columns * 128
    cu = torch.tensor([0, 2, 2, 5, tokens], dtype=torch.int32)
    uq = torch.tensor([1, 0, 2, tokens - 6], dtype=torch.int32)
    uw = torch.tensor([capacity, 0, max(0, capacity - 9), capacity], dtype=torch.int32)
    uc = uw.clone()
    wi = torch.randint(capacity, (tokens, 128), dtype=torch.int32)
    ci = torch.randint(capacity, (tokens, cmp_len), dtype=torch.int32)
    edge = torch.tensor(
        [
            0,
            capacity - 1,
            capacity,
            -1,
            -7,
            63 * 128,
            64 * 128,
            83 * 128,
            127 * 128,
            8191 * 128,
            8192 * 128,
            (columns - 1) * 128,
        ],
        dtype=torch.int32,
    )
    wi[:, : len(edge)], ci[:, : len(edge)] = edge, edge
    if sparse:
        wi = edge.repeat((tokens, (128 + len(edge) - 1) // len(edge)))[
            :, :128
        ].contiguous()
        ci = edge.repeat((tokens, (cmp_len + len(edge) - 1) // len(edge)))[
            :, :cmp_len
        ].contiguous()
    wt = torch.randint(4, (4, columns), dtype=torch.int32)
    ct = torch.randint(84, (4, columns), dtype=torch.int32)
    wt[2, -1], ct[2, -1] = -1, 84
    wl = torch.arange(tokens, dtype=torch.int32).mul(37).remainder(129)
    cl = torch.arange(tokens, dtype=torch.int32).mul(73).remainder(cmp_len + 1)
    wl[0], cl[0] = 128, cmp_len
    slots = torch.tensor(
        [128, 0, 256, 511, 512, -1, 127, 129], dtype=torch.int32
    ).repeat((tokens + 7) // 8)[:tokens]
    cpu = dict(
        cu_seqlens_qo=cu,
        seqused_q=uq,
        cache_seqlens=uw,
        extra_cache_seqlens=uc,
        block_table=wt,
        extra_block_table=ct,
        topk_length=wl,
        extra_topk_length=cl,
    )
    values = [wi, ci, wl, cl, wt, ct, cu, uq, uw, uc, slots]
    inputs = [v.npu() for v in values]
    meta = query_metadata_reference(tokens, cu, uq).npu()
    config_args = {name: value.npu() for name, value in cpu.items()}
    if mode == "reuse":
        config_args.pop("cu_seqlens_qo")
        config_args.pop("seqused_q")
        config_args["sequence_metadata"] = AttentionSequenceMetadata(meta, tokens, 4)
    config = validate_attention_sequences(
        tokens,
        inputs[0].device,
        **config_args,
        return_sequence_metadata=mode == "export",
    )
    outputs = [
        torch.empty_like(inputs[0]),
        torch.empty_like(inputs[1]),
        torch.empty_like(inputs[10]),
    ]
    arguments = inputs + outputs + [meta]
    grid = int(torch.npu.get_device_properties(0).vector_core_num)
    probe = AttentionSequenceRouteProbe(config, cmp_len, grid, grouped=grouped)
    specs = [dsl.TensorSpec(tuple(v.shape), dsl.dtypes.int32) for v in arguments]
    compiled = dsl.compile(probe.run, *specs)
    pressure = BenchmarkCachePressure() if grouped else None
    for repeat in range(3):
        if repeat == 1:
            if grouped:
                cu = torch.tensor([0, 1, 1, 4, tokens], dtype=torch.int32)
                cpu["cu_seqlens_qo"] = cu
                inputs[6].copy_(cu.npu())
            cpu["block_table"] = wt.roll(1, 1)
            cpu["extra_block_table"] = ct.roll(1, 1)
            cpu["cache_seqlens"] = torch.tensor(
                [1, 0, capacity, 128], dtype=torch.int32
            )
            cpu["extra_cache_seqlens"] = torch.tensor(
                [capacity, 0, 1, capacity], dtype=torch.int32
            )
        if repeat == 2:
            cpu["seqused_q"] = torch.zeros(4, dtype=torch.int32)
        for index, name in (
            (4, "block_table"),
            (5, "extra_block_table"),
            (7, "seqused_q"),
            (8, "cache_seqlens"),
            (9, "extra_cache_seqlens"),
        ):
            inputs[index].copy_(cpu[name].npu())
        expected_meta = query_metadata_reference(tokens, cu, cpu["seqused_q"])
        if mode == "reuse":
            meta.copy_(expected_meta.npu())
        for output in outputs:
            output.fill_(12345)
        if pressure is not None:
            pressure.apply()
        compiled(*arguments)
        torch.npu.synchronize()
        expected = filter_sequences(wi, ci, slots, 128, 4, 84, **cpu)
        for actual, reference in zip(outputs, expected):
            torch.testing.assert_close(actual.cpu(), reference, rtol=0, atol=0)
        if mode != "none":
            torch.testing.assert_close(meta.cpu(), expected_meta, rtol=0, atol=0)
        torch.testing.assert_close(inputs[0].cpu(), wi, rtol=0, atol=0)
        torch.testing.assert_close(inputs[1].cpu(), ci, rtol=0, atol=0)
    print("GENERAL_PAGE_ROUTE_PASS", columns, mode, tokens, cmp_len, flush=True)


@pytest.mark.npu
def test_general_page_table_int32_capacity_device():
    """A 2**31 exclusive capacity must still accept INT_MAX as an index."""
    dsl = pytest.importorskip("cannbotdsl")
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU unavailable")
    AttentionSequenceRouteProbe = _device_probes().AttentionSequenceRouteProbe
    torch.npu.set_device(0)
    columns = 1 << 24
    table = torch.zeros((1, columns), dtype=torch.int32)
    table[0, -1] = 3
    wi = torch.full((1, 128), 2147483647, dtype=torch.int32)
    wi[0, 0], wi[0, 1], wi[0, 2] = 2147483520, -1, -7
    ci = wi.clone()
    topk = torch.tensor([127], dtype=torch.int32)
    cu = torch.tensor([0, 1], dtype=torch.int32)
    used = torch.ones(1, dtype=torch.int32)
    slot = torch.tensor([128], dtype=torch.int32)
    idx, table_npu, topk_npu, cu_npu, used_npu, slot_npu = [
        v.npu() for v in (wi, table, topk, cu, used, slot)
    ]
    cfg = validate_attention_sequences(
        1,
        idx.device,
        cu_seqlens_qo=cu_npu,
        seqused_q=used_npu,
        block_table=table_npu,
        extra_block_table=table_npu,
        topk_length=topk_npu,
        extra_topk_length=topk_npu,
    )
    outputs = [torch.empty_like(idx), torch.empty_like(idx), torch.empty_like(slot_npu)]
    args = [
        idx,
        idx,
        topk_npu,
        topk_npu,
        table_npu,
        table_npu,
        cu_npu,
        used_npu,
        used_npu,
        used_npu,
        slot_npu,
        *outputs,
        torch.zeros((1, 8), dtype=torch.int32, device="npu"),
    ]
    probe = AttentionSequenceRouteProbe(
        cfg, 128, int(torch.npu.get_device_properties(0).vector_core_num)
    )
    fn = dsl.compile(
        probe.run, *[dsl.TensorSpec(tuple(v.shape), dsl.dtypes.int32) for v in args]
    )
    for page in (3, -1, 2):
        table[0, -1] = page
        table_npu[0, -1] = page
        for out in outputs:
            out.fill_(54321)
        fn(*args)
        torch.npu.synchronize()
        expected = filter_sequences(
            wi,
            ci,
            slot,
            128,
            4,
            84,
            cu_seqlens_qo=cu,
            seqused_q=used,
            block_table=table,
            extra_block_table=table,
            topk_length=topk,
            extra_topk_length=topk,
        )
        for actual, reference in zip(outputs, expected):
            torch.testing.assert_close(actual.cpu(), reference, rtol=0, atol=0)
    print("GENERAL_PAGE_INT32_CAPACITY_PASS", columns, flush=True)


# ============================================================================
# Full mega AOT and NPU regression cases
# ============================================================================


def _dsl():
    return pytest.importorskip("cannbotdsl", reason="CANNBotDSL wheel unavailable")


def _compile_mega(heads, tokens, grid, strategy="predecode", nc=5, length_stride=0):
    if shutil.which("bisheng") is None:
        pytest.skip("CANN bisheng toolchain unavailable; no AOT result")
    dsl = _dsl()
    from mega_mla.impl.mega_mla_kernel import MegaMlaKernel
    from mega_mla.mega_mla import MegaMlaOp

    dt, spec = dsl.dtypes, dsl.TensorSpec
    t, h, k, ps = tokens, heads, 640, 128
    from mega_mla.impl.attention_workspace import AttentionWorkspaceLayout

    layout = AttentionWorkspaceLayout(t, h, k, nc, ps, strategy, grid=grid)
    win_lengths = (t // length_stride,) if length_stride else (t, 128)
    cmp_lengths = (t // length_stride,) if length_stride else (t, 512)
    shapes = [
        ((t, 5120), dt.bfloat16),
        ((1, 1280), dt.float32),
        ((1, 512), dt.float32),
        ((1280, 5120), dt.float8_e4m3fn),
        ((512, 5120), dt.float8_e4m3fn),
        ((h * 512, 1280), dt.float8_e4m3fn),
        ((1280, 80, 2), dt.float8_e8m0),
        ((512, 80, 2), dt.float8_e8m0),
        ((h * 512, 20, 2), dt.float8_e8m0),
        ((2, ps, 1, 544), dt.uint8),
        ((nc, ps, 1, 320), dt.uint8),
        ((t, 128), dt.int32),
        ((t, 512), dt.int32),
        ((1, h), dt.float32),
        ((t, 32), dt.float32),
        ((t, 32), dt.float32),
        ((t,), dt.int32),
        ((t, 128), dt.int32),
        ((t, 512), dt.int32),
        (win_lengths, dt.int32),
        (cmp_lengths, dt.int32),
        ((t, h, 512), dt.bfloat16),
        ((layout.nbytes // 4,), dt.float32),
        ((layout.nbytes // 2,), dt.bfloat16),
        ((layout.nbytes,), dt.float8_e4m3fn),
        ((layout.nbytes,), dt.float8_e8m0),
        ((layout.nbytes // 4,), dt.int32),
    ]
    op = MegaMlaOp(grid=grid, heads=heads, cmp_decode_strategy=strategy)
    op.kernel = MegaMlaKernel(
        k,
        ps,
        128,
        tokens=t,
        grid=grid,
        heads=h,
        win_length_stride=length_stride,
        cmp_length_stride=length_stride,
        cmp_decode_strategy=strategy,
        workspace_layout=layout,
    )
    specs = [
        spec(shape, dtype, storage_format="nz" if i in (3, 4, 5) else "nd")
        for i, (shape, dtype) in enumerate(shapes)
    ]
    fn = dsl.compile(op._launch_mega_mla, *specs)
    try:
        assert fn.so_path and Path(fn.so_path).is_file()
    finally:
        fn.close()


@pytest.mark.ascendc_toolchain
@pytest.mark.parametrize("heads", [8, 16, 64])
@pytest.mark.parametrize(
    "tokens,grid", [(1, 28), (8, 28), (8, 32), (16, 28), (16, 32), (64, 32), (100, 28)]
)
def test_full_mega_head_specialization_codegen(heads, tokens, grid):
    _compile_mega(heads, tokens, grid)


@pytest.mark.ascendc_toolchain
@pytest.mark.parametrize(
    "heads,tokens,strategy",
    [
        (8, 6, "indexed"),
        (16, 6, "indexed"),
        (16, 1, "predecode"),
        (8, 11, "indexed"),
        (16, 12, "predecode"),
    ],
)
def test_small_token_grid32_codegen(heads, tokens, strategy):
    _compile_mega(heads, tokens, 32, strategy=strategy, nc=42)


def _run_with_workspace_views(op, *inputs, **options):
    """Use the existing private launch path to retain DFX views only in tests."""
    nbytes = public.get_workspace_size(
        inputs[0].shape[0],
        op.heads,
        inputs[11].shape[1] + inputs[12].shape[1],
        inputs[10].shape[0],
        grid=op.grid,
        page_size=op.page_size,
        compressed_page_size=inputs[10].shape[1],
        win_len=op.win_len,
        cmp_decode_strategy=op.cmp_decode_strategy,
        dynamic_shapes=getattr(op, "dynamic_shapes", False),
        has_seqlens=any(
            options.get(name) is not None
            for name in (
                "cu_seqlens_qo",
                "seqused_q",
                "cache_seqlens",
                "extra_cache_seqlens",
                "sequence_metadata",
            )
        ),
        has_topk_lengths=any(
            options.get(name) is not None
            for name in ("topk_length", "extra_topk_length")
        ),
    )
    previous = getattr(op, "_workspace_storage", None)
    workspace = (
        previous.view(torch.uint8)
        if previous is not None and previous.numel() * 4 >= nbytes
        else _byte_workspace(nbytes, inputs[0].device)
    )
    args, out = public.prepare_attention_arguments(
        op, *inputs, **options, workspace=workspace
    )
    op._compile_and_run(
        *args,
        topk_length=options.get("topk_length"),
        extra_topk_length=options.get("extra_topk_length"),
        sequence_config=op._sequence_config,
        hidden_states_scale=options.get("hidden_states_scale"),
        cache_batch_stride=(
            0
            if options.get("block_table") is None or op._sequence_config is not None
            else inputs[0].shape[0] // options["block_table"].shape[0]
        ),
    )
    return out


def _check_attention_staging(op, qb, gathered, invalid, sink, output):
    """Check produced boundaries; split-KV has FP32 partials instead of KG/S/P."""
    assert not set(op._workspace) & {"kg", "s", "p"}
    if "partial_o" not in op._workspace:
        torch.testing.assert_close(
            output.cpu(),
            _attention_reference(qb, gathered, invalid, sink),
            rtol=0.01,
            atol=0.002,
        )
        return
    parts = op.kernel.split_kv_parts
    tokens, heads, width = qb.shape
    partial = op._workspace["partial_o"].cpu()
    state = op._workspace["softmax_stats"].cpu()[..., :2]
    assert torch.isfinite(partial).all() and torch.isfinite(state).all()
    for token in range(tokens):
        for part in range(parts):
            columns = torch.cat(
                [
                    torch.arange(tile * 64, (tile + 1) * 64)
                    for tile in range(part, gathered.shape[1] // 64, parts)
                ]
            )
            scores = qb[token].float() @ gathered[token, columns].float().T
            scores[:, invalid[token, columns]] = -torch.inf
            expected_max = torch.maximum(scores.amax(-1), sink.flatten()).clamp_min(
                torch.finfo(torch.float32).min
            )
            expected_sum = (scores - expected_max[:, None]).exp().sum(-1)
            if part == 0:
                expected_sum += (sink.flatten() - expected_max).exp()
            torch.testing.assert_close(
                state[token, part, :, 0], expected_max, rtol=0.01, atol=0.002
            )
            torch.testing.assert_close(
                state[token, part, :, 1], expected_sum, rtol=0.01, atol=0.002
            )
    coefficient = (state[..., 0] - state[..., 0].amax(1, keepdim=True)).exp()
    denominator = (coefficient * state[..., 1]).sum(1)
    nonempty = (~invalid).any(-1)[:, None] | torch.isfinite(sink)
    assert torch.equal(denominator > 0, nonempty)
    merged = (partial * coefficient[..., None]).sum(1) / denominator.clamp_min(1)[
        ..., None
    ]
    torch.testing.assert_close(output.cpu(), merged.bfloat16(), rtol=0.01, atol=0.002)


def _device_test_grid(grid):
    """All blocks must be resident together for the cross-core barrier."""
    limit = public.available_aic_count(0)
    if grid is None:
        return limit
    if grid > limit:
        pytest.skip(f"grid={grid} exceeds current stream AIC/AIV limit {limit}")
    return grid


def test_device_grid_respects_stream_limit(monkeypatch):
    monkeypatch.setattr(public, "available_aic_count", lambda _: 28)
    assert _device_test_grid(None) == 28
    assert _device_test_grid(28) == 28
    with pytest.raises(pytest.skip.Exception, match="grid=32.*limit 28"):
        _device_test_grid(32)

    monkeypatch.setattr(public, "available_aic_count", lambda _: 32)
    assert _device_test_grid(None) == 32
    assert _device_test_grid(28) == 28
    assert _device_test_grid(32) == 32


def _exercise_attention(
    heads,
    tokens,
    use_lengths,
    monkeypatch,
    cmp_pages=5,
    k_attn=640,
    cmp_strategy="auto",
    reuse_op=None,
    return_result=False,
    win_pages=2,
    slot_override=None,
    update_kv_gamma=False,
    cache_batch=None,
    sequence_case=False,
    sequence_cmp_table_columns=4,
    sequence_high_pages=False,
    compressed_page_size=128,
    window_page_padding=0,
    compressed_page_padding=0,
    cache_storage_offset=0,
    switch_cache_layout=False,
    grid=None,
    poison_zero=False,
    empty_sink=False,
    constant_projection=False,
    dynamic_shapes=True,
):
    """K640: independent FP32 projection math, including H64/T64 CV path."""
    _dsl()
    torch_npu = pytest.importorskip("torch_npu", reason="torch_npu unavailable")
    import torch

    if not torch.npu.is_available():
        pytest.skip("Ascend NPU unavailable")
    torch.npu.set_device(0)
    # Retain generated ASC separately for every specialization and test case.
    import os

    dump_root = os.environ.get("CANNBOTDSL_DUMP_DIR")
    if dump_root:
        dump_dir = Path(dump_root) / f"h{heads}_t{tokens}"
        dump_dir.mkdir(parents=True, exist_ok=True)
        monkeypatch.setenv("CANNBOTDSL_DUMP_DIR", str(dump_dir))
    from mega_mla.mega_mla import MegaMlaOp

    torch.manual_seed(31)
    torch.set_num_threads(4)
    grid = _device_test_grid(grid)
    t, d, k, ps = tokens, 512, k_attn, 128
    cps = compressed_page_size
    x = (torch.randn(t, 5120) * 0.1).to(torch.bfloat16)
    gfq, gfk = torch.rand(1, 1280) + 0.5, torch.rand(1, 512) + 0.5
    weights = [
        (torch.randn(n, width) * 0.05).to(torch.float8_e4m3fn)
        for n, width in ((1280, 5120), (512, 5120), (heads * d, 1280))
    ]
    scales = [
        torch.full((n, width // 64, 2), 125, dtype=torch.uint8).view(
            torch.float8_e8m0fnu
        )
        for n, width in ((1280, 5120), (512, 5120), (heads * d, 1280))
    ]
    if constant_projection:
        x.fill_(1 / 8)
        gfq.fill_(1)
        gfk.fill_(1)
        weights = [torch.full(w.shape, 1 / 64).to(w.dtype) for w in weights]
    xq = _mx_round(x)
    qr = xq @ weights[0].float().T * 0.25
    # Match the existing continuous-KV cache oracle: CPU FP32 GEMM can land on a BF16
    # midpoint beside the exact dot product. Restore the FP32 projection
    # boundary after independent FP64 accumulation; keep byte-exact cache checks.
    kv = (xq.double() @ weights[1].double().T * 0.25).float()
    qnorm = _rms_reference(qr, gfq)
    kvnorm = _rms_reference(kv, gfk).to(torch.bfloat16)
    qfull = (_mx_round(qnorm) @ weights[2].float().T * 0.25).to(torch.bfloat16)
    theta = torch.randn(t, 32)
    if constant_projection:
        theta.zero_()
    cos, sin = theta.cos(), theta.sin()
    qb = (
        _rope_cpu(qfull.reshape(t, heads, d), cos[:, None], sin[:, None]).float()
        / d**0.5
    ).to(torch.bfloat16)
    rotated_kv = _rope_cpu(kvnorm, cos, sin)
    win_cpu = quantize_fp8((torch.randn(win_pages, ps, 1, d) * 0.1).to(torch.bfloat16))
    cmp_cpu = quantize_fp4((torch.randn(cmp_pages, cps, 1, d) * 0.1).to(torch.bfloat16))
    indices_in_kvcache = torch.randint(ps, win_pages * ps, (t, 128), dtype=torch.int32)
    extra_indices_in_kvcache = torch.randint(
        0, cmp_pages * cps, (t, k - 128), dtype=torch.int32
    )
    indices_in_kvcache[:, ::7] = -1
    extra_indices_in_kvcache[:, ::11] = -1
    extra_indices_in_kvcache[:, :8] = torch.tensor(
        [0, cps - 1, cps, cmp_pages * cps - 1, cps, -1, -7, 0], dtype=torch.int32
    )
    slot = (
        torch.arange(ps, ps + t, dtype=torch.int32)
        if slot_override is None
        else slot_override.clone()
    )
    call_tables = {}
    input_win_idx, input_cmp_idx = indices_in_kvcache, extra_indices_in_kvcache
    if cache_batch is not None:
        assert t % cache_batch == 0 and win_pages > 2 * cache_batch
        assert cmp_pages > 2 * cache_batch
        query_count = t // cache_batch
        win_columns = (win_pages - 1) // cache_batch
        cmp_columns = (cmp_pages - 1) // cache_batch
        # 非连续、请求间互不重叠的页表，不能靠恒等映射或固定batch=0过关。
        win_table = (
            (torch.randperm(win_pages - 1)[: cache_batch * win_columns] + 1)
            .to(torch.int32)
            .reshape(cache_batch, win_columns)
        )
        cmp_table = (
            (torch.randperm(cmp_pages - 1)[: cache_batch * cmp_columns] + 1)
            .to(torch.int32)
            .reshape(cache_batch, cmp_columns)
        )
        input_win_idx = torch.randint(0, win_columns * ps, (t, 128), dtype=torch.int32)
        input_cmp_idx = torch.randint(
            0, cmp_columns * cps, (t, k - 128), dtype=torch.int32
        )
        for logical, columns, route_ps in (
            (input_win_idx, win_columns, ps),
            (input_cmp_idx, cmp_columns, cps),
        ):
            logical[:, ::7] = -1
            logical[:, :8] = torch.tensor(
                [
                    -1,
                    -7,
                    0,
                    route_ps - 1,
                    route_ps,
                    columns * route_ps - 1,
                    route_ps,
                    0,
                ],
                dtype=torch.int32,
            )
        # 独立CPU参考逐请求查表；设备只接收未映射的逻辑索引。
        batch_ids = torch.arange(t) // query_count

        def physical(logical, table, route_ps=ps):
            valid = logical >= 0
            safe = logical.clamp_min(0).long()
            pages = table[batch_ids[:, None], safe // route_ps].long()
            return torch.where(valid, pages * route_ps + safe % route_ps, logical).to(
                torch.int32
            )

        indices_in_kvcache = physical(input_win_idx, win_table)
        extra_indices_in_kvcache = physical(input_cmp_idx, cmp_table, cps)
        slot = (win_table[batch_ids, 0] * ps + torch.arange(t) % query_count).to(
            torch.int32
        )
        call_tables = {
            "block_table": win_table.npu(),
            "extra_block_table": cmp_table.npu(),
        }
    input_slot = slot
    if sequence_case:
        assert not use_lengths and cache_batch is None and t >= 6
        # Unequal packed requests, an empty request, inactive Q rows and mixed
        # batch/query TopK lengths. Poisoned indices must never reach page loads.
        seq_cpu = dict(
            cu_seqlens_qo=torch.tensor([0, 2, 2, 5, t], dtype=torch.int32),
            seqused_q=torch.tensor([1, 0, 2, t - 6], dtype=torch.int32),
            cache_seqlens=torch.tensor([129, 0, 256, 1], dtype=torch.int32),
            extra_cache_seqlens=torch.tensor([257, 0, 512, 127], dtype=torch.int32),
            block_table=(torch.randperm(win_pages - 1)[:8] + 1)
            .to(torch.int32)
            .reshape(4, 2),
            extra_block_table=(torch.randperm(cmp_pages - 1)[:16] + 1)
            .to(torch.int32)
            .reshape(4, 4),
            topk_length=torch.tensor([64, 0, 128, 3], dtype=torch.int32),
            extra_topk_length=(torch.arange(t, dtype=torch.int32) * 73).remainder(
                k - 128 + 1
            ),
        )
        # Exercise negative and out-of-pool page IDs, including in-place rolls.
        seq_cpu["block_table"][2, 1] = -1
        seq_cpu["extra_block_table"][2, 2] = cmp_pages
        seq_cpu["extra_block_table"][2, 3] = -1
        if sequence_cmp_table_columns > 4:
            seq_cpu["extra_block_table"] = torch.cat(
                (
                    seq_cpu["extra_block_table"],
                    torch.full(
                        (4, sequence_cmp_table_columns - 4), -1, dtype=torch.int32
                    ),
                ),
                dim=1,
            )
        if sequence_case == "fixed":
            seq_cpu.pop("cu_seqlens_qo")
        input_win_idx = torch.randint(0, 256, (t, 128), dtype=torch.int32)
        input_cmp_idx = torch.randint(0, 512, (t, k - 128), dtype=torch.int32)
        for idx in (input_win_idx, input_cmp_idx):
            idx[:, :8] = torch.tensor(
                [0, 127, 128, 255, 256, -1, -7, 2**30], dtype=torch.int32
            )
        ids = (
            torch.arange(t) // (t // 4)
            if sequence_case == "fixed"
            else torch.tensor([0, 0, 2, 2, 2] + [3] * (t - 5))
        )
        if sequence_high_pages:
            columns = sequence_cmp_table_columns
            seq_cpu["extra_block_table"] = torch.randint(
                1, cmp_pages, (4, columns), dtype=torch.int32
            )
            seq_cpu["extra_block_table"][2, -1] = cmp_pages
            seq_cpu["extra_cache_seqlens"] = torch.tensor(
                [columns * cps, 0, columns * cps - 7, columns * cps], dtype=torch.int32
            )
            input_cmp_idx = torch.randint(
                columns * cps, (t, k - 128), dtype=torch.int32
            )
            edges = torch.tensor(
                [
                    0,
                    127,
                    63 * cps,
                    64 * cps,
                    83 * cps,
                    127 * cps,
                    8191 * cps,
                    8192 * cps,
                    columns * cps - 1,
                    columns * cps,
                    -1,
                    2**30,
                ],
                dtype=torch.int32,
            )
            input_cmp_idx[:, : len(edges)] = edges
        input_slot = seq_cpu["block_table"][ids, 0] * ps + torch.arange(
            t, dtype=torch.int32
        )
        indices_in_kvcache, extra_indices_in_kvcache, slot = filter_sequences(
            input_win_idx,
            input_cmp_idx,
            input_slot,
            ps,
            win_pages,
            cmp_pages,
            compressed_page_size=cps,
            **seq_cpu,
        )
        call_tables = {name: value.npu() for name, value in seq_cpu.items()}
    sink = torch.randn(1, heads)
    if empty_sink:
        sink.fill_(-torch.inf)
        for index in (
            indices_in_kvcache,
            extra_indices_in_kvcache,
            input_win_idx,
            input_cmp_idx,
        ):
            index.fill_(-1)
    golden_win = win_cpu.clone()
    valid_slot = slot >= ps
    encoded_kv = quantize_fp8(rotated_kv.reshape(1, t, 1, d)).reshape(t, 544)
    golden_win.view(-1, 544)[slot[valid_slot].long()] = encoded_kv[valid_slot]
    wd = dequantize_fp8(golden_win).reshape(-1, d)
    cd = dequantize_fp4(cmp_cpu).reshape(-1, d)
    gathered = torch.cat(
        (
            wd[indices_in_kvcache.clamp_min(0).long()],
            cd[extra_indices_in_kvcache.clamp_min(0).long()],
        ),
        1,
    )
    invalid_base = torch.cat((indices_in_kvcache < 0, extra_indices_in_kvcache < 0), 1)
    raw_gathered = gathered.clone()
    invalid = invalid_base.clone()
    call_lengths = {}
    if use_lengths:
        batch = t if use_lengths == "token" else 2
        if use_lengths == "token":
            win_lengths = torch.tensor([0, 1, 63, 128], dtype=torch.int32).repeat(
                (t + 3) // 4
            )[:t]
            cmp_lengths = torch.tensor([0, 1, 257, k - 128], dtype=torch.int32).repeat(
                (t + 3) // 4
            )[:t]
        else:
            win_lengths = torch.tensor([0, 64], dtype=torch.int32)
            cmp_lengths = torch.tensor([0, 257], dtype=torch.int32)
        win_limit = win_lengths.repeat_interleave(t // batch)
        cmp_limit = cmp_lengths.repeat_interleave(t // batch)
        invalid[:, :128] |= torch.arange(128)[None, :] >= win_limit[:, None]
        invalid[:, 128:] |= torch.arange(k - 128)[None, :] >= cmp_limit[:, None]
        call_lengths = {
            "topk_length": win_lengths.npu(),
            "extra_topk_length": cmp_lengths.npu(),
        }
    gathered[invalid] = 0
    expected = _attention_reference(qb, gathered, invalid, sink)
    print("HEAD_DEVICE_STAGE", heads, tokens, use_lengths, "pack_weights", flush=True)
    wa, wkv, wb = [
        torch_npu.npu_format_cast(w.npu(), torch_npu.Format.FRACTAL_NZ) for w in weights
    ]
    if window_page_padding or compressed_page_padding or cache_storage_offset:
        win, win_backing = _native_cache_tensor(
            win_cpu, window_page_padding, cache_storage_offset, "npu:0"
        )
        cmp, cmp_backing = _native_cache_tensor(
            cmp_cpu, compressed_page_padding, cache_storage_offset, "npu:0"
        )
    else:
        win, cmp = win_cpu.npu(), cmp_cpu.npu()
        win_backing = cmp_backing = None
    op = (
        reuse_op
        if reuse_op is not None
        else MegaMlaOp(
            grid=grid,
            heads=heads,
            cmp_decode_strategy=cmp_strategy,
            dynamic_shapes=dynamic_shapes,
        )
    )
    inputs = [
        x.npu(),
        gfq.npu(),
        gfk.npu(),
        wa,
        wkv,
        wb,
        *(s.npu() for s in scales),
        win,
        cmp,
        input_win_idx.npu(),
        input_cmp_idx.npu(),
        sink.npu(),
        cos.npu(),
        sin.npu(),
        input_slot.npu(),
    ]
    print("HEAD_DEVICE_STAGE", heads, tokens, use_lengths, "first_run", flush=True)
    if poison_zero:
        public.prepare_attention_arguments(op, *inputs, **call_lengths, **call_tables)
        op._workspace["zero"].fill_(float("nan"))
    out = _run_with_workspace_views(op, *inputs, **call_lengths, **call_tables)
    if poison_zero:
        assert torch.count_nonzero(op._workspace["zero"]) == 0
    torch.npu.synchronize()
    assert out.shape == (t, heads, d) and torch.isfinite(out).all()
    # Preserve a first-call snapshot, including future explicit out-buffer reuse.
    first = out.cpu().clone()
    torch.testing.assert_close(op._workspace["qr"].cpu(), qr, rtol=1e-5, atol=1e-7)
    kv_for_codec = op._workspace["kv"].cpu()
    torch.testing.assert_close(kv_for_codec, kv, rtol=1e-5, atol=1e-7)
    # FP32 split-K accumulation may straddle a quantization boundary near zero.
    # Check the projection independently above, then require byte-exact
    # RMS/RoPE/quantization against a CPU codec fed that checked FP32 boundary.
    # The independent full-attention reference and its tolerances stay unchanged.
    codec_norm = _rms_reference(kv_for_codec, gfk).to(torch.bfloat16)
    encoded_kv = quantize_fp8(
        _rope_cpu(codec_norm, cos, sin).reshape(1, t, 1, d)
    ).reshape(t, 544)
    golden_win = win_cpu.clone()
    golden_win.view(-1, 544)[slot[valid_slot].long()] = encoded_kv[valid_slot]
    torch.testing.assert_close(win.cpu(), golden_win, rtol=0, atol=0)
    _check_attention_staging(op, qb, gathered, invalid, sink, out)
    expected_qfull = qfull
    if op.kernel.native_attention:
        # This prefix becomes per-AIV zeros only after all query readers join.
        # QB and the full final output retain their independent numeric checks.
        prefix = 2 * op.kernel.grid * 512
        zero_slots = op._workspace["qfull"].flatten()[:prefix].view(-1, 512)
        assert torch.count_nonzero(zero_slots[:, : 544 // 2]) == 0
        expected_qfull = qfull.clone()
        expected_qfull.flatten()[:prefix].view(-1, 512)[:, : 544 // 2] = 0
    if not op.kernel.resident_projection:
        torch.testing.assert_close(
            op._workspace["qfull"].cpu(), expected_qfull, rtol=0.01, atol=0.002
        )
    torch.testing.assert_close(op._workspace["qb"].cpu(), qb, rtol=0.01, atol=0.002)
    torch.testing.assert_close(first, expected, rtol=0.01, atol=0.002)
    print("HEAD_DEVICE_STAGE", heads, tokens, use_lengths, "repeat_run", flush=True)
    again = _run_with_workspace_views(op, *inputs, **call_lengths, **call_tables)
    torch.npu.synchronize()
    assert torch.equal(first, again.cpu()), "repeat output is not stable"
    if sequence_case:
        torch.testing.assert_close(
            op._workspace["seq_win_idx"].cpu(), indices_in_kvcache, rtol=0, atol=0
        )
        torch.testing.assert_close(
            op._workspace["seq_cmp_idx"].cpu(), extra_indices_in_kvcache, rtol=0, atol=0
        )
        torch.testing.assert_close(
            op._workspace["seq_slot"].cpu(), slot, rtol=0, atol=0
        )
        # Same addresses and compiled callable: changing device lengths to zero
        # must zero all attention outputs and leave every cache byte untouched.
        before = win.cpu().clone()
        call_tables["seqused_q"].zero_()
        empty = _run_with_workspace_views(op, *inputs, **call_tables)
        torch.npu.synchronize()
        assert torch.count_nonzero(empty.cpu()) == 0
        if "partial_o" in op._workspace:
            assert torch.count_nonzero(op._workspace["partial_o"].cpu()) == 0
        torch.testing.assert_close(win.cpu(), before, rtol=0, atol=0)
        call_tables["seqused_q"].copy_(seq_cpu["seqused_q"].npu())
        restored = _run_with_workspace_views(op, *inputs, **call_tables)
        torch.npu.synchronize()
        assert torch.equal(first, restored.cpu())
        # Prefix sums, both used-KV vectors and page tables also change in place.
        changed = {name: value.clone() for name, value in seq_cpu.items()}
        if "cu_seqlens_qo" in changed:
            changed["cu_seqlens_qo"] = torch.tensor([0, 1, 1, 4, t], dtype=torch.int32)
            changed["seqused_q"] = torch.tensor([1, 0, 2, t - 5], dtype=torch.int32)
        else:
            changed["seqused_q"] = torch.tensor([0, 1, 1, t // 4], dtype=torch.int32)
        changed["cache_seqlens"] = torch.tensor([1, 0, 128, 256], dtype=torch.int32)
        changed["extra_cache_seqlens"] = torch.tensor(
            [128, 0, 1, 512], dtype=torch.int32
        )
        for name in ("block_table", "extra_block_table"):
            changed[name] = changed[name].roll(1, dims=1)
        for name, value in changed.items():
            call_tables[name].copy_(value.npu())
        nw, nc, ns = filter_sequences(
            input_win_idx,
            input_cmp_idx,
            input_slot,
            ps,
            win_pages,
            cmp_pages,
            compressed_page_size=cps,
            **changed,
        )
        new_win = win_cpu.clone()
        selected_slots = ns >= ps
        new_win.view(-1, 544)[ns[selected_slots].long()] = encoded_kv[selected_slots]
        win.copy_(win_cpu.npu())
        new_gathered = torch.cat(
            (
                dequantize_fp8(new_win).reshape(-1, d)[nw.clamp_min(0).long()],
                cd[nc.clamp_min(0).long()],
            ),
            1,
        )
        new_invalid = torch.cat((nw < 0, nc < 0), 1)
        new_gathered[new_invalid] = 0
        changed_out = _run_with_workspace_views(op, *inputs, **call_tables)
        torch.npu.synchronize()
        torch.testing.assert_close(win.cpu(), new_win, rtol=0, atol=0)
        _check_attention_staging(op, qb, new_gathered, new_invalid, sink, changed_out)
        torch.testing.assert_close(
            changed_out.cpu(),
            _attention_reference(qb, new_gathered, new_invalid, sink),
            rtol=0.01,
            atol=0.002,
        )
        for name, value in seq_cpu.items():
            call_tables[name].copy_(value.npu())
        win.copy_(golden_win.npu())
        restored_again = _run_with_workspace_views(op, *inputs, **call_tables)
        torch.npu.synchronize()
        assert torch.equal(first, restored_again.cpu())
        torch.testing.assert_close(inputs[16].cpu(), input_slot, rtol=0, atol=0)
        for name, original in seq_cpu.items():
            torch.testing.assert_close(
                call_tables[name].cpu(), original, rtol=0, atol=0
            )
    if use_lengths:
        # Alternate ABI/length specializations on the same cached operator.
        full_gathered = raw_gathered.clone()
        full_gathered[invalid_base] = 0
        print(
            "HEAD_DEVICE_STAGE", heads, tokens, use_lengths, "unmasked_run", flush=True
        )
        unmasked = _run_with_workspace_views(op, *inputs, **call_tables)
        torch.npu.synchronize()
        full_expected = _attention_reference(qb, full_gathered, invalid_base, sink)
        torch.testing.assert_close(unmasked.cpu(), full_expected, rtol=0.01, atol=0.002)
        print(
            "HEAD_DEVICE_STAGE", heads, tokens, use_lengths, "masked_again", flush=True
        )
        masked_again = _run_with_workspace_views(
            op, *inputs, **call_lengths, **call_tables
        )
        torch.npu.synchronize()
        assert torch.equal(first, masked_again.cpu()), (
            "cached length specialization changed"
        )
    torch.testing.assert_close(inputs[11].cpu(), input_win_idx, rtol=0, atol=0)
    torch.testing.assert_close(inputs[12].cpu(), input_cmp_idx, rtol=0, atol=0)
    if cache_batch is not None:
        # 同一实例切换逻辑/物理接口，确保编译缓存包含地址模式和batch步长。
        physical_inputs = list(inputs)
        physical_inputs[11], physical_inputs[12] = (
            indices_in_kvcache.npu(),
            extra_indices_in_kvcache.npu(),
        )
        physical_out = _run_with_workspace_views(op, *physical_inputs, **call_lengths)
        torch.npu.synchronize()
        assert torch.equal(physical_out.cpu(), first)
        logical_again = _run_with_workspace_views(
            op, *inputs, **call_lengths, **call_tables
        )
        torch.npu.synchronize()
        assert torch.equal(logical_again.cpu(), first)
        for name, original in (
            ("block_table", win_table),
            ("extra_block_table", cmp_table),
        ):
            torch.testing.assert_close(
                call_tables[name].cpu(), original, rtol=0, atol=0
            )
        # 页表在同一地址原地变化，必须被下一次kernel调用重新读取。
        changed_win_table = win_table.roll(1, dims=1)
        changed_cmp_table = cmp_table.roll(1, dims=1)
        changed_win_idx = physical(input_win_idx, changed_win_table)
        changed_cmp_idx = physical(input_cmp_idx, changed_cmp_table, cps)
        changed_gathered = torch.cat(
            (
                wd[changed_win_idx.clamp_min(0).long()],
                cd[changed_cmp_idx.clamp_min(0).long()],
            ),
            1,
        )
        changed_gathered[invalid] = 0
        call_tables["block_table"].copy_(changed_win_table.npu())
        call_tables["extra_block_table"].copy_(changed_cmp_table.npu())
        changed_out = _run_with_workspace_views(
            op, *inputs, **call_lengths, **call_tables
        )
        torch.npu.synchronize()
        _check_attention_staging(op, qb, changed_gathered, invalid, sink, changed_out)
        torch.testing.assert_close(
            changed_out.cpu(),
            _attention_reference(qb, changed_gathered, invalid, sink),
            rtol=0.01,
            atol=0.002,
        )
        call_tables["block_table"].copy_(win_table.npu())
        call_tables["extra_block_table"].copy_(cmp_table.npu())
        if use_lengths:
            # 有效前缀之外放入超出页表范围的正索引，确认先mask再查表。
            bad_win, bad_cmp = input_win_idx.clone(), input_cmp_idx.clone()
            bad_win[torch.arange(128)[None, :] >= win_limit[:, None]] = 2**29
            bad_cmp[torch.arange(k - 128)[None, :] >= cmp_limit[:, None]] = 2**29
            inputs[11].copy_(bad_win.npu())
            inputs[12].copy_(bad_cmp.npu())
            masked_out = _run_with_workspace_views(
                op, *inputs, **call_lengths, **call_tables
            )
            torch.npu.synchronize()
            assert torch.equal(masked_out.cpu(), first)
            inputs[11].copy_(input_win_idx.npu())
            inputs[12].copy_(input_cmp_idx.npu())
        print(
            "PAGED_BATCH_PASS",
            "B",
            cache_batch,
            "S",
            query_count,
            "table_mutation",
            True,
            "physical_pair_exact",
            True,
            flush=True,
        )
    error = (first.float() - expected.float()).abs()
    print(
        "HEAD_DEVICE_PASS",
        heads,
        "T",
        t,
        "K",
        k,
        "grid",
        grid,
        "max_abs",
        error.max().item(),
        "mean_abs",
        error.mean().item(),
        flush=True,
    )
    torch.testing.assert_close(cmp.cpu(), cmp_cpu, rtol=0, atol=0)
    if update_kv_gamma:
        # Reuse the same cache pointers and compiled callable with changed
        # data; this catches stale reads after the DMA writer replaces bypass
        # scalar stores. The update needs no new shape specialization.
        changed_gamma = gfk * 1.25
        changed_norm = _rms_reference(kv_for_codec, changed_gamma).to(torch.bfloat16)
        changed_rows = quantize_fp8(
            _rope_cpu(changed_norm, cos, sin).reshape(1, t, 1, d)
        ).reshape(t, 544)
        assert not torch.equal(changed_rows[valid_slot], encoded_kv[valid_slot])
        changed_win = golden_win.clone()
        changed_win.view(-1, 544)[slot[valid_slot].long()] = changed_rows[valid_slot]
        changed_wd = dequantize_fp8(changed_win).reshape(-1, d)
        changed_gathered = torch.cat(
            (
                changed_wd[indices_in_kvcache.clamp_min(0).long()],
                cd[extra_indices_in_kvcache.clamp_min(0).long()],
            ),
            1,
        )
        changed_gathered[invalid] = 0
        print("HEAD_DEVICE_STAGE", heads, tokens, "changed_kv_gamma", flush=True)
        inputs[2].copy_(changed_gamma.npu())
        # The attention path must leave this legacy GM diagnostic slot alone:
        # normalized KV is now handed to RoPE/quantization entirely in UB.
        legacy_norm = op._workspace["kvn"]
        legacy_norm.fill_(123.0)
        changed_out = _run_with_workspace_views(
            op, *inputs, **call_lengths, **call_tables
        )
        torch.npu.synchronize()
        assert op._workspace["kvn"].data_ptr() == legacy_norm.data_ptr()
        assert torch.all(legacy_norm.cpu() == 123.0), "KV norm unexpectedly wrote GM"
        torch.testing.assert_close(win.cpu(), changed_win, rtol=0, atol=0)
        _check_attention_staging(op, qb, changed_gathered, invalid, sink, changed_out)
        torch.testing.assert_close(
            changed_out.cpu(),
            _attention_reference(qb, changed_gathered, invalid, sink),
            rtol=0.01,
            atol=0.002,
        )
        print("KV_CACHE_CHANGED_INPUT_PASS", heads, tokens, flush=True)
        print("KV_CACHE_UB_HANDOFF_PASS", heads, tokens, flush=True)
    if win_backing is not None:
        _assert_cache_padding(win, win_backing)
        _assert_cache_padding(cmp, cmp_backing)
    if switch_cache_layout:
        other_win, other_win_backing = _native_cache_tensor(
            golden_win, window_page_padding + 64, cache_storage_offset, "npu:0"
        )
        other_cmp, other_cmp_backing = _native_cache_tensor(
            cmp_cpu, compressed_page_padding + 96, cache_storage_offset, "npu:0"
        )
        switched_inputs = list(inputs)
        switched_inputs[9], switched_inputs[10] = other_win, other_cmp
        programs = len(op._compiled_launches)
        switched = _run_with_workspace_views(
            op, *switched_inputs, **call_lengths, **call_tables
        )
        torch.npu.synchronize()
        assert len(op._compiled_launches) == programs + (not op.dynamic_shapes)
        assert torch.equal(switched.cpu(), first)
        torch.testing.assert_close(other_win.cpu(), golden_win, rtol=0, atol=0)
        _assert_cache_padding(other_win, other_win_backing)
        _assert_cache_padding(other_cmp, other_cmp_backing)
        restored = _run_with_workspace_views(op, *inputs, **call_lengths, **call_tables)
        torch.npu.synchronize()
        assert torch.equal(restored.cpu(), first)
        assert len(op._compiled_launches) == programs + (not op.dynamic_shapes)
    if return_result:
        return dict(
            op=op,
            output=first,
            # No expanded-KV boundary is produced by the split-KV pipeline.
            gathered=gathered,
            max_abs=error.max().item(),
            mean_abs=error.mean().item(),
            inputs=inputs,
            call_tables=call_tables,
            seq_cpu=seq_cpu if sequence_case else None,
            qb=qb,
            attn_sink=sink,
        )


def _gather_source(win, cmp, lengths, heads):
    """Check Gather FA itself and return the two device tensors consumed by Reuse."""
    from unittest.mock import patch

    from _samples_path import load_sample

    root = "attention/mixed_quant_sparse_flash_mla/"
    source = load_sample(root + "mixed_quant_sparse_flash_mla_v2.py")
    meta = load_sample(root + "mixed_quant_sparse_flash_mla_metadata_v2.py")
    tokens, topk = cmp.shape[:2]
    gen = torch.Generator().manual_seed(71)
    q = torch.randn(tokens, heads, 512, generator=gen).bfloat16()
    sink = torch.randn(heads, generator=gen)
    # Reverse the compressed records before gathering. Both routes cross
    # the 128-row page boundary used by the Recipes source layer.
    wt = torch.arange(tokens * 2, dtype=torch.int32).view(tokens, 2) + 1
    ct = torch.arange(tokens * (topk // 128), dtype=torch.int32).view(tokens, -1)
    wi = torch.arange(120, 153, dtype=torch.int32).repeat(tokens, 1)
    ci = torch.arange(topk - 1, -1, -1, dtype=torch.int32).repeat(tokens, 1)
    wl = torch.full((tokens, 1), wi.shape[1], dtype=torch.int32)
    wl[0] = 0
    wl[1] = 0
    cu = torch.arange(tokens + 1, dtype=torch.int32).npu()
    used = torch.ones(tokens, dtype=torch.int32).npu()
    tiling = meta.mixed_quant_sparse_flash_mla_metadata_v2(
        wl.npu(), lengths[:, None].npu(), cu_seqlens_q=cu, num_heads_q=heads,
    )
    scale = 0.0625
    q_device = q.npu()
    inputs = dict(
        ori_kv=win.npu(), cmp_kv=cmp.flip(1).view(-1, 128, 1, 320).npu(),
        ori_sparse_indices=wi[:, None].npu(), cmp_sparse_indices=ci[:, None].npu(),
        ori_block_table=wt.npu(), cmp_block_table=ct.npu(),
        cu_seqlens_q=cu, seqused_q=used, seqused_ori_kv=used * 256,
        ori_topk_length=wl.npu(), cmp_topk_length=lengths[:, None].npu(),
        sinks=sink.npu(), metadata=tiling, softmax_scale=scale,
    )
    out, lse, gathered, counts = source.mixed_quant_sparse_flash_mla_v2(q_device, 4, **inputs)
    assert lse.numel() == 0
    assert counts.dtype == torch.int32 and torch.equal(counts.cpu(), lengths)
    invalid_cmp = torch.arange(topk) >= lengths[:, None]
    expected_bytes = cmp.masked_fill(invalid_cmp[:, :, None, None], 0)
    assert gathered.is_contiguous() and torch.equal(gathered.cpu(), expected_bytes)
    logical = wi.long()
    pages = wt.gather(1, logical // 128)
    window = dequantize_fp8(win)[pages.long(), logical % 128, 0]
    kv = torch.cat((window, dequantize_fp4(cmp)[:, :, 0]), dim=1)
    invalid = torch.cat((torch.arange(wi.shape[1]) >= wl, invalid_cmp), dim=1)
    expected = _attention_reference(q.float() * scale, kv, invalid, sink[None, :])
    torch.testing.assert_close(out.cpu(), expected, rtol=0.01, atol=0.002)
    with patch.object(inputs["cmp_kv"], "new_zeros", wraps=inputs["cmp_kv"].new_zeros) as alloc:
        out_only, empty_lse = source.mixed_quant_sparse_flash_mla_v2(
            q_device, 4, **inputs, return_gathered_cmp_kv=False,
        )
        alloc.assert_not_called()
    assert empty_lse.numel() == 0
    assert torch.equal(out_only.cpu(), out.cpu())
    return gathered, counts


@pytest.mark.npu
@pytest.mark.parametrize("heads", [8, 16, 64])
def test_gather_fa_source(heads):
    _dsl()
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU unavailable")
    win = quantize_fp8(torch.randn(9, 128, 1, 512) * 0.1)
    cmp = quantize_fp4(torch.randn(4, 256, 1, 512) * 0.1)
    _gather_source(win, cmp, torch.tensor([129, 0, 31, 256], dtype=torch.int32), heads)


def _continuous_epilogue_reference():
    import importlib.util

    path = SAMPLE_DIR.parents[2] / "test/attention/attn_epilogue/test_attn_epilogue.py"
    spec = importlib.util.spec_from_file_location("continuous_epilogue_reference", path)
    ref = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ref)
    return ref


@pytest.mark.npu
@pytest.mark.parametrize("quota", [None, 28], ids=["default", "mm2-tail"])
def test_continuous_superkernel_graph_device(quota):
    """Compare the uninstrumented two-layer graph with ordinary launches."""
    torch_npu = pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU unavailable")
    pytest.importorskip("torchair")
    torch.npu.set_device(0)
    grid = _device_test_grid(quota)
    if quota is None:
        _check_continuous_superkernel_graph(torch_npu, grid)
        return
    if grid == _device_test_grid(None):
        pytest.skip("default stream already covers the 28-core MM2 tail")
    if not hasattr(torch.npu, "set_stream_limit"):
        pytest.skip("torch_npu stream resource limits unavailable")

    # Limit a separate stream so the two fused layers use all 28 cores.
    stream = torch.npu.Stream()
    torch.npu.set_stream_limit(stream, cube_num=grid, vector_num=2 * grid)
    try:
        with torch.npu.stream(stream):
            assert _device_test_grid(None) == grid
            _check_continuous_superkernel_graph(torch_npu, grid)
    finally:
        torch.npu.reset_stream_limit(stream)


def _check_continuous_superkernel_graph(torch_npu, grid):
    tokens = 16
    gen = torch.Generator().manual_seed(870)

    def weight(rows, cols):
        value = (torch.randn(rows, cols, generator=gen) * 0.05).to(torch.float8_e4m3fn)
        scale = torch.full((rows, cols // 64, 2), 125, dtype=torch.uint8)
        return torch_npu.npu_format_cast(value.npu(), 29), scale.npu()

    ref = _continuous_epilogue_reference()
    wa, wb, sa, sb = ref._as_nz(ref._weights(1))
    x = (torch.randn(tokens, 5120, generator=gen) * 0.1).bfloat16().npu()
    theta = torch.randn(tokens, 32, generator=gen)
    window = quantize_fp8((torch.randn(3, 128, 1, 512, generator=gen) * 0.1).bfloat16()).npu()
    cmp = quantize_fp4((torch.randn(tokens, 128, 1, 512, generator=gen) * 0.1).bfloat16()).npu()
    slots = torch.arange(128, 128 + tokens, dtype=torch.int32)
    prefix = (None, torch.ones(1, 1280).npu(), *weight(1280, 5120), *weight(4096, 1280))
    suffix = (
        cmp, torch.zeros(1, 8).npu(), theta.cos().npu(), theta.sin().npu(),
        wa, sa.view(torch.uint8), wb, sb.view(torch.uint8),
        torch.ones(1, 512).npu(), *weight(512, 5120), slots.npu(),
        torch.stack((slots, slots + 1), dim=-1).npu(),
    )
    lengths = torch.tensor([112], dtype=torch.int32).npu()

    def layer(hidden, win, enabled):
        return torch.ops.cannbotdsl.mega_mla_continuous(
            hidden, *prefix, win, *suffix, seqused_gather_cmp_kv=lengths,
            grid=grid, superkernel=enabled,
        )

    def model(hidden, first, second):
        torch.npu.super_kernel_scope_begin("mla_pair")
        mid = layer(hidden, first, True)
        out = layer(mid, second, True)
        torch.npu.super_kernel_scope_end("mla_pair")
        return out

    win0, win1 = window.clone(), window.clone()
    # Warm the configured program before capture, then restore both windows.
    layer(layer(x, win0, True), win1, True)
    compiled = torch.compile(
        model, backend="npugraph_ex", fullgraph=True,
        options={
            "static_kernel_compile": True,
            "super_kernel_optimize": True,
            "clone_input": False,
        },
    )
    # npugraph_ex may return the static compilation result on the first call.
    # Exercise two real replays, updating the same input allocation each time.
    for replay in range(3):
        if replay:
            x.neg_()
        ref0, ref1 = window.clone(), window.clone()
        expected = layer(layer(x, ref0, False), ref1, False)
        win0.copy_(window)
        win1.copy_(window)
        actual = compiled(x, win0, win1)
        torch.testing.assert_close(actual.cpu(), expected.cpu(), rtol=0, atol=0)
        for observed, reference in ((win0, ref0), (win1, ref1)):
            assert not torch.equal(window, reference)
            assert torch.equal(observed, reference)


@pytest.mark.npu
@pytest.mark.parametrize(
    "tokens,win_count,cmp_count,grid,first_nz,second_nz,control_case,heads",
    [
        (6, 33, 256, 28, True, True, "source", 8),
        # MM2 streams two K windows into 160-column NZ tiles on 32 cores.
        (6, 128, 512, 32, True, True, "bf16", 16),
        (6, 33, 129, None, True, True, "physical", 64),
        (96, 128, 512, 28, True, True, "physical", 64),
        (8, 33, 129, 28, True, False, "physical", 64),
        (8, 33, 129, 28, True, True, "paged_packed", 64),
        (8, 33, 129, 28, True, True, "paged_tail", 64),
        (2, 1, 3, 28, True, True, "paged_int32", 8),
        (6, 33, 129, 28, True, True, "bf16", 64),
        (8, 0, 0, 28, False, False, "empty", 64),
        (96, 128, 512, 28, True, True, "shared_window", 64),
        (128, 128, 512, 28, True, True, "physical", 8),
        (24, 128, 512, 28, True, True, "shared_window_b4_s6", 8),
    ],
)
def test_continuous_kv_epilogue_and_reuse(
    tokens,
    win_count,
    cmp_count,
    grid,
    first_nz,
    second_nz,
    control_case,
    heads,
    monkeypatch,
    dynamic_t=False,
    page_size=128,
    window_page_padding=0,
):
    """Reuse Query/cache oracles, then check MLA and the native epilogue separately."""
    from _samples_path import load_sample

    _dsl()
    torch_npu = pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU unavailable")
    torch.npu.set_device(0)
    requested_grid = grid
    grid = _device_test_grid(grid)
    torch.set_num_threads(4)
    generator = torch.Generator().manual_seed(64096)
    hidden = (torch.randn(tokens, 5120, generator=generator) * 0.1).bfloat16()
    gamma = torch.rand(1, 1280, generator=generator) + 0.5
    wqa = (torch.randn(1280, 5120, generator=generator) * 0.05).to(torch.float8_e4m3fn)
    wqb = (torch.randn(heads * 512, 1280, generator=generator) * 0.05).to(
        torch.float8_e4m3fn
    )
    sqa = torch.full((1280, 80, 2), 125, dtype=torch.uint8).view(torch.float8_e8m0fnu)
    sqb = torch.full((heads * 512, 20, 2), 125, dtype=torch.uint8).view(
        torch.float8_e8m0fnu
    )
    qr = _mx_round(hidden) @ wqa.float().T * 0.25
    qfull = (_mx_round(_rms_reference(qr, gamma)) @ wqb.float().T * 0.25).bfloat16()
    theta = torch.randn(tokens, 32, generator=generator)
    cos, sin = theta.cos(), theta.sin()
    qb = (
        _rope_cpu(qfull.reshape(tokens, heads, 512), cos[:, None], sin[:, None]).float()
        / 512**0.5
    ).bfloat16()
    sink = torch.randn(1, heads, generator=generator)
    continuous = load_sample("attention/mega_mla/impl/mega_mla_continuous.py")
    implementation = load_sample("attention/mega_mla/impl/mega_mla_continuous_kernel.py")
    from cannbotdsl.lang.jit import jit
    from cannbotdsl.lang.constexpr import range_constexpr
    from cannbotdsl.ops.memcpy import mem_copy
    from cannbotdsl.ops.sync import vec_sync_all

    original_quantize = implementation.ContinuousMlaAttention._quantize_output

    @jit
    def capture_mla_before_quantization(self, m_seq):
        # Test-only snapshot: this Query's Q was consumed before its final PV.
        # The production path has no BF16 O store. Epilogue scratch now aliases
        # Qfull, so this retired QB row survives for the unchanged MLA oracle.
        token = self._m_idx(m_seq)
        target = self._q[
            token * self.tile_cube_m:(token + 1) * self.tile_cube_m, 0:512
        ]
        head = self.subblock_idx * self.tile_vec_m
        for half in range_constexpr(2):
            mem_copy(
                target[head:head + self.tile_vec_m, half * 256:(half + 1) * 256],
                self.vector.out_halves[half],
            )
        vec_sync_all()
        original_quantize(self, m_seq)

    monkeypatch.setattr(
        implementation.ContinuousMlaAttention,
        "_quantize_output",
        capture_mla_before_quantization,
    )
    ref = _continuous_epilogue_reference()
    weights = ref._weights(heads // 8)
    nz_weights = ref._as_nz(weights)
    wa, wb, sa, sb = (
        nz_weights[0] if first_nz else weights[0],
        nz_weights[1] if second_nz else weights[1],
        nz_weights[2] if first_nz else weights[2],
        nz_weights[3] if second_nz else weights[3],
    )
    x, sx = torch_npu.npu_dynamic_mx_quant(hidden.npu(), dst_type=292)
    sx = sx.view(torch.float8_e8m0fnu)
    kv_gamma = torch.rand(1, 512, generator=generator) + 0.5
    wkv = (torch.randn(512, 5120, generator=generator) * 0.05).to(torch.float8_e4m3fn)
    skv = torch.full((512, 80, 2), 125, dtype=torch.uint8).view(torch.float8_e8m0fnu)
    # A CPU FP32 GEMM can round onto a BF16 midpoint that the exact dot product
    # lies beside. Accumulate the independent oracle in FP64, then restore the
    # projection's FP32 boundary before checking the cache codec byte for byte.
    projected_kv = (_mx_round(hidden).double() @ wkv.double().T * 0.25).float()
    rotated_kv = _rope_cpu(_rms_reference(projected_kv, kv_gamma).bfloat16(), cos, sin)
    encoded_kv = quantize_fp8(rotated_kv.reshape(1, tokens, 1, 512)).reshape(
        tokens, 544
    )
    rows_per_query = (
        (max(1, win_count) + 127 + page_size - 1) // page_size
    ) * page_size
    pages = 1 + tokens * rows_per_query // page_size
    win = quantize_fp8(
        (torch.randn(pages, page_size, 1, 512, generator=generator) * 0.1).bfloat16()
    )
    cmp = quantize_fp4(
        (torch.randn(tokens, cmp_count, 1, 512, generator=generator) * 0.13).bfloat16()
    )
    starts = page_size + torch.arange(tokens, dtype=torch.int32) * rows_per_query
    if tokens < 16 and win_count:
        starts += 120  # Cross a page and exercise nonaligned window intervals.
    ranges = torch.stack((starts, starts + win_count), -1)
    slots = starts + max(0, win_count - 1)
    if tokens < 16:
        slots[0] = 0  # Retain the reserved-page write-skip contract.
    lengths = torch.full((tokens,), cmp_count, dtype=torch.int32)
    if tokens < 16 and cmp_count:
        lengths[1::3] = 0
        lengths[2::3] = min(33, cmp_count)
    table = cu = used_q = used_win = None
    batches = torch.zeros(tokens, dtype=torch.int64)
    active = torch.ones(tokens, dtype=torch.bool)
    if control_case.startswith("shared_window"):
        if control_case == "shared_window":
            batch_count, query_count = 16, 6
        else:
            batch_count = int(control_case.split("_")[-2][1:])
            query_count = int(control_case.split("_")[-1][1:])
        assert tokens == batch_count * query_count
        batches = torch.arange(tokens) // query_count
        pages = 1 + batch_count * rows_per_query // page_size
        win = quantize_fp8(
            (
                torch.randn(pages, page_size, 1, 512, generator=generator) * 0.1
            ).bfloat16()
        )
        starts = (
            page_size
            + batches.to(torch.int32) * rows_per_query
            + torch.arange(tokens, dtype=torch.int32) % query_count
        )
        ranges = torch.stack((starts, starts + win_count), -1)
        slots = ranges[:, 1] - 1
        lengths = torch.full((batch_count,), cmp_count, dtype=torch.int32)
    if control_case in ("bf16", "source"):
        x, sx = hidden.npu(), None
    if control_case == "paged_int32":
        # The final page ends at 2**31. Its invalid row must not contribute
        # to the first Query's Softmax denominator alongside the valid CMP.
        limit = torch.iinfo(torch.int32).max
        table = torch.full((1, (limit + 1) // page_size), -1, dtype=torch.int32)
        table[0, 0] = 1
        cu = torch.tensor([0, tokens], dtype=torch.int32)
        used_q = torch.tensor([tokens], dtype=torch.int32)
        used_win = torch.tensor([limit], dtype=torch.int32)
        ranges = torch.tensor([[limit - 1, limit], [0, 1]], dtype=torch.int32)
    if control_case in ("paged_packed", "paged_tail"):
        split = 3
        cu = torch.tensor([0, split, tokens], dtype=torch.int32)
        used_q = torch.tensor([2, tokens - split - 1], dtype=torch.int32)
        batches[split:] = 1
        active[2] = active[-1] = False
        columns = 2 * tokens
        pages = 1 + 2 * columns
        win = quantize_fp8(
            (
                torch.randn(pages, page_size, 1, 512, generator=generator) * 0.1
            ).bfloat16()
        )
        table = (
            (torch.randperm(pages - 1, generator=generator) + 1)
            .to(torch.int32)
            .view(2, columns)
        )
        starts = (
            torch.cat((torch.arange(split), torch.arange(tokens - split))).to(
                torch.int32
            )
            * rows_per_query
            + 120
        )
        ranges = torch.stack((starts, starts + win_count), -1)
        slots = (
            table[batches, (ranges[:, 1] - 1).long() // page_size] * page_size
            + (ranges[:, 1] - 1) % page_size
        )
        table[0, 0], table[1, 0] = -1, pages
        used_win = torch.tensor(
            [columns * page_size, int(ranges[-2, 1]) - 7], dtype=torch.int32
        )
        if control_case == "paged_tail":
            # An out-of-bounds end is invalid even when cache_seqlens would
            # otherwise clip it to a nonempty prefix of the last page.
            ranges[1] = torch.tensor(
                [columns * page_size - win_count + 1, columns * page_size + 1]
            )
            # The final partial tile ends at the last logical page. Masked
            # lanes must never fetch a page-table entry beyond that page.
            ranges[-2] = torch.tensor(
                [columns * page_size - win_count, columns * page_size]
            )
            slots[-2] = table[1, -1] * page_size + page_size - 1
            used_win[1] = columns * page_size
        lengths = torch.tensor([cmp_count, min(cmp_count, 65)], dtype=torch.int32)
    padded = window_page_padding > 0 or not first_nz and second_nz
    if padded:
        win_device, cache_backing = _native_cache_tensor(
            win, padding=window_page_padding or 96, offset=64, device=x.device
        )
    else:
        win_device, cache_backing = win.npu(), None
    cmp_device, ranges_device, slots_device, lengths_device = (
        cmp.npu(),
        ranges.npu(),
        slots.npu(),
        lengths.npu(),
    )
    if control_case == "source":
        cmp_device, lengths_device = _gather_source(win, cmp, lengths, heads)
    arguments = (
        x,
        sx,
        gamma.npu(),
        torch_npu.npu_format_cast(wqa.npu(), 29),
        sqa.npu(),
        torch_npu.npu_format_cast(wqb.npu(), 29),
        sqb.npu(),
        win_device,
        cmp_device,
        sink.npu(),
        cos.npu(),
        sin.npu(),
        wa,
        sa,
        wb,
        sb,
        kv_gamma.npu(),
        torch_npu.npu_format_cast(wkv.npu(), 29),
        skv.npu(),
        slots_device,
        ranges_device,
    )
    call_options = dict(seqused_gather_cmp_kv=lengths_device, dynamic_t=dynamic_t)
    if table is not None:
        call_options.update(
            block_table=table.npu(),
            cu_seqlens_qo=cu.npu(),
            seqused_q=used_q.npu(),
            cache_seqlens=used_win.npu(),
            return_sequence_metadata=True,
        )

    layout = continuous.MegaMlaContinuousWorkspace(tokens, heads)
    backing = torch.full(
        (layout.nbytes // 4 + 256,), 0.0, dtype=torch.float32, device=x.device
    )
    backing.view(torch.uint8).fill_(0xA5)
    storage = backing[128:128 + layout.nbytes // 4]
    workspace = storage.view(torch.uint8)
    diagnostic = layout.views(storage)
    output_backing = torch.full(
        (tokens * 5120 * 2 + 1024,), 0xA5, dtype=torch.uint8, device=x.device
    )
    out = output_backing[512:-512].view(torch.bfloat16).view(tokens, 5120)
    pressure = BenchmarkCachePressure(256)
    pointers = [
        value.data_ptr()
        for value in (*arguments, workspace, out, lengths_device)
        if isinstance(value, torch.Tensor)
    ]
    continuous.clear_caches()
    try:
        with pytest.raises(ValueError, match="workspace"):
            continuous.mega_mla_continuous(
                *arguments, grid=grid, workspace=workspace[1:], out=out, **call_options
            )
        first = None
        exported_metadata = None
        metadata_snapshot = None
        for iteration in range(3):
            current_win = win.clone()
            current_cmp = cmp if iteration != 1 else cmp.flip(1).contiguous()
            current_ranges = ranges.clone()
            current_lengths = lengths.clone()
            if iteration == 1:
                if win_count >= 3:
                    current_ranges[:, 0] += 1
                if cmp_count >= 2:
                    current_cmp[:, 0] = current_cmp[:, 1]
                    current_lengths = (current_lengths // 2).contiguous()
            from_source = control_case == "source" and iteration == 0
            if from_source:
                ignored = torch.arange(cmp_count) >= current_lengths[:, None]
                current_cmp = current_cmp.masked_fill(ignored[:, :, None, None], 0)
            elif cmp_count and tokens < 16:
                current_cmp = current_cmp.clone()
                for token in range(tokens):
                    row = token if current_lengths.numel() == tokens else batches[token]
                    # Poison ignored records, including their BF16 scales. Tail
                    # padding must repeat a valid row, avoiding zero-times-NaN in PV.
                    ignored = current_cmp[token, int(current_lengths[row]):, 0]
                    ignored[:, :256] = 0xFF
                    ignored[:, 256:].view(torch.bfloat16).fill_(float("nan"))
            win_device.copy_(current_win.npu())
            if not from_source:
                cmp_device.copy_(current_cmp.npu())
                lengths_device.copy_(current_lengths.npu())
            ranges_device.copy_(current_ranges.npu())
            expected_win = current_win.clone()
            valid_slots = (slots >= page_size) & active
            expected_win.reshape(-1, 544)[slots[valid_slots].long()] = encoded_kv[
                valid_slots
            ]
            storage.fill_(float("nan"))
            out.fill_(float("nan"))
            pressure.apply()
            selected_grid = requested_grid if iteration == 2 else grid
            launch_options = call_options
            if exported_metadata is not None:
                launch_options = {
                    key: value
                    for key, value in call_options.items()
                    if key not in ("cu_seqlens_qo", "seqused_q")
                }
                launch_options["sequence_metadata"] = exported_metadata
            if iteration == 1:
                result = continuous._OPS[grid].run(
                    *arguments, workspace=workspace, out=out, **launch_options
                )
            else:
                result = continuous.mega_mla_continuous(
                    *arguments,
                    grid=selected_grid,
                    workspace=workspace,
                    out=out,
                    **launch_options,
                )
            torch.npu.synchronize()
            if table is not None:
                result, metadata = result
                info = metadata.query_info.cpu()
                assert torch.equal(info[:, 0].long(), batches)
                assert torch.equal(info[:, 5].bool(), active)
                if exported_metadata is None:
                    exported_metadata = metadata
                    metadata_snapshot = info.clone()
                else:
                    assert metadata is exported_metadata
                    assert torch.equal(info, metadata_snapshot)
            assert result is out
            gathered = torch.zeros(
                (tokens, win_count + cmp_count, 512), dtype=torch.bfloat16
            )
            invalid = torch.ones((tokens, win_count + cmp_count), dtype=torch.bool)
            decoded_win = dequantize_fp8(expected_win).reshape(-1, 512)
            decoded_cmp = dequantize_fp4(current_cmp)
            capacity = (pages if table is None else table.shape[1]) * page_size
            for token in range(tokens):
                if not active[token]:
                    continue
                begin, end = current_ranges[token].tolist()
                if begin < 0 or end > capacity:
                    end = begin
                elif used_win is not None:
                    end = min(end, int(used_win[batches[token]]))
                count = max(0, end - begin)
                logical_rows = torch.arange(begin, begin + count)
                physical_rows = logical_rows
                valid = torch.ones(count, dtype=torch.bool)
                if table is not None:
                    physical_pages = table[
                        batches[token], logical_rows // page_size
                    ].long()
                    valid = (physical_pages >= 0) & (physical_pages < pages)
                    physical_rows = (
                        physical_pages.clamp(0, pages - 1) * page_size
                        + logical_rows % page_size
                    )
                gathered[token, :count] = decoded_win[physical_rows]
                invalid[token, :count] = ~valid
                count = int(
                    current_lengths[
                        token if current_lengths.numel() == tokens else batches[token]
                    ]
                )
                gathered[token, win_count:win_count + count] = decoded_cmp[
                    token, :count, 0
                ]
                invalid[token, win_count:win_count + count] = False
            expected_mla = _attention_reference(qb, gathered, invalid, sink)
            actual_mla = diagnostic["qb"].cpu()
            torch.testing.assert_close(actual_mla, expected_mla, rtol=0.01, atol=0.002)
            expected = ref._native(
                actual_mla,
                sin.repeat_interleave(2, -1),
                cos.repeat_interleave(2, -1),
                weights,
            ).cpu()
            actual = result.cpu()
            torch.testing.assert_close(
                actual.view(torch.int16), expected.view(torch.int16), rtol=0, atol=0
            )
            if iteration == 0:
                first = actual.clone()
            elif iteration == 1:
                if win_count or cmp_count:
                    assert not torch.equal(first, actual)
                else:
                    assert torch.equal(first, actual) and not bool(
                        actual.count_nonzero()
                    )
            else:
                assert torch.equal(first, actual)
            assert torch.equal(win_device.cpu(), expected_win)
            assert torch.equal(cmp_device.cpu(), current_cmp)
            if cache_backing is not None:
                _assert_cache_padding(win_device, cache_backing)
            assert pointers == [
                value.data_ptr()
                for value in (*arguments, workspace, out, lengths_device)
                if isinstance(value, torch.Tensor)
            ]
            guard = backing.view(torch.uint8).cpu()
            assert bool((guard[:512] == 0xA5).all()) and bool(
                (guard[-512:] == 0xA5).all()
            )
            output_guard = output_backing.cpu()
            assert bool((output_guard[:512] == 0xA5).all())
            assert bool((output_guard[-512:] == 0xA5).all())
        assert len(continuous._OPS[grid]._compiled) == (2 if table is not None else 1)
        assert pressure.reduced.item() == 67108864
    finally:
        continuous.clear_caches()


@pytest.mark.npu
@pytest.mark.parametrize(
    "heads,tokens,grid,sequence,strategy,flat",
    [
        (8, 8, 28, True, "indexed", True),
        (16, 6, 32, False, "predecode", True),
        (64, 32, 32, False, "indexed", False),
        (8, 6, 7, False, "indexed", True),
    ],
)
def test_prequantized_device_input_and_live_scale(
    heads, tokens, grid, sequence, strategy, flat, monkeypatch
):
    from mega_mla.mega_mla import mega_mla, clear_caches, _FUNCTION_STATE

    case = _exercise_attention(
        heads,
        tokens,
        False,
        monkeypatch,
        grid=grid,
        sequence_case=sequence,
        win_pages=9,
        cmp_pages=17,
        cmp_strategy=strategy,
        return_result=True,
    )
    op, inputs, tables = case["op"], case["inputs"], case["call_tables"]
    q = op._workspace["x8"].view(torch.uint8).clone().view(torch.float8_e4m3fn)
    scale = op._workspace["sx"].view(torch.uint8).clone().view(torch.float8_e8m0fnu)
    if flat:
        scale = scale.view(tokens, 160)
    quantized = [q, *inputs[1:]]
    original_q, original_scale = (
        q.view(torch.uint8).cpu(),
        scale.view(torch.uint8).cpu(),
    )
    cache = inputs[9].cpu().clone()
    out = torch.empty_like(case["output"], device=inputs[0].device)
    workspace = op._workspace_storage.view(torch.uint8)
    options = dict(
        grid=grid,
        cmp_decode_strategy=strategy,
        hidden_states_scale=scale,
        workspace=workspace,
        out=out,
    )
    alternate_scale = scale.view(tokens, 80, 2) if flat else scale.view(tokens, 160)
    programs = None
    for supplied_scale in (scale, alternate_scale):
        inputs[9].copy_(cache.npu())
        result = mega_mla(
            *quantized, **tables, **{**options, "hidden_states_scale": supplied_scale}
        )
        torch.npu.synchronize()
        assert result is out and torch.equal(result.cpu(), case["output"])
        assert torch.equal(inputs[9].cpu(), cache)
        count = sum(len(variants) for variants in _FUNCTION_STATE.programs.values())
        assert programs is None or count == programs
        programs = count
    # Same addresses, changed quantized values AND one block's exponent.
    q_bytes, scale_bytes = original_q.clone(), original_scale.clone().view(tokens, 160)
    q_bytes[:, :32] ^= 0x80
    scale_bytes[:, 0] += 1
    q.view(torch.uint8).copy_(q_bytes.npu())
    scale.view(torch.uint8).view(tokens, 160).copy_(scale_bytes.npu())
    dequantized = (
        (
            q_bytes.view(torch.float8_e4m3fn).float().view(tokens, 160, 32)
            * torch.exp2(scale_bytes.float() - 127)[..., None]
        )
        .view(tokens, 5120)
        .bfloat16()
    )
    inputs[9].copy_(cache.npu())
    reference = _run_with_workspace_views(op, dequantized.npu(), *inputs[1:], **tables)
    torch.npu.synchronize()
    assert torch.equal(op._workspace["x8"].view(torch.uint8).cpu(), q_bytes)
    assert torch.equal(
        op._workspace["sx"].view(torch.uint8).cpu().view(tokens, 160), scale_bytes
    )
    expected, expected_cache = reference.cpu(), inputs[9].cpu()
    assert not torch.equal(expected, case["output"])
    inputs[9].copy_(cache.npu())
    changed = mega_mla(*quantized, **tables, **options)
    torch.npu.synchronize()
    assert torch.equal(changed.cpu(), expected)
    assert torch.equal(inputs[9].cpu(), expected_cache)
    assert torch.equal(q.view(torch.uint8).cpu(), q_bytes)
    assert torch.equal(scale.view(torch.uint8).cpu().view(tokens, 160), scale_bytes)
    if sequence:
        inputs[9].copy_(cache.npu())
        exported, metadata = mega_mla(
            *quantized, **tables, **options, return_sequence_metadata=True
        )
        torch.npu.synchronize()
        assert torch.equal(exported.cpu(), expected)
        reused = {
            k: v
            for k, v in tables.items()
            if k not in ("cu_seqlens_qo", "seqused_q")
        }
        inputs[9].copy_(cache.npu())
        restored = mega_mla(*quantized, **reused, **options, sequence_metadata=metadata)
        torch.npu.synchronize()
        assert torch.equal(restored.cpu(), expected)
    clear_caches()


@pytest.mark.npu
@pytest.mark.parametrize("heads,tokens", [(64, 128), (16, 96)])
@pytest.mark.parametrize("dynamic_shapes", [False, True])
def test_prequantized_m_tiles_with_poisoned_workspace(
    monkeypatch, heads, tokens, dynamic_shapes
):
    from mega_mla.mega_mla import mega_mla, clear_caches

    case = _exercise_attention(
        heads,
        tokens,
        False,
        monkeypatch,
        grid=28,
        cmp_strategy="indexed",
        constant_projection=True,
        return_result=True,
        dynamic_shapes=dynamic_shapes,
    )
    op, inputs = case["op"], case["inputs"]
    if dynamic_shapes:
        assert op.kernel.proj.p1_m == 16 and op.kernel.proj.k2.base_m == 16
        assert not op.kernel.resident_projection
    else:
        assert op.kernel.proj.p1_m_tiles == (2 if tokens == 128 else 1)
        assert op.kernel.resident_projection
    q = op._workspace["x8"].view(torch.uint8).clone().view(torch.float8_e4m3fn)
    scale = op._workspace["sx"].view(torch.uint8).clone().view(torch.float8_e8m0fnu)
    workspace = op._workspace_storage.view(torch.uint8)
    cache = inputs[9].cpu()
    for _ in range(3):
        workspace.view(torch.float32).fill_(float("nan"))
        inputs[9].copy_(cache.npu())
        result = mega_mla(
            q,
            *inputs[1:],
            hidden_states_scale=scale,
            workspace=workspace,
            grid=28,
            cmp_decode_strategy="indexed",
            dynamic_shapes=dynamic_shapes,
        )
        torch.npu.synchronize()
        assert torch.equal(result.cpu(), case["output"])
        assert torch.equal(inputs[9].cpu(), cache)
    clear_caches()


@pytest.mark.npu
@pytest.mark.parametrize(
    "heads,strategy,table_columns",
    [
        (64, "indexed", 4),
        (8, "indexed", 4),
        (64, "predecode", 4),
        pytest.param(8, "indexed", 84, id="h8-wide84"),
        pytest.param(16, "indexed", 8193, id="h16-wide8193"),
    ],
)
def test_cross_layer_query_metadata(heads, strategy, table_columns, monkeypatch):
    from mega_mla.mega_mla import mega_mla

    case = _exercise_attention(
        heads,
        8,
        False,
        monkeypatch,
        return_result=True,
        win_pages=9,
        cmp_pages=84 if table_columns > 4 else 17,
        sequence_case=True,
        cmp_strategy=strategy,
        sequence_cmp_table_columns=table_columns,
        sequence_high_pages=table_columns > 4,
    )
    op, inputs, raw = case["op"], case["inputs"], case["call_tables"]
    options = dict(grid=op.grid, cmp_decode_strategy=strategy)
    out, metadata = mega_mla(*inputs, **raw, **options, return_sequence_metadata=True)
    torch.npu.synchronize()
    assert torch.equal(out.cpu(), case["output"])
    expected_meta = query_metadata_reference(
        8, case["seq_cpu"]["cu_seqlens_qo"], case["seq_cpu"]["seqused_q"]
    )
    torch.testing.assert_close(metadata.query_info.cpu(), expected_meta, rtol=0, atol=0)
    original_metadata = metadata.query_info.cpu().clone()
    layer = {name: value.clone() for name, value in case["seq_cpu"].items()}
    for name in ("block_table", "extra_block_table"):
        layer[name] = layer[name].roll(1, 1)
    layer["cache_seqlens"] = torch.tensor([1, 0, 128, 256], dtype=torch.int32)
    layer["extra_cache_seqlens"] = torch.tensor(
        [128, 0, 1, 512]
        if table_columns == 4
        else [table_columns * 128, 0, table_columns * 128 - 7, table_columns * 128],
        dtype=torch.int32,
    )
    inputs[11].copy_(inputs[11].roll(1, 1))
    inputs[12].copy_(inputs[12].roll(1, 1))
    next_device = {name: value.npu() for name, value in layer.items()}
    ordinary = _run_with_workspace_views(op, *inputs, **next_device).cpu().clone()
    before = inputs[9].cpu().clone()
    later = {
        name: value
        for name, value in next_device.items()
        if name not in ("cu_seqlens_qo", "seqused_q")
    }
    reused, same_metadata = mega_mla(
        *inputs,
        **later,
        **options,
        sequence_metadata=metadata,
        return_sequence_metadata=True,
    )
    torch.npu.synchronize()
    assert same_metadata is metadata and torch.equal(ordinary, reused.cpu())
    torch.testing.assert_close(inputs[9].cpu(), before, rtol=0, atol=0)
    pw, pc, _ = filter_sequences(
        inputs[11].cpu(),
        inputs[12].cpu(),
        inputs[16].cpu(),
        128,
        9,
        84 if table_columns > 4 else 17,
        **layer,
    )
    wd = dequantize_fp8(inputs[9].cpu()).reshape(-1, 512)
    cd = dequantize_fp4(inputs[10].cpu()).reshape(-1, 512)
    gathered = torch.cat((wd[pw.clamp_min(0).long()], cd[pc.clamp_min(0).long()]), 1)
    invalid = torch.cat((pw < 0, pc < 0), 1)
    gathered[invalid] = 0
    if getattr(op.kernel, "split_kv_parts", 0):
        _check_attention_staging(
            op, case["qb"], gathered, invalid, case["attn_sink"], ordinary
        )
    golden = _attention_reference(case["qb"], gathered, invalid, case["attn_sink"])
    torch.testing.assert_close(reused.cpu(), golden, rtol=0.01, atol=0.002)
    repeat = mega_mla(*inputs, **later, **options, sequence_metadata=metadata).cpu()
    assert torch.equal(ordinary, repeat)
    torch.testing.assert_close(
        metadata.query_info.cpu(), original_metadata, rtol=0, atol=0
    )
    raw["seqused_q"].add_(0)
    with pytest.raises(ValueError, match="stale"):
        mega_mla(*inputs, **later, **options, sequence_metadata=metadata)
    print(
        "QUERY_METADATA_REUSE_PASS",
        heads,
        "max_abs",
        (reused.cpu().float() - golden.float()).abs().max().item(),
        flush=True,
    )


@pytest.mark.npu
@pytest.mark.parametrize("heads,tokens", [(8, 6), (64, 64)])
@pytest.mark.parametrize("prequantized", [False, True])
def test_function_entry_device(heads, tokens, prequantized, monkeypatch):
    from importlib import import_module

    mega = import_module("mega_mla.mega_mla")

    case = _exercise_attention(
        heads,
        tokens,
        False,
        monkeypatch,
        cmp_strategy="indexed",
        win_pages=9,
        cmp_pages=17,
        sequence_case=True,
        return_result=True,
    )
    inputs, options = case["inputs"], case["call_tables"]
    if prequantized:
        import torch_npu

        inputs = list(inputs)
        inputs[0], scale = torch_npu.npu_dynamic_mx_quant(inputs[0], dst_type=292)
        options = dict(options, hidden_states_scale=scale.view(torch.float8_e8m0fnu))
    pressure = BenchmarkCachePressure(256)
    pressure.apply()
    output = mega.mega_mla(*inputs, **options, cmp_decode_strategy="indexed")
    torch.npu.synchronize()
    torch.testing.assert_close(output.cpu(), case["output"], rtol=0, atol=0)
    supplied = torch.empty_like(output)
    nbytes = mega.get_workspace_size(
        tokens, heads, 640, 17, grid=32, cmp_decode_strategy="indexed", has_seqlens=True
    )
    workspace = _byte_workspace(nbytes + 512, inputs[0].device)
    pressure.apply()
    result = mega.mega_mla(
        *inputs,
        **options,
        out=supplied,
        workspace=workspace,
        cmp_decode_strategy="indexed",
    )
    torch.npu.synchronize()
    assert result is supplied and torch.equal(result.cpu(), case["output"])
    before = inputs[9].cpu().clone()
    options["seqused_q"].zero_()
    pressure.apply()
    empty = mega.mega_mla(*inputs, **options, cmp_decode_strategy="indexed")
    torch.npu.synchronize()
    assert torch.count_nonzero(empty.cpu()) == 0
    torch.testing.assert_close(inputs[9].cpu(), before, rtol=0, atol=0)
    options["seqused_q"].copy_(case["seq_cpu"]["seqused_q"].npu())
    pressure.apply()
    restored = mega.mega_mla(*inputs, **options, cmp_decode_strategy="indexed")
    torch.npu.synchronize()
    assert torch.equal(restored.cpu(), case["output"])
    for _, launcher in mega._FUNCTION_STATE.launchers.values():
        assert launcher._workspace is None and launcher._workspace_storage is None
        assert launcher._sequence_metadata_result is None
    if (heads, tokens) == (16, 8):
        # Keep caller-owned scratch alive across graph capture/replay.
        count = sum(len(pool) for pool in mega._FUNCTION_STATE.programs.values())
        stream = torch.npu.Stream()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            mega.mega_mla(
                *inputs,
                **options,
                out=supplied,
                workspace=workspace,
                cmp_decode_strategy="indexed",
            )
        pressure.apply()
        graph.replay()
        torch.npu.synchronize()
        assert torch.equal(supplied.cpu(), case["output"])
        assert (
            sum(len(pool) for pool in mega._FUNCTION_STATE.programs.values()) == count
        )
        del graph
    print("FUNCTION_ENTRY_DEVICE_PASS", heads, tokens, flush=True)


@pytest.mark.npu
@pytest.mark.parametrize(
    "heads,tokens,strategy",
    [
        (8, 8, "indexed"),
        (64, 8, "predecode"),
        (64, 7, "indexed"),
        (8, 15, "indexed"),
        (64, 64, "indexed"),
    ],
)
def test_packed_query_and_kv_sequence_lengths(heads, tokens, strategy, monkeypatch):
    _exercise_attention(
        heads,
        tokens,
        False,
        monkeypatch,
        cmp_strategy=strategy,
        win_pages=9,
        cmp_pages=17,
        sequence_case=True,
    )


@pytest.mark.npu
@pytest.mark.parametrize("dynamic_shapes", [False, True])
def test_paged_topk_groups_independent_of_table_batch(dynamic_shapes, monkeypatch):
    # T=32 with four page-table batches and two TopK groups. Static H64
    # uses the resident byte-offset plan for both tightly packed caches.
    _exercise_attention(
        64, 32, True, monkeypatch, win_pages=9, cmp_pages=17, cache_batch=4,
        cmp_strategy="indexed", grid=28, dynamic_shapes=dynamic_shapes,
    )


@pytest.mark.npu
@pytest.mark.parametrize(
    "heads,tokens,batch,strategy,lengths,grid",
    [
        (8, 8, 2, "indexed", "token", 32),
        (16, 1, 1, "indexed", False, 32),
        (64, 8, 4, "predecode", "token", 32),
        (64, 64, 8, "indexed", "token", 32),
    ],
)
def test_paged_multi_batch_attention(
    heads, tokens, batch, strategy, lengths, grid, monkeypatch
):
    _exercise_attention(
        heads,
        tokens,
        lengths,
        monkeypatch,
        win_pages=1 + 2 * batch,
        cmp_pages=1 + 4 * batch,
        cache_batch=batch,
        cmp_strategy=strategy,
        k_attn=640,
        grid=grid,
    )


@pytest.mark.npu
@pytest.mark.parametrize("heads", [8, 16])
@pytest.mark.parametrize("batch", [1, 2, 3, 6])
def test_small_token_batch_factorization(heads, batch, monkeypatch):
    _exercise_attention(
        heads,
        6,
        "token",
        monkeypatch,
        win_pages=1 + 2 * batch,
        cmp_pages=1 + 4 * batch,
        cache_batch=batch,
        cmp_strategy="predecode" if batch == 3 else "indexed",
    )


@pytest.mark.npu
@pytest.mark.parametrize("heads", [8, 16])
@pytest.mark.parametrize("tokens", [1, 7, 15])
def test_small_token_attention(heads, tokens, monkeypatch):
    """Every partial-M16 token count, including nondivisors of the AIV count."""
    _exercise_attention(
        heads,
        tokens,
        False,
        monkeypatch,
        cmp_pages=42,
        win_pages=4,
        cmp_strategy="indexed",
    )


@pytest.mark.npu
@pytest.mark.parametrize("heads", [8])
@pytest.mark.parametrize("tokens", [1, 2])
def test_small_token_predecode(heads, tokens, monkeypatch):
    """No speculative first-batch read by owners with an empty shard."""
    _exercise_attention(
        heads,
        tokens,
        False,
        monkeypatch,
        cmp_pages=5,
        win_pages=4,
        cmp_strategy="predecode",
    )


@pytest.mark.npu
@pytest.mark.parametrize(
    "heads,tokens,grid",
    [(8, 8, 32), (64, 128, 32), (64, 128, 28)],
)
def test_empty_attention_without_sink(heads, tokens, grid, monkeypatch):
    _exercise_attention(
        heads,
        tokens,
        False,
        monkeypatch,
        grid=grid,
        cmp_strategy="indexed",
        empty_sink=True,
        constant_projection=True,
    )


@pytest.mark.npu
def test_split_kv_positive_infinite_sink(monkeypatch):
    """An infinite sink absorbs all probability for its own head only."""
    case = _exercise_attention(
        8, 8, False, monkeypatch, grid=28, cmp_strategy="indexed", return_result=True
    )
    inputs, baseline = case["inputs"], case["output"]
    assert torch.count_nonzero(baseline[:, 0]) > 0
    inputs[13][:, 0] = torch.inf
    actual = _run_with_workspace_views(case["op"], *inputs).cpu()
    assert torch.count_nonzero(actual[:, 0]) == 0
    assert torch.equal(actual[:, 1:], baseline[:, 1:])


@pytest.mark.npu
@pytest.mark.parametrize("compressed_page_size", [64, 128])
def test_resident_sequence_with_padded_cache(monkeypatch, compressed_page_size):
    # Constant projections isolate physical-index publication from projection rounding.
    _exercise_attention(
        64,
        96,
        False,
        monkeypatch,
        grid=28,
        cmp_strategy="indexed",
        win_pages=9,
        cmp_pages=17,
        sequence_case="packed",
        compressed_page_size=compressed_page_size,
        window_page_padding=17,
        compressed_page_padding=17,
        cache_storage_offset=64,
        constant_projection=True,
    )


@pytest.mark.npu
@pytest.mark.parametrize("heads", [8, 16])
def test_small_token_wider_attention(heads, monkeypatch):
    """The tile-work criterion also covers a wider attention reduction."""
    _exercise_attention(
        heads,
        10,
        False,
        monkeypatch,
        cmp_pages=42,
        win_pages=4,
        cmp_strategy="indexed",
        k_attn=2176,
    )


@pytest.mark.npu
@pytest.mark.parametrize(
    "heads,tokens,use_lengths",
    [
        (8, 8, False),
        (64, 64, False),
        (64, 4, False),
        (16, 1, False),
        (16, 8, True),
        (64, 64, True),
    ],
)
def test_public_business_device_against_cpu(heads, tokens, use_lengths, monkeypatch):
    _exercise_attention(heads, tokens, use_lengths, monkeypatch)


@pytest.mark.npu
@pytest.mark.parametrize(
    "heads,tokens,grid,strategy,sequence",
    [
        (8, 8, 1, "indexed", False),
        (16, 6, 2, "predecode", False),
        (64, 8, 7, "indexed", False),
        (16, 8, 28, "indexed", False),
        (64, 64, 14, "indexed", False),
        (16, 8, 7, "indexed", "packed"),
    ],
)
def test_selected_grid_device_against_cpu(
    heads, tokens, grid, strategy, sequence, monkeypatch
):
    _exercise_attention(
        heads,
        tokens,
        False,
        monkeypatch,
        grid=grid,
        cmp_strategy=strategy,
        cmp_pages=42,
        win_pages=9,
        sequence_case=sequence,
        compressed_page_size=64,
        window_page_padding=64,
        compressed_page_padding=96,
        cache_storage_offset=64,
    )


@pytest.mark.ascendc_toolchain
@pytest.mark.parametrize(
    "heads,tokens,grid,strategy",
    [
        (8, 8, 1, "indexed"),
        (16, 6, 3, "predecode"),
        (64, 16, 7, "indexed"),
        (16, 8, 29, "indexed"),
        (64, 8, 31, "predecode"),
    ],
)
def test_selected_grid_codegen(heads, tokens, grid, strategy):
    _compile_mega(heads, tokens, grid, strategy=strategy, nc=42)


@pytest.mark.npu
def test_window_cache_slot_boundaries(monkeypatch):
    import torch

    # Check skipped/reserved records, adjacent records and a physical page
    # transition after the fused writer changed to one contiguous 544-B DMA.
    slots = torch.tensor([-1, 0, 127, 128, 129, 255, 256, 257], dtype=torch.int32)
    _exercise_attention(
        16,
        8,
        False,
        monkeypatch,
        win_pages=3,
        slot_override=slots,
        update_kv_gamma=True,
    )


@pytest.mark.npu
@pytest.mark.parametrize(
    "heads,tokens,page_size,strategy,window_padding,compressed_padding,batch,sequence,columns,high_pages",
    [
        (8, 8, 64, "indexed", 64, 96, None, False, 4, False),
        (64, 8, 64, "predecode", 64, 96, None, False, 4, False),
        (16, 8, 64, "predecode", 32, 64, 2, False, 4, False),
        (16, 8, 64, "indexed", 32, 64, None, "packed", 84, True),
        (64, 64, 64, "indexed", 17, 17, None, False, 4, False),
    ],
)
def test_native_cache_device_against_cpu(
    heads,
    tokens,
    page_size,
    strategy,
    window_padding,
    compressed_padding,
    batch,
    sequence,
    columns,
    high_pages,
    monkeypatch,
):
    _exercise_attention(
        heads,
        tokens,
        batch is not None,
        monkeypatch,
        win_pages=9,
        cmp_pages=42,
        cmp_strategy=strategy,
        compressed_page_size=page_size,
        window_page_padding=window_padding,
        compressed_page_padding=compressed_padding,
        cache_storage_offset=64,
        cache_batch=batch,
        sequence_case=sequence,
        sequence_cmp_table_columns=columns,
        sequence_high_pages=high_pages,
        switch_cache_layout=not sequence and batch is None,
    )


@pytest.mark.ascendc_toolchain
@pytest.mark.parametrize("launcher", ["projection", "mxfp8"])
def test_native_standalone_launchers_codegen(launcher):
    """Python launch entries must compile as native hosts without mega imports."""
    if shutil.which("bisheng") is None:
        pytest.skip("CANN bisheng toolchain unavailable; no AOT result")
    dsl = _dsl()
    dt, spec = dsl.dtypes, dsl.TensorSpec
    f32, bf = dt.float32, dt.bfloat16
    fp8, scale = dt.float8_e4m3fn, dt.float8_e8m0
    if launcher == "mxfp8":
        from mega_mla.impl.mxfp8_matmul import Mxfp8MatmulKernel

        op = Mxfp8MatmulKernel(16, 128, 128, 16, 128, 128, 128, 128, used_core_num=28)
        specs = [
            spec(shape, dtype)
            for shape, dtype in [
                ((16, 128), bf),
                ((16, 128), fp8),
                ((128, 128), fp8),
                ((16, 2, 2), scale),
                ((128, 2, 2), scale),
                ((1,), f32),
            ]
        ]
    else:
        from mega_mla.impl.qkv_projection import QkvProjectionOp

        op = QkvProjectionOp(16)
        shapes = [
            ((16, 1280), f32),
            ((16, 512), f32),
            ((16, 8192), bf),
            ((16, 5120), bf),
            ((1, 1280), f32),
            ((1, 512), f32),
            ((1280, 5120), fp8),
            ((512, 5120), fp8),
            ((16, 1280), fp8),
            ((8192, 1280), fp8),
            ((16, 5120), fp8),
            ((16, 80, 2), scale),
            ((16, 1280), fp8),
            ((16, 20, 2), scale),
            ((1280, 80, 2), scale),
            ((512, 80, 2), scale),
            ((8192, 20, 2), scale),
            ((16, 512), bf),
        ]
        specs = [
            spec(shape, dtype, storage_format="nz" if i in (6, 7, 9) else "nd")
            for i, (shape, dtype) in enumerate(shapes)
        ]
    compiled = dsl.compile(op.run, *specs)
    try:
        assert compiled.so_path and Path(compiled.so_path).is_file()
    finally:
        compiled.close()


@pytest.mark.npu
@pytest.mark.parametrize(
    "rows,nz_weight",
    [
        (8, True),
        (16, False),
        (28, True),
        (28, False),
    ],
)
def test_mxfp8_projection_scales_device(rows, nz_weight):
    """Nonuniform scales distinguish MX MMAD from ordinary FP8 multiplication."""
    dsl = _dsl()
    torch_npu = pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU unavailable")
    from mega_mla.impl.mxfp8_matmul import Mxfp8MatmulKernel

    torch.manual_seed(905)
    a = (torch.randn(rows, 128) * 0.2).to(torch.float8_e4m3fn)
    b = (torch.randn(128, 128) * 0.2).to(torch.float8_e4m3fn)
    sa = torch.randint(123, 128, (rows, 2, 2), dtype=torch.uint8).view(
        torch.float8_e8m0fnu
    )
    sb = torch.randint(123, 128, (128, 2, 2), dtype=torch.uint8).view(
        torch.float8_e8m0fnu
    )
    expected = (a.float() * sa.float().reshape(rows, 4).repeat_interleave(32, -1)) @ (
        b.float() * sb.float().reshape(128, 4).repeat_interleave(32, -1)
    ).T
    weight = (
        torch_npu.npu_format_cast(b.npu(), torch_npu.Format.FRACTAL_NZ)
        if nz_weight
        else b.npu()
    )
    if nz_weight:
        assert weight.dtype == torch.float8_e4m3fn
        assert torch_npu.get_npu_format(weight) == torch_npu.Format.FRACTAL_NZ
        assert weight.storage_offset() == 0
        # Physical NZ byte layouts are profiler-sensitive; verify value
        # preservation via an NZ->ND round trip instead, and rely on the
        # end-to-end output checks below to catch any storage mismatch.
        back = torch_npu.npu_format_cast(weight, torch_npu.Format.ND).cpu()
        assert torch.equal(back.view(torch.uint8), b.view(torch.uint8))
    output_storage = torch.full(
        (rows + 16, 128), 19.0, dtype=torch.bfloat16, device="npu"
    )
    args = [
        output_storage[:rows],
        a.npu(),
        weight,
        sa.npu(),
        sb.npu(),
        torch.zeros(1, device="npu"),
    ]
    types = {
        torch.bfloat16: dsl.dtypes.bfloat16,
        torch.float8_e4m3fn: dsl.dtypes.float8_e4m3fn,
        torch.float8_e8m0fnu: dsl.dtypes.float8_e8m0,
        torch.int8: dsl.dtypes.int8,
        torch.float32: dsl.dtypes.float32,
    }
    op = Mxfp8MatmulKernel(
        rows,
        128,
        128,
        min(rows, 16),
        128,
        128,
        128,
        128,
        b_gm_nz=nz_weight,
        used_core_num=1,
    )
    fn = dsl.compile(
        op.run,
        *(
            dsl.TensorSpec(
                tuple(t.shape),
                types[t.dtype],
                storage_format="nz" if i == 2 and nz_weight else "nd",
            )
            for i, t in enumerate(args)
        ),
    )
    try:
        for _ in range(3):
            args[0].fill_(float("nan"))
            output_storage[rows:].fill_(19.0)
            fn(*args)
            torch.npu.synchronize()
            torch.testing.assert_close(
                args[0].cpu().float(), expected, rtol=0.01, atol=0.002
            )
            assert torch.all(output_storage[rows:].cpu() == 19.0), (
                "tail store overwrote guard rows"
            )
    finally:
        fn.close()


@pytest.mark.npu
@pytest.mark.parametrize(
    "heads,tokens,k,pages,use_lengths",
    [
        (16, 8, 640, 33, True),
        (16, 8, 2176, 256, True),
        (16, 16, 640, 129, "token"),
        (64, 64, 640, 257, True),
    ],
)
def test_full_predecode_indexed_pair(heads, tokens, k, pages, use_lengths, monkeypatch):
    pre = _exercise_attention(
        heads,
        tokens,
        use_lengths,
        monkeypatch,
        cmp_pages=pages,
        k_attn=k,
        cmp_strategy="predecode",
        return_result=True,
    )
    indexed = _exercise_attention(
        heads,
        tokens,
        use_lengths,
        monkeypatch,
        cmp_pages=pages,
        k_attn=k,
        cmp_strategy="indexed",
        return_result=True,
    )
    assert indexed["op"].selected_cmp_decode_strategy == "indexed"
    assert indexed["op"]._workspace["cmp_dec"].shape == (1, 1, 512)
    torch.testing.assert_close(indexed["gathered"], pre["gathered"], rtol=0, atol=0)
    torch.testing.assert_close(indexed["output"], pre["output"], rtol=0, atol=0)
    print(
        "ADAPTIVE_PAIR_PASS",
        heads,
        tokens,
        k,
        pages,
        "cpu_max_abs",
        indexed["max_abs"],
        flush=True,
    )


@pytest.mark.npu
@pytest.mark.parametrize("heads", [8, 16, 64])
def test_indexed_decode_projection_overlap(heads, monkeypatch):
    """Compare early selected decoding with independent full-cache decoding."""
    reference = _exercise_attention(
        heads,
        8,
        False,
        monkeypatch,
        cmp_pages=42,
        win_pages=4,
        cmp_strategy="predecode",
        return_result=True,
    )
    indexed = _exercise_attention(
        heads,
        8,
        False,
        monkeypatch,
        cmp_pages=42,
        win_pages=4,
        cmp_strategy="indexed",
        return_result=True,
    )
    torch.testing.assert_close(
        indexed["gathered"], reference["gathered"], rtol=0, atol=0
    )
    torch.testing.assert_close(indexed["output"], reference["output"], rtol=0, atol=0)


@pytest.mark.ascendc_toolchain
@pytest.mark.parametrize("grid", [28, 32])
@pytest.mark.parametrize("heads", [8, 16, 64])
def test_indexed_overlap_codegen(heads, grid):
    _compile_mega(heads, 8, grid, strategy="indexed", nc=42)


@pytest.mark.npu
def test_auto_short_long_short_same_object(monkeypatch):
    shared = None
    for pages, expected in [(5, "predecode"), (33, "indexed"), (5, "predecode")]:
        result = _exercise_attention(
            16,
            8,
            True,
            monkeypatch,
            cmp_pages=pages,
            reuse_op=shared,
            return_result=True,
        )
        shared = result["op"]
        assert shared.selected_cmp_decode_strategy == expected
        print("ADAPTIVE_AUTO_PASS", pages, expected, flush=True)


@pytest.mark.ascendc_toolchain
@pytest.mark.parametrize("heads", [8, 16])
@pytest.mark.parametrize("strategy", ["predecode", "indexed"])
def test_full_strategy_codegen(strategy, heads):
    _compile_mega(heads, 8, 28, strategy=strategy, nc=33, length_stride=4)


@pytest.mark.npu
@pytest.mark.parametrize(
    "kind,unroll",
    [
        ("window_scales", None),
        ("window_records", None),
        ("window_decode", None),
        ("mainline_window", None),
        ("mainline_compressed", None),
        ("compressed", 1),
        ("compressed", 2),
        ("compressed", 4),
    ],
)
def test_cache_record_layout(kind, unroll):
    """Byte-exact checks formerly exposed as three standalone probe scripts."""
    _dsl()
    pytest.importorskip("torch_npu", reason="torch_npu unavailable")
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU unavailable")
    torch.npu.set_device(0)
    WindowCacheScaleProbe = _device_probes().WindowCacheScaleProbe
    WindowCacheRecordProbe = _device_probes().WindowCacheRecordProbe
    CompressedCacheDecodeProbe = _device_probes().CompressedCacheDecodeProbe

    if kind == "window_scales":
        torch.manual_seed(671)
        rows = 64
        x = (torch.randn(rows, 64) * 3).to(torch.bfloat16)
        x_full = torch.zeros((1, rows, 1, 512), dtype=torch.bfloat16)
        x_full[0, :, 0, :64] = x
        expected = quantize_fp8(x_full)[0, :, 0]
        data = torch.empty((rows, 64), dtype=torch.int8, device="npu")
        scale = torch.empty((rows, 2), dtype=torch.int16, device="npu")
        WindowCacheScaleProbe().run(x_full.reshape(rows, 512).npu(), data, scale)
        torch.npu.synchronize()
        assert torch.equal(data.cpu().view(torch.uint8), expected[:, :64])
        assert torch.equal(scale.cpu().view(torch.uint8), expected[:, 512:516])
    elif kind == "window_decode":
        # All256 E4M3 byte patterns, signed zero, NaNs and scale boundaries.
        cache = torch.empty((1, 16, 1, 544), dtype=torch.uint8)
        cache[..., :512] = torch.arange(512).remainder(256).to(torch.uint8)
        exponents = torch.tensor(
            [-127, -126, -120, -12, -1, 0, 1, 12, 80, 100, 120, 124, 125, 126, 127, 0]
        )
        scales = torch.exp2(exponents.float()).to(torch.bfloat16).repeat(16, 1)
        cache[..., 512:] = scales.view(torch.uint8).view(1, 16, 1, 32)
        expected = dequantize_fp8(cache).reshape(16, 512)
        src = cache.reshape(16, 544).npu()
        dst = torch.empty((16, 512), dtype=torch.bfloat16, device="npu")
        pressure = BenchmarkCachePressure()
        probe = WindowCacheRecordProbe()
        pressure.apply()
        probe.run_decode(src, dst)
        torch.npu.synchronize()
        actual = dst.cpu()
        assert torch.equal(torch.isnan(actual), torch.isnan(expected))
        valid = ~torch.isnan(expected)
        torch.testing.assert_close(
            actual.view(torch.int16)[valid],
            expected.view(torch.int16)[valid],
            rtol=0,
            atol=0,
        )
    elif kind in ("mainline_window", "mainline_compressed"):
        compressed = kind == "mainline_compressed"
        record, payload, groups = (320, 256, 32) if compressed else (544, 512, 16)
        cache = torch.empty((1, 16, 1, record), dtype=torch.uint8)
        cache[..., :payload] = torch.arange(payload).remainder(256).to(torch.uint8)
        exponent = torch.tensor(
            [-127, -126, -120, -12, -1, 0, 1, 12, 80, 100, 120, 124, 125, 126, 127, 0]
        )
        scales = (
            torch.exp2(exponent.repeat(groups // 16).float())
            .to(torch.bfloat16)
            .repeat(16, 1)
        )
        cache[..., payload:] = scales.view(torch.uint8).view(1, 16, 1, record - payload)
        expected = (
            dequantize_fp4(cache) if compressed else dequantize_fp8(cache)
        ).reshape(16, 512)
        src = cache.reshape(16, record).npu()
        dst = torch.empty((32, 17, 16), dtype=torch.bfloat16, device="npu")
        probe = _device_probes().MainlineCacheDecodeProbe(compressed)
        pressure = BenchmarkCachePressure()
        pressure.apply()
        probe.run(src, dst)
        torch.npu.synchronize()
        actual = dst.cpu().permute(1, 0, 2)[:16].contiguous().reshape(16, 512)
        assert torch.equal(torch.isnan(actual), torch.isnan(expected))
        finite_or_inf = ~torch.isnan(expected)
        torch.testing.assert_close(
            actual.view(torch.int16)[finite_or_inf],
            expected.view(torch.int16)[finite_or_inf],
            rtol=0,
            atol=0,
        )
    elif kind == "window_records":
        torch.manual_seed(672)
        x = (torch.randn(2, 512) * 3).to(torch.bfloat16)
        expected = quantize_fp8(x.reshape(1, 2, 1, 512))
        cache = torch.zeros((1, 2, 1, 544), dtype=torch.uint8, device="npu")
        flat = cache.reshape(1, 2 * 544)
        WindowCacheRecordProbe().run(
            x.npu(), flat.view(torch.int8), flat.view(torch.uint64)
        )
        torch.npu.synchronize()
        assert torch.equal(cache.cpu(), expected)
    else:
        torch.manual_seed(673)
        rows = 8
        x = (torch.randn((1, rows, 1, 512)) * 2).to(torch.bfloat16)
        cache = quantize_fp4(x)
        assert cache.shape[-1] == 320
        expected = dequantize_fp4(cache).reshape(rows, 512)
        src = cache.reshape(rows, 320).npu()
        dst = torch.empty((rows, 512), dtype=torch.bfloat16, device="npu")
        CompressedCacheDecodeProbe(unroll).run(src, dst)
        torch.npu.synchronize()
        torch.testing.assert_close(
            dst.cpu().view(torch.int16), expected.view(torch.int16), atol=0, rtol=0
        )


@pytest.mark.npu
@pytest.mark.parametrize("rotary", [False, True])
def test_query_projection_rope_tile_rounding_and_reuse(rotary):
    dsl = _dsl()
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU unavailable")
    torch.npu.set_device(0)
    torch.manual_seed(1039)
    x = torch.randn(48, 256) * 3
    ties = torch.tensor(
        [
            1 + 2**-8,
            1 + 3 * 2**-8,
            -1 - 2**-8,
            -1 - 3 * 2**-8,
            0.0,
            -0.0,
            2**-126,
            -(2**-126),
        ]
    )
    x[0] = ties.repeat(32)
    theta = torch.randn(48, 32)
    co, si = torch.full((48, 64), float("nan")), torch.full((48, 64), float("nan"))
    co[:, :32], si[:, :32] = theta.cos(), theta.sin()
    values = [
        x.npu(),
        co.npu(),
        si.npu(),
        torch.empty(48, 256, dtype=torch.bfloat16, device="npu"),
    ]
    pointers = [v.data_ptr() for v in values]
    types = {torch.float32: dsl.dtypes.float32, torch.bfloat16: dsl.dtypes.bfloat16}
    probe = _device_probes().QueryProjectionRopeTileProbe(rotary)
    program = dsl.compile(
        probe.run, *[dsl.TensorSpec(tuple(v.shape), types[v.dtype]) for v in values]
    )
    pressure = BenchmarkCachePressure()
    first = None
    try:
        for repeat in range(3):
            xx = x if repeat != 1 else x.roll(7, 0)
            cc, ss = (co, si) if repeat != 1 else (co.roll(1, 0), si.roll(1, 0))
            padded = torch.zeros(48, 512)
            start = 256 if rotary else 0
            padded[:, start:start + 256] = xx
            rotated = _rope_cpu(padded.to(torch.bfloat16), cc[:, :32], ss[:, :32])
            expected = (
                (rotated.float() * (1.0 / (512**0.5)))
                .to(torch.bfloat16)[:, start:start + 256]
                .contiguous()
            )
            if repeat == 0:
                direct = (
                    (
                        _rope_cpu(padded, cc[:, :32], ss[:, :32]).float()
                        * (1.0 / (512**0.5))
                    ).to(torch.bfloat16)[:, start:start + 256]
                    if rotary
                    else (xx * (1.0 / (512**0.5))).to(torch.bfloat16)
                )
                assert torch.any(direct != expected), (
                    "case must detect a missing projection BF16 boundary"
                )
            for device, cpu in zip(values[:3], (xx, cc, ss)):
                device.copy_(cpu.npu())
            values[-1].fill_(float("nan"))
            pressure.apply()
            program(*values)
            torch.npu.synchronize()
            actual = values[-1].cpu()
            assert torch.isfinite(actual).all()
            torch.testing.assert_close(
                actual.view(torch.int16), expected.view(torch.int16), rtol=0, atol=0
            )
            if repeat == 0:
                first = actual.clone()
            elif repeat == 2:
                assert torch.equal(first, actual)
            assert pointers == [v.data_ptr() for v in values]
    finally:
        program.close()


@pytest.mark.npu
@pytest.mark.parametrize("empty", [False, True])
@pytest.mark.parametrize("ordered", [False, True])
def test_mainline_attention_negative_slots_and_reuse(empty, ordered):
    dsl = _dsl()
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU unavailable")
    torch.npu.set_device(0)
    torch.manual_seed(919)
    torch.set_num_threads(4)
    q = (torch.randn(96, 64, 512) * 0.04).to(torch.bfloat16)
    win = quantize_fp8(torch.randn(4, 128, 1, 512).to(torch.bfloat16))
    cmp = quantize_fp4(torch.randn(42, 128, 1, 512).to(torch.bfloat16))
    wi = torch.randint(0, 4 * 128, (96, 128), dtype=torch.int32)
    ci = torch.randint(0, 42 * 128, (96, 512), dtype=torch.int32)
    valid_wi, valid_ci = wi.clone(), ci.clone()
    wi[:, ::7], ci[:, ::11] = -1, -7
    for indices, valid in ((wi, valid_wi), (ci, valid_ci)):
        # Isolate single holes, either invalid side, repeated valid addresses,
        # both invalid sides and the most-negative sentinel within one launch.
        indices[1:7] = valid[1:7]
        indices[1, ::16] = -1
        indices[2, 1::2] = -7
        indices[3, 1::2] = indices[3, ::2]
        indices[4, ::16] = -1
        indices[4, 1::16] = -7
        indices[5, ::2] = -1
        indices[6, ::16] = torch.iinfo(torch.int32).min
    wi[0], ci[0] = -1, -1
    if empty:
        wi.fill_(-1)
        ci.fill_(-1)
    sink = torch.randn(1, 64)
    inputs = [
        q.npu(),
        win.npu(),
        cmp.npu(),
        wi.npu(),
        ci.npu(),
        sink.npu(),
        torch.zeros(1, 512, dtype=torch.bfloat16, device="npu"),
        torch.empty_like(q, device="npu"),
    ]
    ptrs = [x.data_ptr() for x in inputs]
    types = {
        torch.bfloat16: dsl.dtypes.bfloat16,
        torch.uint8: dsl.dtypes.uint8,
        torch.int32: dsl.dtypes.int32,
        torch.float32: dsl.dtypes.float32,
    }
    probe = _device_probes().MainlineAttentionProbe(ordered)
    fn = dsl.compile(
        probe.run, *[dsl.TensorSpec(tuple(x.shape), types[x.dtype]) for x in inputs]
    )
    pressure = BenchmarkCachePressure()
    first = None
    try:
        for repeat in range(3):
            wc, cc = (
                (win, cmp)
                if repeat != 1
                else (win.flip(1).contiguous(), cmp.flip(1).contiguous())
            )
            widx, cidx = (wi, ci) if repeat != 1 else (wi.roll(1, 1), ci.roll(3, 1))
            inputs[1].copy_(wc.npu())
            inputs[2].copy_(cc.npu())
            inputs[3].copy_(widx.npu())
            inputs[4].copy_(cidx.npu())
            wd = dequantize_fp8(wc).reshape(-1, 512)
            cd = dequantize_fp4(cc).reshape(-1, 512)
            gathered = torch.cat(
                (wd[widx.clamp_min(0).long()], cd[cidx.clamp_min(0).long()]), 1
            )
            invalid = torch.cat((widx < 0, cidx < 0), 1)
            gathered[invalid] = 0
            expected = _attention_reference(q, gathered, invalid, sink)
            pressure.apply()
            fn(*inputs)
            torch.npu.synchronize()
            actual = inputs[-1].cpu()
            torch.testing.assert_close(actual, expected, rtol=0.01, atol=0.002)
            assert torch.all(actual[0] == 0)
            if repeat == 0:
                first = actual.clone()
            elif repeat == 2:
                assert torch.equal(first, actual)
            assert ptrs == [x.data_ptr() for x in inputs]
            torch.testing.assert_close(inputs[3].cpu(), widx, rtol=0, atol=0)
            torch.testing.assert_close(inputs[4].cpu(), cidx, rtol=0, atol=0)
    finally:
        fn.close()


@pytest.mark.npu
def test_sequence_large_page_table_fallback_device(monkeypatch):
    _exercise_attention(
        16,
        8,
        False,
        monkeypatch,
        cmp_pages=17,
        win_pages=9,
        cmp_strategy="indexed",
        sequence_case=True,
        sequence_cmp_table_columns=65,
    )


@pytest.mark.npu
def test_sequence_fixed_query_layout_device(monkeypatch):
    _exercise_attention(
        16,
        8,
        False,
        monkeypatch,
        cmp_pages=17,
        win_pages=9,
        cmp_strategy="indexed",
        sequence_case="fixed",
    )


@pytest.mark.npu
@pytest.mark.parametrize(
    "tokens,k,strategy,sequence",
    [
        (14, 256, "indexed", False),
        (28, 640, "indexed", True),
        (64, 640, "predecode", True),
    ],
)
def test_h64_cv_shared_kv_boundaries(tokens, k, strategy, sequence, monkeypatch):
    _exercise_attention(
        64,
        tokens,
        "token" if not sequence else False,
        monkeypatch,
        cmp_pages=42,
        k_attn=k,
        cmp_strategy=strategy,
        win_pages=9 if sequence else 4,
        sequence_case=sequence,
    )


# ============================================================================
# Single-shape pressure benchmark
# ============================================================================


def benchmark_attention(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default=str(SAMPLE_DIR))
    parser.add_argument("--mode", choices=("proj", "cache", "attn"), default="attn")
    parser.add_argument("--tokens", type=int, default=8)
    parser.add_argument("--heads", type=int, default=16)
    parser.add_argument("--k", type=int, default=640)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeat", type=int, default=50)
    parser.add_argument("--pressure-mib", type=int, default=256)
    parser.add_argument("--graph", action="store_true")
    parser.add_argument("--snapshot")
    parser.add_argument("--compare")
    parser.add_argument("--skip-ref", action="store_true")
    cli = parser.parse_args(argv)
    import torch_npu  # Register the NPU backend after parsing --help.

    torch.npu.set_device(0)
    torch.manual_seed(31)
    torch.set_num_threads(4)
    sys.path.insert(0, cli.source)
    import cannbotdsl
    from mega_mla.impl.mega_mla_kernel import MegaMlaKernel
    from mega_mla.mega_mla import MegaMlaOp

    t, h, d, ps, kw = cli.tokens, cli.heads, 512, 128, 128
    k = cli.k
    nc = max(5, (k - kw + ps - 1) // ps + 1)
    x = (torch.randn(t, 5120) * 0.1).to(torch.bfloat16)
    gfq, gfk = torch.rand(1, 1280) + 0.5, torch.rand(1, 512) + 0.5
    weights = [
        (torch.randn(n, width) * 0.05).to(torch.float8_e4m3fn)
        for n, width in ((1280, 5120), (512, 5120), (h * d, 1280))
    ]
    scales = [
        torch.full((n, width // 64, 2), 125, dtype=torch.uint8).view(
            torch.float8_e8m0fnu
        )
        for n, width in ((1280, 5120), (512, 5120), (h * d, 1280))
    ]
    theta = torch.randn(t, 32)
    cos, sin = theta.cos(), theta.sin()
    win_float = (torch.randn(2, ps, 1, d) * 0.1).to(torch.bfloat16)
    cmp_float = (torch.randn(nc, ps, 1, d) * 0.1).to(torch.bfloat16)
    indices_in_kvcache = torch.randint(ps, 2 * ps, (t, kw), dtype=torch.int32)
    extra_indices_in_kvcache = torch.randint(
        ps, nc * ps, (t, k - kw), dtype=torch.int32
    )
    indices_in_kvcache[:, ::7] = -1
    extra_indices_in_kvcache[:, ::11] = -1
    slot = torch.arange(ps, ps + t, dtype=torch.int32)
    sink = torch.randn(1, h)
    wa, wkv, wb = [
        torch_npu.npu_format_cast(w.npu(), torch_npu.Format.FRACTAL_NZ) for w in weights
    ]
    win = quantize_fp8(win_float).npu()
    cmp = quantize_fp4(cmp_float).npu()
    wr = int(win.shape[-1])
    wkc = win.view(2, ps * wr).view(torch.int8)

    from mega_mla.impl.attention_workspace import AttentionWorkspaceLayout

    layout = AttentionWorkspaceLayout(t, h, k, nc, ps, "predecode")
    storage, w = layout.allocate("npu")
    qr, kv, qfull = w["qr"], w["kv"], w["qfull"]
    x8, sx, qn8, sqn = w["x8"], w["sx"], w["qn8"], w["sqn"]
    kvn, qb = w["kvn"], w["qb"]
    out = torch.empty((t, h, d), dtype=torch.bfloat16, device="npu")
    wi, ci = indices_in_kvcache.npu(), extra_indices_in_kvcache.npu()
    args = [
        x.npu(),
        gfq.npu(),
        gfk.npu(),
        wa,
        wkv,
        wb,
        *(s.npu() for s in scales),
        win,
        cmp,
        wi,
        ci,
        sink.npu(),
        cos.npu(),
        sin.npu(),
        slot.npu(),
        wi,
        ci,
        wi,
        ci,
        out,
        *layout.arguments(storage),
    ]
    assert len(args) == 27
    grid = int(torch.npu.get_device_properties(0).cube_core_num)
    init = dict(
        k=k, page_size=ps, win_len=kw, grid=grid, mode=cli.mode, tokens=t, heads=h
    )
    op = MegaMlaOp(**init)
    print(
        json.dumps(
            dict(
                stage="compile",
                dsl=cannbotdsl.__version__,
                source=cli.source,
                mode=cli.mode,
                t=t,
                h=h,
                k=k,
                grid=grid,
                win_record=wr,
                cmp_record=int(cmp.shape[-1]),
            )
        ),
        flush=True,
    )
    kernel_init = dict(
        mode=cli.mode,
        tokens=t,
        grid=grid,
        gather_batch=op.gather_batch,
        heads=h,
        workspace_layout=layout,
    )
    op.kernel = MegaMlaKernel(k, ps, kw, **kernel_init)
    launch_args = args
    dtype_map = {
        torch.float32: cannbotdsl.dtypes.float32,
        torch.bfloat16: cannbotdsl.dtypes.bfloat16,
        torch.int8: cannbotdsl.dtypes.int8,
        torch.uint8: cannbotdsl.dtypes.uint8,
        torch.uint64: cannbotdsl.dtypes.uint64,
        torch.uint32: cannbotdsl.dtypes.uint32,
        torch.int32: cannbotdsl.dtypes.int32,
        torch.float8_e4m3fn: cannbotdsl.dtypes.float8_e4m3fn,
        torch.float8_e8m0fnu: cannbotdsl.dtypes.float8_e8m0,
    }
    specs = [
        cannbotdsl.TensorSpec(
            tuple(value.shape),
            dtype_map[value.dtype],
            storage_format="nz" if i in (3, 4, 5) else "nd",
        )
        for i, value in enumerate(launch_args)
    ]
    compiled = cannbotdsl.compile(op._launch_mega_mla, *specs)

    def launch():
        return compiled(*launch_args)

    pressure = BenchmarkCachePressure(cli.pressure_mib)
    pressure.apply()
    launch()
    torch.npu.synchronize()
    for _ in range(cli.warmup):
        pressure.apply()
        launch()
    torch.npu.synchronize()
    if cli.graph:
        pressure.apply()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            launch()
        torch.npu.synchronize()
        launch = graph.replay
    for _ in range(cli.repeat):
        pressure.apply()
        launch()
    torch.npu.synchronize()
    print(
        json.dumps(
            dict(
                stage="measured",
                warmup=cli.warmup,
                repeat=cli.repeat,
                graph=cli.graph,
                pressure_mib=cli.pressure_mib,
                pressure_operation="fp32_reducesum_read",
            )
        ),
        flush=True,
    )
    # Attention/cache fusion keeps normalized KV in UB. Its private GM slot
    # remains populated only by mode=proj, so never snapshot unwritten storage.
    selected = (0, 1, 2, 10, 11, 12, 13, 18)
    if cli.mode == "proj":
        selected = (*selected, 17)
    else:
        selected = (*selected, 31)
        if cli.mode == "attn":
            selected = (*selected, 36)
    diagnostics = {
        0: qr,
        1: kv,
        2: qfull,
        10: x8,
        11: sx,
        12: qn8,
        13: sqn,
        17: kvn,
        18: wkc,
        31: qb,
        36: out,
    }
    snapshot = {str(i): diagnostics[i].cpu() for i in selected}
    if cli.snapshot:
        torch.save(snapshot, cli.snapshot)
    if cli.compare:
        baseline = torch.load(cli.compare, weights_only=True)
        comparison = {}
        for key, value in snapshot.items():
            base = baseline[key]
            if value.dtype in (torch.float8_e4m3fn, torch.float8_e8m0fnu, torch.int8):
                comparison[key] = int(
                    (value.view(torch.uint8) != base.view(torch.uint8)).sum()
                )
            else:
                comparison[key] = float((value.float() - base.float()).abs().max())
        print(json.dumps(dict(stage="comparison", deltas=comparison)), flush=True)
    if cli.skip_ref or cli.mode == "proj":
        return
    golden_win = quantize_fp8(win_float)
    # Independent CPU RMS, preserving the BF16 round before the reduction and
    # the BF16 result consumed by RoPE. No dependency on a diagnostic GM slot.
    kv_rounded = kv.cpu().to(torch.bfloat16).float()
    kv_normalized = (
        kv_rounded
        * torch.rsqrt(kv_rounded.square().mean(-1, keepdim=True) + 1e-20)
        * gfk
    ).to(torch.bfloat16)
    rotated = _rope_cpu(kv_normalized, cos, sin)
    golden_win.view(-1, wr)[slot.long()] = quantize_fp8(
        rotated.reshape(1, t, 1, d)
    ).reshape(t, wr)
    wd = dequantize_fp8(golden_win).reshape(-1, d)
    cd = dequantize_fp4(cmp.cpu()).reshape(-1, d)
    gathered = torch.cat(
        (
            wd[indices_in_kvcache.clamp_min(0).long()],
            cd[extra_indices_in_kvcache.clamp_min(0).long()],
        ),
        1,
    )
    invalid = torch.cat((indices_in_kvcache < 0, extra_indices_in_kvcache < 0), 1)
    gathered[invalid] = 0
    torch.testing.assert_close(win.cpu(), golden_win, rtol=0, atol=0)
    qgold = (
        _rope_cpu(qfull.cpu().reshape(t, h, d), cos[:, None], sin[:, None]).float()
        / d**0.5
    ).to(torch.bfloat16)
    torch.testing.assert_close(qb.cpu(), qgold, rtol=0, atol=0)
    out_error = None
    if cli.mode == "attn":
        s = (qgold.float() @ gathered.float().transpose(1, 2)).masked_fill(
            invalid[:, None, :], -1.7e38
        )
        maximum = torch.maximum(s.amax(-1, keepdim=True), sink[:, :, None])
        exp = torch.exp(s - maximum)
        p = (
            exp / (exp.sum(-1, keepdim=True) + torch.exp(sink[:, :, None] - maximum))
        ).to(torch.bfloat16)
        expected = (p.float() @ gathered.float()).to(torch.bfloat16)
        torch.testing.assert_close(out.cpu(), expected, rtol=0.01, atol=0.002)
        out_error = float((out.cpu().float() - expected.float()).abs().max())
    print(
        json.dumps(
            dict(
                stage="validation_pass",
                cache_bytes_exact=True,
                online_attention=True,
                qb_exact=True,
                out_max_error=out_error,
            )
        ),
        flush=True,
    )


# ============================================================================
# Matched physical/logical page benchmark
# ============================================================================


def benchmark_paged_attention(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--logical", action="store_true")
    parser.add_argument("--heads", type=int, nargs="+", default=[16, 64])
    parser.add_argument(
        "--capacities", type=int, nargs="+", default=[2048, 65536, 1048576]
    )
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--tokens", type=int, default=8)
    parser.add_argument("--ratio", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeat", type=int, default=60)
    parser.add_argument("--pressure-mib", type=int, default=256)
    cli = parser.parse_args(argv)
    import numpy as np
    import torch_npu  # Register the NPU backend after parsing --help.

    assert cli.tokens % cli.batch == 0 and cli.ratio > 0
    cli.output.mkdir(parents=True, exist_ok=False)
    generated = cli.output / "generated"
    os.environ["CANNBOTDSL_DUMP_ASCENDC"] = "1"
    os.environ["CANNBOTDSL_DUMP_DIR"] = str(generated.resolve())
    sys.path.insert(0, str(cli.source.resolve()))
    import cannbotdsl as dsl
    from mega_mla.impl.mega_mla_kernel import MegaMlaKernel
    from mega_mla.mega_mla import MegaMlaOp
    from mega_mla.impl.attention_inputs import prepare_attention_arguments

    torch.set_num_threads(4)
    torch.npu.set_device(0)
    pressure = BenchmarkCachePressure(cli.pressure_mib)
    grid = int(torch.npu.get_device_properties(0).cube_core_num)
    t, batch, ps, d, kw, kc = cli.tokens, cli.batch, 128, 512, 128, 2048
    stride = t // batch
    dtype_map = {
        torch.float32: dsl.dtypes.float32,
        torch.bfloat16: dsl.dtypes.bfloat16,
        torch.int8: dsl.dtypes.int8,
        torch.uint8: dsl.dtypes.uint8,
        torch.uint64: dsl.dtypes.uint64,
        torch.uint32: dsl.dtypes.uint32,
        torch.int32: dsl.dtypes.int32,
        torch.float8_e4m3fn: dsl.dtypes.float8_e4m3fn,
        torch.float8_e8m0fnu: dsl.dtypes.float8_e8m0,
    }
    with (cli.output / "ledger.jsonl").open("w") as ledger:
        for heads in cli.heads:
            torch.manual_seed(31)
            x = (torch.randn(t, 5120) * 0.1).to(torch.bfloat16)
            gfq, gfk = torch.rand(1, 1280) + 0.5, torch.rand(1, d) + 0.5
            weights = [
                (torch.randn(n, width) * 0.05).to(torch.float8_e4m3fn)
                for n, width in ((1280, 5120), (d, 5120), (heads * d, 1280))
            ]
            scales = [
                torch.full((n, width // 64, 2), 125, dtype=torch.uint8).view(
                    torch.float8_e8m0fnu
                )
                for n, width in ((1280, 5120), (d, 5120), (heads * d, 1280))
            ]
            qr, kv = [_mx_round(x) @ w.float().T * 0.25 for w in weights[:2]]
            qfull = (
                _mx_round(_rms_reference(qr, gfq)) @ weights[2].float().T * 0.25
            ).to(torch.bfloat16)
            kvnorm = _rms_reference(kv, gfk).to(torch.bfloat16)
            packed = [
                torch_npu.npu_format_cast(w.npu(), torch_npu.Format.FRACTAL_NZ)
                for w in weights
            ]
            del weights
            fixed = [x.npu(), gfq.npu(), gfk.npu(), *packed, *(s.npu() for s in scales)]
            nw = 1 + 2 * batch
            win_initial = quantize_fp8(
                (torch.randn(nw, ps, 1, d) * 0.1).to(torch.bfloat16)
            )
            template = torch.cat(
                [
                    quantize_fp4(
                        (torch.randn(min(8, 257 - start), ps, 1, d) * 0.1).to(
                            torch.bfloat16
                        )
                    )
                    for start in range(0, 257, 8)
                ]
            )
            template_dec = dequantize_fp4(template).reshape(-1, d)
            max_pages = math.ceil(max(cli.capacities) / (ps * cli.ratio))
            max_nc = 1 + batch * max_pages
            pool = template.npu().repeat((math.ceil(max_nc / 257), 1, 1, 1))[:max_nc]
            compiled = {}
            nc_dim = dsl.Dim("PhysicalPages", min=1, max=max_nc)
            table_dim = dsl.Dim("LogicalPages", min=1, max=max_pages)
            for capacity in cli.capacities:
                generator = torch.Generator().manual_seed(71 + capacity)
                logical_pages = math.ceil(capacity / (ps * cli.ratio))
                nc = 1 + batch * logical_pages
                win_table = (
                    (torch.randperm(nw - 1, generator=generator) + 1)
                    .to(torch.int32)
                    .reshape(batch, 2)
                )
                cmp_table = (
                    (torch.randperm(nc - 1, generator=generator) + 1)
                    .to(torch.int32)
                    .reshape(batch, logical_pages)
                )
                wi = torch.randint(
                    0, 2 * ps, (t, kw), dtype=torch.int32, generator=generator
                )
                ci = torch.randint(
                    0,
                    capacity // cli.ratio,
                    (t, kc),
                    dtype=torch.int32,
                    generator=generator,
                )
                wi[:, ::7], ci[:, ::11] = -1, -1
                wi[:, :4] = torch.tensor([0, 127, 128, 255], dtype=torch.int32)
                ci[:, :4] = torch.tensor(
                    [0, 127, 128, capacity // cli.ratio - 1], dtype=torch.int32
                )
                batch_ids = torch.arange(t) // stride

                def physical(index, table):
                    safe = index.clamp_min(0).long()
                    return torch.where(
                        index >= 0,
                        table[batch_ids[:, None], safe // ps].long() * ps + safe % ps,
                        index,
                    ).to(torch.int32)

                wphys, cphys = physical(wi, win_table), physical(ci, cmp_table)
                slot = (win_table[batch_ids, 0] * ps + torch.arange(t) % stride).to(
                    torch.int32
                )
                lengths_w = torch.full((batch,), kw, dtype=torch.int32)
                lengths_c = torch.full(
                    (batch,), min(capacity // cli.ratio, kc), dtype=torch.int32
                )
                theta = (torch.arange(t).float() + capacity)[:, None] * torch.pow(
                    10000.0, -torch.arange(0, 64, 2).float()[None, :] / 64.0
                )
                cos, sin, sink = (
                    theta.cos(),
                    theta.sin(),
                    torch.randn(1, heads, generator=generator),
                )
                win, cmp = win_initial.npu(), pool[:nc]
                indices = (wi, ci) if cli.logical else (wphys, cphys)
                inputs = [
                    *fixed,
                    win,
                    cmp,
                    *(a.npu() for a in indices),
                    sink.npu(),
                    cos.npu(),
                    sin.npu(),
                    slot.npu(),
                ]
                op = MegaMlaOp(grid=grid, heads=heads)
                tables = dict(
                    block_table=win_table.npu(), extra_block_table=cmp_table.npu()
                )
                kwargs = dict(
                    topk_length=lengths_w.npu(), extra_topk_length=lengths_c.npu()
                )
                args, out = prepare_attention_arguments(
                    op, *inputs, **kwargs, **(tables if cli.logical else {})
                )
                # Even physical variants receive the same read-only table ABI
                # placeholders; their compiled kernels never read those slots.
                args[17], args[18] = tables["block_table"], tables["extra_block_table"]
                strategy = op.selected_cmp_decode_strategy
                compile_key = (strategy, op._workspace_layout.nbytes)
                if compile_key not in compiled:
                    owner = MegaMlaOp(grid=grid, heads=heads)
                    init = dict(
                        tokens=t,
                        grid=grid,
                        heads=heads,
                        win_length_stride=stride,
                        cmp_length_stride=stride,
                        cmp_decode_strategy=strategy,
                        workspace_layout=op._workspace_layout,
                    )
                    if cli.logical:
                        init["cache_batch_stride"] = stride
                    owner.kernel = MegaMlaKernel(kw + kc, ps, kw, **init)
                    specs = []
                    for i, a in enumerate(args):
                        shape = tuple(a.shape)
                        if i == 10:
                            shape = (nc_dim, ps, 1, 320)
                        elif i == 18:
                            shape = (batch, table_dim)
                        specs.append(
                            dsl.TensorSpec(
                                shape,
                                dtype_map[a.dtype],
                                storage_format="nz" if i in (3, 4, 5) else "nd",
                            )
                        )
                    print(
                        json.dumps(
                            dict(
                                stage="compile",
                                heads=heads,
                                strategy=strategy,
                                logical=cli.logical,
                            )
                        ),
                        flush=True,
                    )
                    compiled[compile_key] = dsl.compile(owner._launch_mega_mla, *specs)
                    shutil.copyfile(
                        generated / "launch_mega_mla.asc",
                        generated
                        / f"h{heads}_{strategy}_w{op._workspace_layout.nbytes}.asc",
                    )
                fn = compiled[compile_key]
                pressure.apply()
                fn(*args)
                torch.npu.synchronize()
                golden_win = win_initial.clone()
                encoded = quantize_fp8(
                    _rope_cpu(kvnorm, cos, sin).view(1, t, 1, d)
                ).view(t, 544)
                golden_win.view(-1, 544)[slot.long()] = encoded
                wd = dequantize_fp8(golden_win).view(-1, d)
                gathered = torch.cat(
                    (
                        wd[wphys.clamp_min(0).long()],
                        template_dec[cphys.clamp_min(0).long() % (257 * ps)],
                    ),
                    1,
                )
                invalid = torch.cat((wi < 0, ci < 0), 1)
                invalid[:, kw:] |= (
                    torch.arange(kc)[None, :]
                    >= lengths_c.repeat_interleave(stride)[:, None]
                )
                gathered[invalid] = 0
                qb = (
                    _rope_cpu(
                        qfull.view(t, heads, d), cos[:, None], sin[:, None]
                    ).float()
                    / d**0.5
                ).to(torch.bfloat16)
                expected = _attention_reference(qb, gathered, invalid, sink)
                torch.testing.assert_close(win.cpu(), golden_win, rtol=0, atol=0)
                _check_attention_staging(op, qb, gathered, invalid, sink, out)
                actual = out.cpu()
                torch.testing.assert_close(actual, expected, rtol=0.01, atol=0.002)
                for _ in range(cli.warmup + cli.repeat):
                    pressure.apply()
                    fn(*args)
                torch.npu.synchronize()
                assert torch.equal(out.cpu(), actual), (
                    "benchmark output changed across repeats"
                )
                case_id = f"t{t}_b{batch}_h{heads}_l{capacity}_r{cli.ratio}"
                np.savez_compressed(
                    cli.output / f"{case_id}.npz",
                    win_logical=wi.numpy(),
                    cmp_logical=ci.numpy(),
                    win_physical=wphys.numpy(),
                    cmp_physical=cphys.numpy(),
                    block_table=win_table.numpy(),
                    extra_block_table=cmp_table.numpy(),
                    window_cache_slots=slot.numpy(),
                )
                row = dict(
                    case_id=case_id,
                    heads=heads,
                    tokens=t,
                    batch=batch,
                    capacity=capacity,
                    ratio=cli.ratio,
                    logical=cli.logical,
                    strategy=strategy,
                    win_shape=list(win.shape),
                    cmp_shape=list(cmp.shape),
                    win_table_shape=list(win_table.shape),
                    cmp_table_shape=list(cmp_table.shape),
                    warmup=cli.warmup,
                    repeat=cli.repeat,
                    first=1,
                    pressure_mib=cli.pressure_mib,
                    pressure_operation="fp32_reducesum_read",
                    cache_exact=True,
                    gather_exact=True,
                    max_abs=float((actual.float() - expected.float()).abs().max()),
                    output_sha256=hashlib.sha256(
                        actual.view(torch.uint8).numpy().tobytes()
                    ).hexdigest(),
                    so=str(fn.so_path),
                )
                ledger.write(json.dumps(row) + "\n")
                ledger.flush()
                print(json.dumps(dict(stage="case_pass", **row)), flush=True)
            for fn in compiled.values():
                fn.close()
            del pool, fixed, packed, args, inputs, op, compiled, out, win, cmp
            torch.npu.empty_cache()
    (cli.output / "complete").touch()


# ============================================================================
# PR review regressions
# ============================================================================


# PR review regressions: scalar boundaries and cross-call workspace ownership.
@pytest.mark.parametrize("compressed_width", [64, 192, 576])
def test_review_reject_k64_only_before_workspace(business, compressed_width):
    op, values = business
    values["extra_indices_in_kvcache"] = torch.zeros(
        8, compressed_width, dtype=torch.int32
    )
    with pytest.raises(ValueError, match="128"):
        public.prepare_attention_arguments(op, **values)
    assert getattr(op, "_workspace_key", None) is None
    assert not hasattr(op, "_workspace_storage")


@pytest.mark.parametrize(
    "field,value",
    [
        ("page_size", 0),
        ("page_size", -128),
        ("page_size", 128.0),
        ("win_len", 0),
        ("win_len", 192),
        ("win_len", 128.0),
        ("grid", 28.0),
        ("grid", True),
        ("tokens", 0),
        ("tokens", 8.0),
        ("expected_k", True),
        ("expected_k", 640.0),
    ],
)
def test_review_reject_invalid_scalar_geometry(business, field, value):
    op, values = business
    setattr(op, field, value)
    with pytest.raises(ValueError):
        public.prepare_attention_arguments(op, **values)
    assert not hasattr(op, "_workspace_storage")


def test_review_window_boundary_changes_reallocate_sequence_workspace(business):
    op, values = business
    used = torch.full((2,), 4, dtype=torch.int32)
    public.prepare_attention_arguments(op, **values, seqused_q=used)
    original = op._workspace_storage
    op.win_len = 256
    values["indices_in_kvcache"] = torch.zeros(8, 256, dtype=torch.int32)
    values["extra_indices_in_kvcache"] = torch.zeros(8, 384, dtype=torch.int32)
    public.prepare_attention_arguments(op, **values, seqused_q=used)
    assert op._workspace_storage is not original
    assert op._workspace["seq_win_idx"].shape == (8, 256)
    assert op._workspace["seq_cmp_idx"].shape == (8, 384)
    workspace = _byte_workspace(op._workspace_layout.nbytes)
    public.prepare_attention_arguments(
        op, **values, seqused_q=used, workspace=workspace
    )
    assert op._workspace_storage.data_ptr() == workspace.data_ptr()


@pytest.mark.parametrize(
    "window_width,expected", [(64, 0), (128, 64), (192, 0), (256, 64)]
)
def test_review_online_window_tiles(window_width, expected):
    assert use_native_attention(64, window_width, True) == (window_width % 128 == 0)
    assert select_split_kv_parts(64, 64, 28, 640, win_len=window_width) == 1


def _load_public_inputs_for_review():
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "review_nz_inputs", IMPL_DIR / "attention_inputs.py"
    )
    module = importlib.util.module_from_spec(spec)
    module.__package__ = "mega_mla.impl"
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    "aic,aiv,available,expected",
    [
        (28, 56, True, 28),
        (32, 16, True, 8),
        (5, 11, True, 5),
        (0, 56, True, None),
        (28, 0, True, None),
        (28, 56, False, None),
    ],
)
def test_review_current_stream_core_limits(monkeypatch, aic, aiv, available, expected):
    stream, calls = object(), []
    info = SimpleNamespace(cube_core_num=aic, vector_core_num=aiv, available=available)
    monkeypatch.setattr(
        torch,
        "npu",
        SimpleNamespace(
            device=lambda _: nullcontext(), current_stream=lambda _: stream
        ),
        raising=False,
    )
    monkeypatch.setitem(
        sys.modules,
        "cannbotdsl",
        SimpleNamespace(get_platform_info=lambda **kw: (calls.append(kw), info)[1]),
    )
    if expected is None:
        with pytest.raises(RuntimeError, match="current stream"):
            public.available_aic_count(torch.device("cpu"))
    else:
        assert public.available_aic_count(torch.device("cpu")) == expected
    assert calls == [dict(force_refresh=True, stream=stream)]


@pytest.mark.parametrize(
    "kind", ["root", "same_span", "offset", "larger_storage", "transpose", "nd"]
)
def test_review_nz_uses_public_storage_contract(monkeypatch, kind):
    module = _load_public_inputs_for_review()
    monkeypatch.setitem(
        sys.modules,
        "torch_npu",
        SimpleNamespace(
            Format=SimpleNamespace(FRACTAL_NZ=29),
            get_npu_format=lambda _: 0 if kind == "nd" else 29,
        ),
    )
    value = torch.empty((16, 32), dtype=torch.float8_e4m3fn)
    if kind == "same_span":
        value = value.view(16, 32)
    elif kind == "offset":
        value = torch.empty((17, 32), dtype=value.dtype)[1:]
    elif kind == "larger_storage":
        value = torch.empty((17, 32), dtype=value.dtype)[:16]
    elif kind == "transpose":
        value = value.T
    if kind in ("root", "same_span"):
        module._validate_nz_weight("weight", value)
    else:
        with pytest.raises(ValueError, match="complete E4M3 NZ allocation"):
            module._validate_nz_weight("weight", value)


@pytest.mark.parametrize(
    "value,expected",
    [
        (None, 134217728),
        ("bad", 134217728),
        ("0", 134217728),
        ("-1", 134217728),
        ("1048576", 1048576),
    ],
)
def test_review_l2_override_is_lazy_and_tolerant(monkeypatch, value, expected):
    tree = ast.parse((IMPL_DIR / "mxfp8_matmul.py").read_text(encoding="utf-8"))
    fn = next(
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "_l2_capacity_bytes"
    )
    if value is None:
        monkeypatch.delenv("QBMM_MX_L2_SIZE_BYTES", raising=False)
    else:
        monkeypatch.setenv("QBMM_MX_L2_SIZE_BYTES", value)
    namespace = dict(os=os, DEFAULT_L2_CAPACITY_BYTES=128 * 1024 * 1024)
    exec(
        compile(ast.Module(body=[fn], type_ignores=[]), "l2_override", "exec"),
        namespace,
    )
    assert namespace["_l2_capacity_bytes"]() == expected


@pytest.mark.ascendc_toolchain
def test_review_module_import_preserves_search_path():
    pytest.importorskip("cannbotdsl")
    before = list(sys.path)
    from importlib import import_module

    mega = import_module("mega_mla.mega_mla")

    assert sys.path == before
    assert callable(mega.mega_mla)


@pytest.mark.npu
@pytest.mark.parametrize("sequence", [False, True])
def test_review_zero_record_initialized_in_kernel(monkeypatch, sequence):
    _exercise_attention(
        16,
        8,
        False,
        monkeypatch,
        cmp_pages=42,
        win_pages=17 if sequence else 4,
        cmp_strategy="indexed",
        sequence_case=sequence,
        poison_zero=True,
    )


@pytest.mark.parametrize("filename", ["mega_mla_kernel.py", "qkv_projection.py"])
@pytest.mark.parametrize("tokens", [6, 8, 32, 64, 72, 96, 100, 128, 129])
def test_review_split_k_partial_m_transfer_extents(filename, tokens):
    """Execute the actual split-K body with checked CPU transfer endpoints."""
    tree = ast.parse((_sample_file(filename)).read_text(encoding="utf-8"))
    fn = next(
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.FunctionDef)
        and n.name == "_compute_split_k_projection_tile"
    )
    fn.decorator_list = []
    copies = []

    def copy(dst, src, **kwargs):
        assert tuple(dst.shape) == tuple(src.shape)
        copies.append(tuple(dst.shape))
        dst.copy_(src)

    def tile(value, size, coord):
        return value[tuple(slice(s * c, s * (c + 1)) for s, c in zip(size, coord))]

    def ring(shape, dtype=torch.int8):
        data = torch.zeros(shape, dtype=dtype)
        return SimpleNamespace(next_read=lambda: data, next_write=lambda: data)

    pm = max(x for x in range(1, min(64, tokens) + 1) if tokens % x == 0)
    pipeline = SimpleNamespace(
        l1_a=ring((pm, 512)),
        l1_b=ring((128, 512)),
        l1_scale_a=ring((pm, 80)),
        l1_scale_b=ring((80, 128)),
        l0a=ring((pm, 256)),
        l0b=ring((128, 256)),
        l0c=ring((pm, 128), torch.float32),
    )
    namespace = dict(
        const_expr=lambda x: x,
        range_constexpr=range,
        tile_view=tile,
        mem_copy=copy,
        copy_options=lambda **kwargs: kwargs,
        _as_zn_view=lambda x: x,
        matmul=lambda *args, **kwargs: None,
        set_mmad_direction=lambda direction: None,
        cube_sync_block_wait=lambda *args, **kwargs: None,
        PIPE=SimpleNamespace(S=0),
        _P0_CLEAR_READY_FLAG=4,
        BN1=128,
        HID=5120,
        BK1=256,
        KL1_1=512,
        L2_CACHE_DISABLE=4,
    )
    exec(compile(ast.Module(body=[fn], type_ignores=[]), filename, "exec"), namespace)
    owner = SimpleNamespace(
        m=tokens,
        p1_m=pm,
        resident_m=0,
        resident_projection=False,
        dynamic_tokens=False,
        proj=SimpleNamespace(m=tokens, p1_m=pm, p1_m_tiles=(tokens + pm - 1) // pm),
    )
    root_out = torch.full((tokens + 1, 128), -777.0)
    x = torch.zeros((tokens, 5120), dtype=torch.int8)
    weight = torch.zeros((128, 5120), dtype=torch.int8)
    sx = torch.zeros((tokens, 80, 2), dtype=torch.int8)
    sw = torch.zeros((128, 80, 2), dtype=torch.int8)
    for mi in range((tokens + pm - 1) // pm):
        for split in (0, 1):
            namespace[fn.name](
                owner, pipeline, root_out[:-1], x, weight, sx, sw, mi, 0, split
            )
    assert torch.all(root_out[-1] == -777)
    assert (pm, 128) in copies
    assert (pm, 512) in copies
    assert (pm, 80) in copies


@pytest.mark.npu
def test_review_stream_quota_launch_guard(monkeypatch):
    _dsl()
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU unavailable")
    if not hasattr(torch.npu, "set_stream_limit"):
        pytest.skip("torch_npu stream resource limits unavailable")
    from mega_mla.mega_mla import MegaMlaOp, _function_context

    torch.npu.set_device(0)
    stream = torch.npu.Stream()
    quota = min(8, public.available_aic_count(torch.device("npu", 0)))
    torch.npu.synchronize()
    torch.npu.set_stream_limit(stream, cube_num=quota, vector_num=2 * quota)
    try:
        with torch.npu.stream(stream):
            hidden = torch.empty((1, 5120), dtype=torch.bfloat16, device="npu")
            assert public.available_aic_count(hidden.device) == quota
            assert _function_context(hidden, None)[2] == quota
            oversized = MegaMlaOp(grid=quota + 1, heads=8, tokens=1)
            with pytest.raises(ValueError, match="current stream AIC/AIV launch limit"):
                public.prepare_attention_arguments(oversized, hidden, *([None] * 16))
            assert oversized._workspace_storage is None
            _exercise_attention(
                8,
                8,
                False,
                monkeypatch,
                cmp_pages=42,
                win_pages=4,
                cmp_strategy="indexed",
                grid=quota,
            )
            torch.npu.synchronize()
    finally:
        torch.npu.synchronize()
        torch.npu.reset_stream_limit(stream)


# ============================================================================
# Operator-owned Native export and packaging checks
# ============================================================================


@lru_cache(maxsize=1)
def _mega_native_builder():
    """Use the shared packager without changing its implementation or tests."""
    import importlib.util

    path = Path(__file__).resolve().parents[3] / "packaging/native/build.py"
    spec = importlib.util.spec_from_file_location("mega_mla_packaging_checks", path)
    builder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(builder)
    return builder


def _mega_mla_native_namespace(monkeypatch):
    from numbers import Integral
    from mega_mla.impl.mega_mla_continuous import _continuous_compile_geometry

    builder = _mega_native_builder()
    operators, _ = builder.load_catalog()
    source = next(
        (builder.OPS_ROOT / name).resolve()
        for name in operators["mega_mla"]
        if name.endswith("/impl/mega_mla_native.py")
    )
    sample = source.parent
    monkeypatch.syspath_prepend(str(sample))
    import mega_mla.impl.attention_geometry as geometry

    tree = ast.parse(source.read_text(encoding="utf-8"))
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
    for node in functions:
        node.decorator_list = []
    namespace = dict(
        os=os,
        json=json,
        Integral=Integral,
        _continuous_compile_geometry=_continuous_compile_geometry,
        validate_query_heads=geometry.validate_query_heads,
        validate_attention_geometry=geometry.validate_attention_geometry,
        choose_compressed_cache_decode_strategy=geometry.choose_compressed_cache_decode_strategy,
    )
    exec(
        compile(ast.Module(body=functions, type_ignores=[]), str(source), "exec"),
        namespace,
    )
    return namespace


def test_mega_dependencies_are_complete():
    builder = _mega_native_builder()
    operators, groups = builder.load_catalog()
    package = (builder.OPS_ROOT / "attention/mega_mla").resolve()
    assert sorted(operators["mega_mla"]) == sorted(
        p.relative_to(builder.OPS_ROOT).as_posix()
        for p in package.rglob("*.py")
        if "__pycache__" not in p.parts
    )
    assert [Path(n).name for n in operators["mega_full_index"]] == [
        "mega_full_index.py",
        "prologue.py",
        "qli.py",
    ]
    assert (
        groups["ds41"].count("mega_mla") == groups["ds41"].count("mega_full_index") == 1
    )


@pytest.mark.ascendc_toolchain
def test_new_mega_native_discovery(tmp_path):
    pytest.importorskip(
        "torch_npu", reason="collector imports need torch_npu, not an NPU launch"
    )
    from cannbotdsl.aot.collection import discover

    builder = _mega_native_builder()
    operators, _ = builder.load_catalog()
    selected = ["mega_mla", "mega_full_index"]
    sources = tmp_path / "sources"
    builder.materialize_sources(sources, selected, operators)
    with discover(collectors=sources, operators=selected) as tasks:
        assert list(tasks) == selected
        assert all(callable(callback) for callback in tasks.values())


def test_mega_mla_default_profiles(monkeypatch):
    from types import SimpleNamespace

    namespace = _mega_mla_native_namespace(monkeypatch)
    monkeypatch.delenv("CANNBOTDSL_DS41_PROFILES", raising=False)
    calls, closed = [], []

    def compile_profile(profile):
        calls.append(profile)
        return SimpleNamespace(close=lambda: closed.append(profile))

    namespace["_compile_native_profile"] = compile_profile
    continuous_calls = []
    namespace["_compile_continuous_native_profile"] = lambda p: (
        continuous_calls.append(p) or SimpleNamespace(close=lambda: None)
    )
    namespace["export_mega_mla"]()
    assert len(continuous_calls) == 45
    assert {
        p["heads"] for p in continuous_calls
        if p["cmp_lengths"] == "query" and not p["input_quantized"]
        and p["paged"] and p["has_cu_q"] and p["has_used_q"] and p["has_used_win"]
    } == {8, 16, 64}
    assert len(calls) == len(closed) == 48
    assert {
        (
            p["heads"],
            p["input_quantized"],
            p["cmp_decode_strategy"],
            p["batches"],
            p["query_metadata_mode"],
        )
        for p in calls
    } == {
        (h, q, strategy, b, mode)
        for h in (8, 16, 64)
        for q in (False, True)
        for strategy in ("indexed", "predecode")
        for b, mode in ((0, "none"), (8, "none"), (8, "export"), (8, "reuse"))
    }
    assert all(p["dynamic_shapes"] for p in calls)
    assert all(p["dynamic_t"] for p in continuous_calls)
    assert all(p["superkernel"] is False for p in continuous_calls)


def test_continuous_superkernel_native_profiles(monkeypatch, tmp_path):
    namespace = _mega_mla_native_namespace(monkeypatch)
    profiles = [{}, {"superkernel": True}, {"superkernel": False}]
    path = tmp_path / "profiles.json"
    path.write_text(json.dumps({"mega_mla_continuous": profiles}), encoding="utf-8")
    monkeypatch.setenv("CANNBOTDSL_DS41_PROFILES", str(path))
    assert [p["superkernel"] for p in namespace["_continuous_native_profiles"]()] == [
        False, True,
    ]
    assert all("superkernel" not in p for p in namespace["_native_profiles"]())


@pytest.mark.ascendc_toolchain
def test_continuous_superkernel_codegen(monkeypatch):
    if shutil.which("bisheng") is None:
        pytest.skip("CANN bisheng toolchain unavailable")
    from mega_mla.impl.mega_mla_native import (
        _compile_continuous_native_profile,
        _continuous_native_profiles,
    )

    monkeypatch.delenv("CANNBOTDSL_DS41_PROFILES", raising=False)
    profile = dict(_continuous_native_profiles()[0], superkernel=True)
    handle = _compile_continuous_native_profile(profile)
    try:
        assert b"kernel_mega_mla_continuous_0__sk" in Path(handle.so_path).read_bytes()
    finally:
        handle.close()


@pytest.mark.parametrize("heads", [8, 64])
@pytest.mark.parametrize("tokens", [2, 6, 16, 18, 32, 128, 256])
def test_continuous_dynamic_workspace_matches_exact_allocation(tokens, heads):
    from mega_mla.impl.mega_mla_continuous import MegaMlaContinuousWorkspace, _runtime_workspace_regions

    layout = MegaMlaContinuousWorkspace(tokens, heads)
    assert _runtime_workspace_regions(tokens, heads, layout.nbytes) == layout.regions


@pytest.mark.parametrize("entry", ["original", "continuous"])
@pytest.mark.parametrize("heads", [8, 16, 64])
def test_dynamic_contract_reuses_runtime_geometry(entry, heads):
    """The unbounded fallback shares T; bounded continuous-KV schedules specialize T and cores."""
    dsl = _dsl()
    from mega_mla.impl.attention_sequence_inputs import AttentionSequenceConfig
    from mega_mla.mega_mla import _mla_dynamic_contract
    from mega_mla.impl.mega_mla_continuous import _continuous_compile_contract

    contracts, static = [], []
    for t, b, ps, pages, kc, columns, padding in (
        (160 if entry == "continuous" else 8, 1, 128, 33, 512, 2, 0),
        (256, 16, 64, 113, 8192, 2049, 224),
    ):
        cfg = AttentionSequenceConfig(
            t,
            b,
            True,
            True,
            True,
            True,
            True,
            False,
            False,
            False,
            False,
        )
        n = 31 if entry == "original" else 34
        descriptors = [((1,), dsl.dtypes.int32, None, "nd") for _ in range(n)]
        if entry == "continuous":
            shapes = {
                0: (t, 5120),
                1: (t, 5120),
                7: (pages, ps, 544),
                8: (t, kc, 320),
                10: (t, 32),
                11: (t, 32),
                19: (t,),
                20: (t, 2),
                21: (b,),
                22: (b, columns),
                23: (b + 1,),
                24: (b,),
                25: (b,),
                26: (t,),
                27: (t, 5120),
            }
            for i, shape in shapes.items():
                descriptors[i] = (shape, dsl.dtypes.int32, None, "nd")
            descriptors[7] = (
                shapes[7],
                dsl.dtypes.uint8,
                (ps * 544 + padding, 544, 1),
                "nd",
            )
            # Runtime and Native descriptors both supply concrete ND strides.
            table = torch.empty((b, columns), dtype=torch.int32)
            descriptors[22] = (shapes[22], dsl.dtypes.int32, table.stride(), "nd")
            canonical, specs = _continuous_compile_contract(descriptors, cfg, True)
            _, literal = _continuous_compile_contract(descriptors, cfg, False)
            assert specs[22].stride == (specs[22].shape[1], 1)
            assert literal[22].stride == table.stride()
            static.append(tuple(literal))
        else:
            shapes = {
                0: (t, 5120),
                9: (pages, ps, 1, 544),
                10: (pages + 4, ps, 1, 320),
                11: (t + 1, 128),
                12: (t + 2, kc),
                14: (t + 3, 32),
                15: (t + 4, 32),
                16: (t + 1,),
                17: (b, columns),
                18: (b, columns + 1),
                19: (t + 1, 128),
                20: (t + 2, kc),
                21: (t, heads, 512),
                27: (b + 1,),
                28: (b,),
                29: (b,),
                30: (b,),
            }
            for i, shape in shapes.items():
                descriptors[i] = (shape, dsl.dtypes.int32, None, "nd")
            descriptors[9] = (
                shapes[9],
                dsl.dtypes.uint8,
                (ps * 544 + padding, 544, 544, 1),
                "nd",
            )
            descriptors[10] = (
                shapes[10],
                dsl.dtypes.uint8,
                (ps * 320 + padding, 320, 320, 1),
                "nd",
            )
            canonical, specs = _mla_dynamic_contract(descriptors, cfg)
        contracts.append((canonical.signature, tuple(specs)))
    assert contracts[0] == contracts[1]
    if static:
        assert static[0] != static[1]


@pytest.mark.parametrize(
        "tokens",
        [2, 6, 14, 16, 26, 28, 30, 32, 34, 62, 64, 66, 96, 126, 128],
    )
@pytest.mark.parametrize("grid", [28, 32])
def test_continuous_bounded_dynamic_and_static_compile_geometry(tokens, grid):
    from mega_mla.impl.mega_mla_continuous import _continuous_compile_geometry

    assert (
        _continuous_compile_geometry(tokens, grid, True)
        == _continuous_compile_geometry(tokens, grid, False)
        == (tokens, grid)
    )
    assert _continuous_compile_geometry(130, grid, True) == (16, 32)


@pytest.mark.ascendc_toolchain
@pytest.mark.parametrize(
        "tokens",
        [2, 6, 14, 16, 26, 28, 30, 32, 34, 62, 64, 66, 96, 126, 128],
    )
@pytest.mark.parametrize("heads", [8, 64])
@pytest.mark.parametrize("grid", [28, 32])
def test_continuous_bounded_dynamic_matches_static_schedule(tokens, heads, grid):
    from _samples_path import load_sample

    _dsl()
    inputs = load_sample("attention/mega_mla/impl/attention_sequence_inputs.py")
    public = load_sample("attention/mega_mla/impl/mega_mla_continuous.py")
    implementation = load_sample("attention/mega_mla/impl/mega_mla_continuous_kernel.py")
    cfg = inputs.AttentionSequenceConfig(
        tokens, 1, False, False, False, True, False, False, False, False, False
    )
    layouts = [public.MegaMlaContinuousWorkspace(tokens, heads) for _ in range(2)]
    static = implementation.MegaMlaContinuousKernel(
        tokens, heads, 128, 512, grid, layouts[0], sequence_config=cfg
    )
    compile_tokens, compile_grid = public._continuous_compile_geometry(tokens, grid, True)
    dynamic = implementation.MegaMlaContinuousKernel(
        compile_tokens,
        heads,
        128,
        512,
        compile_grid,
        layouts[1],
        sequence_config=cfg,
        dynamic_t=True,
        static_tiling=True,
    )

    def schedule(kernel):
        projection, epilogue = kernel.proj, kernel.epilogue
        return (
            kernel.resident_projection,
            projection.p1_m,
            projection.p1_m_tiles,
            projection.k2.base_m,
            projection.m_tiles,
            epilogue.base_m,
            epilogue.base_n1,
            epilogue.base_n2,
            epilogue.balanced_n,
            epilogue.pipeline_depth,
            epilogue.step_k,
            epilogue.l2_cache_ctl_b,
        )

    assert schedule(dynamic) == schedule(static)
    assert layouts[0].regions == layouts[1].regions


@pytest.mark.parametrize("tokens", [2, 6, 8, 18, 32, 64, 96, 128])
@pytest.mark.parametrize("empty_cmp", [False, True])
def test_continuous_bounded_contract_keeps_t_and_dynamic_cache(tokens, empty_cmp):
    from mega_mla.impl.attention_sequence_inputs import AttentionSequenceConfig
    from mega_mla.impl.mega_mla_continuous import _continuous_compile_contract

    dsl = _dsl()
    contracts = []
    for batches, pages, kc, pitch in ((1, 33, 512, 69632), (2, 97, 1024, 69856)):
        cfg = AttentionSequenceConfig(
            tokens,
            batches,
            False,
            False,
            False,
            True,
            False,
            False,
            False,
            False,
            False,
        )
        descriptors = [((tokens,), dsl.dtypes.int32, None, "nd") for _ in range(34)]
        descriptors[0] = ((tokens, 5120), dsl.dtypes.float8_e4m3fn, None, "nd")
        descriptors[7] = ((pages, 128, 544), dsl.dtypes.uint8, (pitch, 544, 1), "nd")
        capacity = 0 if empty_cmp else kc
        cmp = torch.empty((tokens, capacity, 1, 320), dtype=torch.uint8, device="meta")
        packed = cmp.view(tokens, capacity, 320)
        descriptors[8] = (tuple(packed.shape), dsl.dtypes.uint8, packed.stride(), "nd")
        canonical, specs = _continuous_compile_contract(descriptors, cfg, True)
        if empty_cmp:
            assert specs[8].stride == packed.stride()
        assert specs[0].shape[0] == tokens
        assert canonical.tokens == tokens and canonical.batches == 1
        contracts.append((canonical.signature, tuple(specs)))
    assert contracts[0] == contracts[1]


@pytest.mark.parametrize("value,grid", [(1, 28), (None, 28), ("auto", 28)])
def test_continuous_reject_invalid_dynamic_t(continuous_host_entry, value, grid):
    with pytest.raises(ValueError, match="dynamic_t"):
        continuous_host_entry.call(*continuous_host_entry.inputs, grid=grid, dynamic_t=value)


@pytest.mark.parametrize(
    "entry",
    [
        {"dynamic_t": "invalid"},
        {"superkernel": 1},
        {"tokens": 7},
        {"heads": 32},
        {"grid": True},
        {"cmp_capacity": -1},
        {"cmp_lengths": "invalid"},
        {"first_nz": 1},
        {"window_page_stride": 1},
        {"unknown": 1},
    ],
)
def test_continuous_reject_invalid_export_profiles(monkeypatch, tmp_path, entry):
    namespace = _mega_mla_native_namespace(monkeypatch)
    path = tmp_path / "profiles.json"
    path.write_text(json.dumps({"mega_mla_continuous": [entry]}))
    monkeypatch.setenv("CANNBOTDSL_DS41_PROFILES", str(path))
    with pytest.raises(ValueError):
        namespace["_continuous_native_profiles"]()


@pytest.mark.parametrize(
    "first_nz,second_nz", [(False, False), (False, True), (True, False), (True, True)]
)
@pytest.mark.parametrize("quantized", [False, True])
@pytest.mark.parametrize("superkernel", [False, True])
def test_continuous_native_export_contract(monkeypatch, first_nz, second_nz, quantized, superkernel):
    from mega_mla.impl.attention_sequence_inputs import AttentionSequenceConfig
    from mega_mla.impl.mega_mla_continuous import MegaMlaContinuousWorkspace

    namespace = _mega_mla_native_namespace(monkeypatch)
    monkeypatch.delenv("CANNBOTDSL_DS41_PROFILES", raising=False)
    p = dict(
        namespace["_continuous_native_profiles"]()[0],
        first_nz=first_nz,
        second_nz=second_nz,
        input_quantized=quantized,
        superkernel=superkernel,
    )
    calls = []
    namespace.update(
        MegaMlaContinuousWorkspace=MegaMlaContinuousWorkspace,
        AttentionSequenceConfig=AttentionSequenceConfig,
        MegaMlaContinuousProgram=lambda *args, **kw: SimpleNamespace(run=(args, kw)),
        _continuous_compile_contract=lambda descriptors, cfg, dynamic: (cfg, descriptors),
        _compile_continuous_program=lambda entry, specs, *, superkernel: calls.append(
            (entry, specs, superkernel)
        ),
        dsl=SimpleNamespace(
            dtypes=SimpleNamespace(
                **{
                    name: name
                    for name in (
                        "float8_e4m3fn",
                        "float8_e8m0",
                        "bfloat16",
                        "uint8",
                        "float32",
                        "int32",
                    )
                }
            ),
        ),
    )
    namespace["_compile_continuous_native_profile"](p)
    (args, kwargs), specs, enabled = calls[0]
    assert enabled is superkernel
    assert len(specs) == 34 and args[:2] == (16, 8)
    assert kwargs["dynamic_t"] and kwargs["sequence_config"].batches == 1
    assert kwargs["static_tiling"]
    assert specs[1][0] == ((16, 80, 2) if quantized else (16, 5120))
    assert specs[7][0] == (33, 128, 544)
    assert specs[7][2] == (128 * 544, 544, 1)
    assert specs[12][3] == ("nz" if first_nz else "nd")
    assert specs[14][3] == ("nz" if second_nz else "nd")
    assert specs[27][0] == (16, 5120)
    assert specs[28][0][0] * 4 == args[5].nbytes == specs[33][0][0]


@pytest.mark.npu
@pytest.mark.parametrize(
    "heads,tokens",
    [
        (8, 2),
        (64, 16),
        (64, 96),
        (64, 128),
        (64, 160),
    ],
)
def test_continuous_dynamic_t_device(heads, tokens, monkeypatch):
    test_continuous_kv_epilogue_and_reuse(
        tokens,
        128,
        512,
        28,
        True,
        True,
        "physical",
        heads,
        monkeypatch,
        dynamic_t=True,
    )


@pytest.mark.npu
def test_continuous_installed_native_dynamic_t(monkeypatch, tmp_path, geometries=None):
    """One bounded-T Native schedule spans dynamic B/K/page/pitch without a backend fallback."""
    import importlib
    import _samples_path

    _dsl()
    pytest.importorskip("torch_npu")
    override = os.environ.get("MEGA_MLA_NATIVE_DIRECTORY")
    original_load = _samples_path.load_sample
    if override:
        from cannbotdsl.aot import register_directory

        package = original_load("attention/mega_mla/impl/mega_mla_continuous.py")
        register_directory(override)
    else:
        package = pytest.importorskip("ops.mega_mla_continuous")
        native = Path(package.__file__).parent / "_native"
        if not native.is_dir():
            pytest.skip(
                "Install a Native mega_mla wheel or set MEGA_MLA_NATIVE_DIRECTORY"
            )

        def load_installed(path):
            if path.startswith("attention/mega_mla/"):
                module = Path(path).relative_to("attention").with_suffix("")
                return importlib.import_module("ops." + ".".join(module.parts))
            return original_load(path)

        monkeypatch.setattr(_samples_path, "load_sample", load_installed)
    monkeypatch.setenv("CANNBOTDSL_NATIVE_BINARY_MODE", "off")
    datasets = []
    cases = (
        geometries
        if geometries is not None
        else (
            (16, 1, 128, 512, 0, 28),
            (16, 2, 64, 257, 96, 28),
            (16, 4, 256, 1024, 224, 28),
            (16, 8, 128, 512, 0, 28),
        )
    )
    for tokens, batches, page_size, cmp_slots, padding, grid in cases:
        print(
            "NATIVE_CONTINUOUS_REFERENCE",
            tokens,
            batches,
            page_size,
            cmp_slots,
            padding,
            grid,
            flush=True,
        )
        captured = {}
        original_run = package.MegaMlaContinuousOp.run

        def record(self, *args, **options):
            out = original_run(self, *args, **options)
            captured.update(
                args=args, options=options, expected=out.detach().cpu().clone()
            )
            return out

        # The existing precision test snapshots MLA into retired QB. Compile
        # that diagnostic only while preparing the independent expected output.
        with monkeypatch.context() as fixture_patch:
            fixture_patch.setattr(package.MegaMlaContinuousOp, "run", record)
            test_continuous_kv_epilogue_and_reuse(
                tokens,
                128,
                cmp_slots,
                grid,
                True,
                True,
                f"shared_window_b{batches}_s{tokens // batches}",
                8,
                fixture_patch,
                dynamic_t=True,
                page_size=page_size,
                window_page_padding=padding,
            )
        captured["window"] = captured["args"][7].cpu().clone()
        captured["grid"] = grid
        datasets.append(captured)

    report = tmp_path / "native-report.json"
    monkeypatch.setenv("CANNBOTDSL_NATIVE_BINARY_MODE", "require")
    monkeypatch.setenv("CANNBOTDSL_NATIVE_BINARY_REPORT", str(report))
    monkeypatch.setenv("CANNBOTDSL_CACHE_DIR", str(tmp_path / "cold-cache"))
    op = package.MegaMlaContinuousOp(grid=28)
    pressure = BenchmarkCachePressure(256)
    handles = {}
    try:
        for case in datasets:
            op.grid = case["grid"]
            print(
                "NATIVE_CONTINUOUS_REQUIRE", tuple(case["args"][0].shape), op.grid, flush=True
            )
            options = dict(case["options"], dynamic_t=True)
            for _ in range(3):
                options["workspace"].fill_(255)
                options["out"].fill_(float("nan"))
                pressure.apply()
                out = op.run(*case["args"], **options)
                torch.npu.synchronize()
                torch.testing.assert_close(
                    out.cpu().view(torch.int16),
                    case["expected"].view(torch.int16),
                    rtol=0,
                    atol=0,
                )
                assert torch.equal(case["args"][7].cpu(), case["window"])
                for value in (options["workspace"], out.view(torch.uint8)):
                    raw = value.as_strided(
                        (value.untyped_storage().nbytes(),), (1,), 0
                    ).cpu()
                    assert bool((raw[:512] == 0xA5).all())
                    assert bool((raw[-512:] == 0xA5).all())
            from mega_mla.impl.mega_mla_continuous import _continuous_compile_geometry

            geometry = _continuous_compile_geometry(case["args"][0].shape[0], op.grid, True)
            if geometry not in handles:
                unseen = [
                    value
                    for value in op._compiled.values()
                    if all(value is not previous for previous in handles.values())
                ]
                assert len(unseen) == 1
                handles[geometry] = unseen[0]
            assert len(op._compiled) == len(handles)
            assert any(value is handles[geometry] for value in op._compiled.values())
        data = json.loads(report.read_text())
        assert data["counts"]["installed_hit"] >= 1
        assert not data["counts"].get("installed_miss", 0)
        assert not data["counts"].get("backend_compile", 0)
        assert not data["counts"].get("backend_pipeline", 0)
        assert any(event["event"] == "installed_hit" for event in data["events"])
    finally:
        op.clear_caches()


@pytest.mark.npu
def test_original_installed_native_dynamic_geometry(monkeypatch, tmp_path):
    """One original-MLA Native handle covers different Query/cache geometries."""
    native = os.environ.get("MEGA_MLA_NATIVE_DIRECTORY")
    if not native:
        pytest.skip("Set MEGA_MLA_NATIVE_DIRECTORY to a published candidate directory")
    _dsl()
    from cannbotdsl.aot import register_directory
    from mega_mla.mega_mla import MegaMlaOp

    register_directory(native)
    report = tmp_path / "native-original-report.json"
    monkeypatch.setenv("CANNBOTDSL_NATIVE_BINARY_MODE", "require")
    monkeypatch.setenv("CANNBOTDSL_NATIVE_BINARY_REPORT", str(report))
    monkeypatch.setenv("CANNBOTDSL_CACHE_DIR", str(tmp_path / "cold-cache"))
    op = MegaMlaOp(grid=28, heads=8, cmp_decode_strategy="indexed")
    handle = None
    for t, k, pages, page_size, padding, grid in (
        (6, 640, 42, 128, 0, 28),
        (32, 2176, 84, 64, 96, 7),
        (160, 640, 42, 256, 224, 32),
    ):
        op.grid = grid
        _exercise_attention(
            8,
            t,
            False,
            monkeypatch,
            cmp_pages=pages,
            k_attn=k,
            cmp_strategy="indexed",
            reuse_op=op,
            win_pages=4,
            compressed_page_size=page_size,
            compressed_page_padding=padding,
            grid=grid,
        )
        assert len(op._compiled_launches) == 1
        current = next(iter(op._compiled_launches.values()))
        if handle is None:
            handle = current
        assert current is handle
    counts = json.loads(report.read_text())["counts"]
    assert counts["installed_hit"] >= 1
    assert not any(
        counts.get(k, 0)
        for k in ("installed_miss", "backend_compile", "backend_pipeline")
    )


def test_mega_mla_profile_override(monkeypatch, tmp_path):
    namespace = _mega_mla_native_namespace(monkeypatch)
    path = tmp_path / "profiles.json"
    path.write_text(
        json.dumps(
            {
                "mega_mla": [
                    {
                        "grid": 7,
                        "compressed_page_size": 64,
                        "window_page_stride": 69696,
                        "compressed_page_stride": 20576,
                    },
                    {
                        "grid": 7,
                        "compressed_page_size": 64,
                        "window_page_stride": 69696,
                        "compressed_page_stride": 20576,
                    },
                ]
            }
        )
    )
    monkeypatch.setenv("CANNBOTDSL_DS41_PROFILES", str(path))
    profiles = namespace["_native_profiles"]()
    assert len(profiles) == 1
    assert profiles[0]["grid"] == 7 and profiles[0]["compressed_page_size"] == 64
    assert profiles[0]["cmp_decode_strategy"] == "predecode"
    path.write_text(json.dumps({"qli": []}))
    assert len(namespace["_native_profiles"]()) == 48


@pytest.mark.parametrize(
    "entry",
    [
        {"unknown": 1},
        {"grid": True},
        {"grid": 0},
        {"batches": -1},
        {"k": 704},
        {"window_page_stride": 1},
        {"heads": 32},
    ],
)
def test_mega_mla_reject_invalid_export_profiles(monkeypatch, tmp_path, entry):
    namespace = _mega_mla_native_namespace(monkeypatch)
    path = tmp_path / "profiles.json"
    path.write_text(json.dumps({"mega_mla": [entry]}))
    monkeypatch.setenv("CANNBOTDSL_DS41_PROFILES", str(path))
    with pytest.raises(ValueError):
        namespace["_native_profiles"]()


@pytest.mark.parametrize("batches,mode", [(0, "none"), (2, "none"), (2, "reuse")])
@pytest.mark.parametrize("strategy", ["indexed", "predecode"])
def test_mega_mla_export_tensor_contract(monkeypatch, tmp_path, batches, mode, strategy):
    from types import SimpleNamespace

    namespace = _mega_mla_native_namespace(monkeypatch)
    from mega_mla.impl.attention_workspace import AttentionWorkspaceLayout
    from mega_mla.impl.attention_sequence_inputs import AttentionSequenceConfig

    path = tmp_path / "profiles.json"
    path.write_text(
        json.dumps(
            {
                "mega_mla": [
                    dict(
                        batches=batches,
                        query_metadata_mode=mode,
                        dynamic_shapes=False,
                        tokens=8,
                        cmp_decode_strategy=strategy,
                        compressed_page_size=64,
                        window_page_stride=69696,
                        compressed_page_stride=20576,
                    )
                ]
            }
        )
    )
    monkeypatch.setenv("CANNBOTDSL_DS41_PROFILES", str(path))

    class Owner:
        gather_batch = 32

        def __init__(self, *args, **kwargs):
            self.args, self.options = args, kwargs

        def _launch_mega_mla(self):
            pass

        def _launch_mega_mla_with_seqlens(self):
            pass

        def _launch_mega_mla_with_metadata(self):
            pass

    dt = SimpleNamespace(
        **{
            name: name
            for name in (
                "bfloat16",
                "float32",
                "float8_e4m3fn",
                "float8_e8m0",
                "uint8",
                "int32",
            )
        }
    )
    namespace.update(
        MegaMlaOp=Owner,
        MegaMlaKernel=lambda *a, **kw: SimpleNamespace(args=a, options=kw),
        AttentionWorkspaceLayout=AttentionWorkspaceLayout,
        AttentionSequenceConfig=AttentionSequenceConfig,
        AttentionSequenceFilter=lambda *a, **kw: SimpleNamespace(args=a, options=kw),
        dsl=SimpleNamespace(
            dtypes=dt,
            TensorSpec=lambda shape, dtype, **kw: SimpleNamespace(
                shape=shape, dtype=dtype, **kw
            ),
            compile=lambda entry, *specs: SimpleNamespace(entry=entry, specs=specs),
        ),
    )
    provider = namespace["_compile_native_profile"](namespace["_native_profiles"]()[0])
    specs, owner = provider.specs, provider.entry.__self__
    assert len(specs) == (32 if mode == "reuse" else 31 if batches else 27)
    assert specs[9].shape == (4, 128, 1, 544) and specs[9].stride == (
        69696,
        544,
        544,
        1,
    )
    assert specs[10].shape == (42, 64, 1, 320) and specs[10].stride == (
        20576,
        320,
        320,
        1,
    )
    assert [i for i, spec in enumerate(specs) if spec.storage_format == "nz"] == [
        3,
        4,
        5,
    ]
    assert specs[21].shape == (8, 16, 512)
    layout = owner.kernel.options["workspace_layout"]
    assert specs[22].shape == (layout.nbytes // 4,)
    assert owner.kernel.options["cmp_decode_strategy"] == strategy
    assert owner.kernel.options["gather_batch"] == 32
    if batches:
        assert specs[17].shape == (2, 4) and specs[18].shape == (2, 42)
        assert owner.kernel.sequence_filter.options["compressed_page_size"] == 64
        if mode == "reuse":
            assert provider.entry.__name__ == "_launch_mega_mla_with_metadata"
            assert [s.shape for s in specs[27:]] == [(8, 128), (8, 128), (2,), (2,), (8, 8)]
        else:
            assert provider.entry.__name__ == "_launch_mega_mla_with_seqlens"
            assert [s.shape for s in specs[27:]] == [(3,), (2,), (2,), (2,)]
    else:
        assert provider.entry.__name__ == "_launch_mega_mla"
        assert specs[17].shape == (8, 128) and specs[18].shape == (8, 512)


@pytest.mark.ascendc_toolchain
def test_native_wheel_contains_mega_sources_and_resources(tmp_path, monkeypatch):
    """Build a real wheel while substituting only the device compiler."""
    import zipfile
    import cannbotdsl.aot as aot

    builder = _mega_native_builder()
    operators, _ = builder.load_catalog()
    selected = ["mega_mla", "mega_full_index"]

    def staged_rel(operator, name):
        paths = [Path(n) for n in operators[operator]]
        root = Path(os.path.commonpath([p.parent for p in paths]))
        path = Path(name)
        return (
            path.relative_to(root.parent).as_posix()
            if root / "__init__.py" in paths
            else path.name
        )

    source_files = {
        staged_rel(operator, name): (builder.OPS_ROOT / name).resolve()
        for operator in selected
        for name in operators[operator]
    }
    # Avoid leaking main()'s process-wide environment into other tests.
    monkeypatch.setattr(
        builder,
        "configure_intermediate_environment",
        lambda work, stage: nullcontext(),
    )
    monkeypatch.setattr(sys, "path", list(sys.path))

    def compile_native(**kwargs):
        assert kwargs["operators"] == selected
        assert kwargs["target"] == "dav-3510"
        for name, source in source_files.items():
            assert (kwargs["collectors"] / name).read_bytes() == source.read_bytes()
        output = kwargs["output"]
        for operator in selected:
            variant = output / "operators" / operator / "variants" / "key"
            variant.mkdir(parents=True)
            (variant / "kernel.so").write_bytes(b"test binary")
        (output / "manifest.json").write_text("{}")
        return output

    monkeypatch.setattr(aot, "build", compile_native)
    assert (
        builder.main(
            [
                "--ops",
                ",".join(selected),
                "-j",
                "1",
                "--output-dir",
                str(tmp_path / "out"),
                "--work-dir",
                str(tmp_path / "work"),
            ]
        )
        == 0
    )
    (wheel,) = (tmp_path / "out").glob("*.whl")
    with zipfile.ZipFile(wheel) as archive:
        for name, source in source_files.items():
            assert archive.read("ops/" + name) == source.read_bytes()
        assert "ops/mega_mla_continuous.py" in archive.namelist()
        for operator in selected:
            assert (
                archive.read(f"ops/_native/operators/{operator}/variants/key/kernel.so")
                == b"test binary"
            )
        assert archive.read("ops/_native/manifest.json") == b"{}"
        assert b"from cannbotdsl.aot import register_directory" in archive.read(
            "ops/__init__.py"
        )
        (metadata,) = (
            name for name in archive.namelist() if name.endswith(".dist-info/METADATA")
        )
        assert "Requires-Dist: opkit" not in archive.read(metadata).decode()
        assert "Requires-Dist: cannbot-dsl>=0.8.5" in archive.read(metadata).decode()


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    commands = {
        "benchmark": benchmark_attention,
        "benchmark-paged": benchmark_paged_attention,
        "analyze-profile": analyze_profile,
    }
    if argv and argv[0] in commands:
        previous = torch.get_num_threads()
        try:
            return commands[argv[0]](argv[1:])
        finally:
            if torch.get_num_threads() != previous:
                torch.set_num_threads(previous)
    if argv[:1] in (["-h"], ["--help"]):
        print(
            "Usage: test_mega_mla.py [test|benchmark|benchmark-paged|analyze-profile] [arguments]"
        )
        print(
            "test: pytest options; benchmark/benchmark-paged/analyze-profile: use --help"
        )
        return 0
    if argv[:1] == ["test"]:
        argv.pop(0)
    return pytest.main([str(Path(__file__).resolve()), *argv])


@pytest.mark.parametrize("heads,tokens", [(8, 6), (16, 32), (64, 96), (64, 128)])
def test_mainline_mla_copy_mode_refreshes_compiled_cache(
    business, monkeypatch, heads, tokens
):
    """Changing deterministic level must select an ordered specialization."""

    _set_heads(*business, heads)
    inputs = business[1]
    inputs.update(
        hidden_states=torch.empty(tokens, 5120, dtype=torch.bfloat16),
        indices_in_kvcache=torch.zeros(tokens, 128, dtype=torch.int32),
        extra_indices_in_kvcache=torch.zeros(tokens, 512, dtype=torch.int32),
        rope_cos=torch.empty(tokens, 32),
        rope_sin=torch.empty(tokens, 32),
        window_cache_slots=torch.full((tokens,), -1, dtype=torch.int32),
    )
    level, kernels, programs = [0], [], []
    monkeypatch.setitem(
        sys.modules,
        "torch_npu",
        SimpleNamespace(npu=SimpleNamespace(_get_deterministic_level=lambda: level[0])),
    )

    class Kernel:
        def __init__(self, *args, **kwargs):
            self.ordered = kwargs["mla_batch_consistency"]
            kernels.append(self)

    class Program:
        def __init__(self):
            self.calls = 0

        def __call__(self, *args):
            self.calls += 1

    def compile_program(*args):
        program = Program()
        programs.append(program)
        return program

    # Compile-cache behavior is host-only: execute the actual host methods,
    # replacing the device compiler and decorated launch entries.
    tree = ast.parse((ROOT / "mega_mla.py").read_text(encoding="utf-8"))
    source_class = next(
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "MegaMlaOp"
    )
    source_class.body = [
        n
        for n in source_class.body
        if isinstance(n, ast.FunctionDef) and n.name in ("__init__", "_compile_and_run")
    ]
    policy = next(
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "_mla_batch_consistency_enabled"
    )
    dtype_names = (
        "float32",
        "bfloat16",
        "int8",
        "uint8",
        "uint64",
        "uint32",
        "int32",
        "float8_e4m3fn",
        "float8_e8m0",
    )
    namespace = dict(
        validate_query_heads=validate_query_heads,
        validate_attention_geometry=public.validate_attention_geometry,
        choose_compressed_cache_decode_strategy=choose_compressed_cache_decode_strategy,
        COMPRESSED_DECODE_STRATEGIES=COMPRESSED_DECODE_STRATEGIES,
        MegaMlaKernel=Kernel,
        dtypes=SimpleNamespace(**{name: name for name in dtype_names}),
        _dsl=SimpleNamespace(
            compile=compile_program, TensorSpec=lambda *a, **kw: (a, kw)
        ),
    )
    exec(
        compile(
            ast.fix_missing_locations(
                ast.Module(body=[policy, source_class], type_ignores=[])
            ),
            "copy_mode_host_cache",
            "exec",
        ),
        namespace,
    )
    implementation = SimpleNamespace(MegaMlaOp=namespace["MegaMlaOp"])
    for name in (
        "_launch_mega_mla",
        "_launch_mega_mla_with_metadata",
        "_launch_mega_mla_with_seqlens",
    ):
        setattr(implementation.MegaMlaOp, name, lambda *_: None)
    op = implementation.MegaMlaOp(
        640,
        128,
        128,
        28,
        tokens=tokens,
        heads=heads,
        cmp_decode_strategy="indexed",
        dynamic_shapes=False,
    )
    launch_args, _ = public.prepare_attention_arguments(op, **inputs)
    op._compile_and_run(*launch_args)
    op._compile_and_run(*launch_args)
    assert len(programs) == 1 and not kernels[0].ordered
    level[0] = 3
    op._compile_and_run(*launch_args)
    assert len(programs) == 2 and kernels[1].ordered
    level[0] = 0
    op._compile_and_run(*launch_args)
    assert len(programs) == 2
    assert [program.calls for program in programs] == [3, 1]


@pytest.mark.npu
@pytest.mark.parametrize("tokens", [1, 8, 128])
@pytest.mark.parametrize("kw,kc", [(128, 512), (64, 192), (256, 1920)])
def test_cache_byte_offset_plan_tails_and_reuse(tokens, kw, kc):
    """Empty owners, 3/4-query tails, both AIV halves and in-place index changes."""
    dsl = _dsl()
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU unavailable")
    torch.npu.set_device(0)
    torch.manual_seed(7193)
    wi = torch.randint(0, 8192, (tokens, kw), dtype=torch.int32)
    ci = torch.randint(0, 86016, (tokens, kc), dtype=torch.int32)
    for indices, record_bytes in ((wi, 544), (ci, 320)):
        indices[:, :8] = torch.tensor(
            [-2147483648, -7, -1, 0, 127, 128, 129, 2147483647 // record_bytes],
            dtype=torch.int32,
        )
    values = [
        wi.npu(),
        ci.npu(),
        torch.empty((tokens, kw + kc), dtype=torch.int32, device="npu"),
    ]
    specs = [dsl.TensorSpec(tuple(v.shape), dsl.dtypes.int32) for v in values]
    program = dsl.compile(_device_probes().CacheByteOffsetPlanProbe().run, *specs)
    pressure = BenchmarkCachePressure()
    ptrs = [v.data_ptr() for v in values]
    first = None
    try:
        for repeat in range(3):
            inputs = (wi, ci) if repeat != 1 else (wi.roll(17, 1), ci.roll(31, 1))
            for device, cpu in zip(values, inputs):
                device.copy_(cpu.npu())
            values[-1].fill_(-12345)
            pressure.apply()
            program(*values)
            torch.npu.synchronize()
            expected = torch.cat(
                [
                    torch.where(x >= 0, x.to(torch.int64) * b, -1).to(torch.int32)
                    for x, b in zip(inputs, (544, 320))
                ],
                dim=1,
            )
            actual = values[-1].cpu()
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            assert ptrs == [v.data_ptr() for v in values]
            if repeat == 0:
                first = actual.clone()
            elif repeat == 2:
                assert torch.equal(actual, first)
    finally:
        program.close()


@pytest.mark.npu
@pytest.mark.parametrize("heads", [8])
@pytest.mark.parametrize("tokens", [128])
@pytest.mark.parametrize("grid", [28, 32])
def test_online_attention_multiple_query_owners(heads, tokens, grid):
    """Cross the score-channel credit boundary with nonzero KV and repeated launches."""
    dsl = _dsl()
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU unavailable")
    torch.npu.set_device(0)
    grid = _device_test_grid(grid)
    torch.manual_seed(7261)
    q = (torch.randn(tokens, heads, 512) * 0.04).bfloat16()
    win = quantize_fp8(torch.randn(2, 128, 1, 512))
    cmp = quantize_fp4(torch.randn(4, 128, 1, 512))
    wi = torch.randint(256, (tokens, 128), dtype=torch.int32)
    ci = torch.randint(512, (tokens, 512), dtype=torch.int32)
    wi[:, ::7], ci[:, ::11] = -1, -1
    wi[0], ci[0] = -1, -1
    sink = torch.randn(1, heads)
    values = [v.npu() for v in (q, win, cmp, wi, ci, sink)]
    values += [
        torch.empty(tokens, heads, 512, dtype=torch.bfloat16, device="npu"),
        torch.empty(tokens, 1, heads, 512, device="npu"),
        torch.empty(tokens, 1, heads, 8, device="npu"),
        torch.zeros(1, 512, dtype=torch.bfloat16, device="npu"),
    ]
    dtype = {
        torch.bfloat16: dsl.dtypes.bfloat16,
        torch.float32: dsl.dtypes.float32,
        torch.int32: dsl.dtypes.int32,
        torch.uint8: dsl.dtypes.uint8,
    }
    specs = [dsl.TensorSpec(tuple(v.shape), dtype[v.dtype]) for v in values]
    program = dsl.compile(_device_probes().OnlineAttentionProbe(grid).run, *specs)
    wd, cd = dequantize_fp8(win).reshape(-1, 512), dequantize_fp4(cmp).reshape(-1, 512)
    pressure = BenchmarkCachePressure()
    first = None
    try:
        for repeat in range(3):
            widx = wi if repeat != 1 else torch.where(wi >= 0, (wi + 17) % 256, wi)
            values[3].copy_(widx.npu())
            for v in values[6:9]:
                v.fill_(float("nan"))
            gathered = torch.cat(
                (wd[widx.clamp_min(0).long()], cd[ci.clamp_min(0).long()]), 1
            )
            invalid = torch.cat((widx < 0, ci < 0), 1)
            gathered[invalid] = 0
            expected = _attention_reference(q, gathered, invalid, sink)
            pressure.apply()
            program(*values)
            torch.npu.synchronize()
            actual = values[6].cpu()
            torch.testing.assert_close(actual, expected, rtol=0.01, atol=0.002)
            assert (
                torch.isfinite(values[7]).all()
                and torch.isfinite(values[8][..., :2]).all()
            )
            if repeat == 0:
                first = actual.clone()
            elif repeat == 2:
                assert torch.equal(first, actual)
    finally:
        program.close()


@pytest.mark.parametrize("chunks", [1, 2, 3, 4, 7, 8])
def test_continuous_quant_interleave_bounds(monkeypatch, chunks):
    """Model full-width UB transfers, including a final half-full register pair."""
    _dsl()
    from mega_mla.impl import mla_output_projection as projection, mx_quantization as mx

    def allocate(location, shape, dtype):
        return torch.empty(math.prod(shape), dtype=torch.uint8)

    monkeypatch.setattr(projection, "_buffer", allocate)
    monkeypatch.setattr(projection, "_ring_buffer", lambda *a, **kw: None)
    # Limit scratch to force a three-chunk tile for the odd-capacity case.
    if chunks == 3:
        tile = projection.QuantTile(48, 64, reserved_ub=projection.UB_BYTES - 11000)
        assert tile.count == 768
    else:
        tile = projection.QuantTile(16, 256)
    data = torch.randint(
        256, (chunks * 256,), dtype=torch.uint8, generator=torch.Generator().manual_seed(42)
    )
    tile.qz[:data.numel() // 2] = data[::2]
    tile.qo[:data.numel() // 2] = data[1::2]
    stores = []

    def load(source, offset):
        return source.narrow(0, offset, 256)

    def store(output, offset, even, odd, *, width):
        assert width == "b8"
        stores.append(offset)
        output.narrow(0, offset, 512).view(-1, 2).copy_(torch.stack((even, odd), 1))

    monkeypatch.setattr(mx, "reg", SimpleNamespace(vload=load, vstore_interleave=store))
    monkeypatch.setattr(mx, "dsl_range", range)
    buffers = mx.QuantBuffers(tile.bf, tile.q, tile.s, tile.recip, tile.qz, tile.qo)
    mx._quant_interleave.__wrapped__(buffers, chunks)
    assert stores == list(range(0, data.numel(), 512))
    assert torch.equal(tile.q[:data.numel()], data)


@pytest.mark.parametrize("grid", [7, 24, 32])
@pytest.mark.parametrize("ng", [1, 2, 8])
@pytest.mark.parametrize("t", [6, 64, 128])
def test_quantized_projection_resources(grid, ng, t, monkeypatch):
    """Every selected plan respects MX/Fixpipe alignment and live buffer limits."""
    _dsl()
    import mega_mla.impl.mla_output_projection as projection

    tiles = projection.ProjectionTiles(*projection.tiling_for_cores(grid, t=t, ng=ng))
    stage = projection.MlaOutputProjection(
        projection.ProjectionShape(t, ng, True, True),
        (t + 15) // 16 * 16,
        grid,
        tiles,
    )
    assert tiles.first_n % 64 == 0 and tiles.second_n % 32 == 0
    assert stage.pipeline_depth in (2, 3, 4)
    k_l1 = projection.BASE_K * stage.step_k
    monkeypatch.setattr(projection, "make_mx_channels", lambda specs: specs)
    channels = stage._owned_channels()
    padded_n = (stage.reuse_n + 63) // 64 * 64
    assert channels["b"][2][0] >= padded_n * k_l1
    l1_bytes = sum(
        math.prod(shape) * depth
        for loc, _, shape, depth, _ in channels.values()
        if loc == projection.MemLoc.L1
    )
    assert l1_bytes <= projection.L1_BYTES
    assert stage.base_m * projection.BASE_K * stage.l0a_depth <= projection.L0A_BYTES
    assert stage.reuse_n * projection.BASE_K * stage.l0b_depth <= projection.L0B_BYTES
    assert (
        stage.base_m * stage.reuse_n * 4 * min(stage.depth1, stage.depth2)
        <= projection.L0C_BYTES
    )


@pytest.mark.parametrize(
    "grid,second_n,expected",
    [
        (28, 192, False),  # The last four blocks each store only 128 columns.
        (7, 256, False),   # Evenly sized tiles can be split between blocks.
        (32, 160, True),   # Each block owns one complete tile.
        (7, 64, True),     # Each partition unit is a complete tile.
    ],
)
def test_projection_mm2_unit_flag(grid, second_n, expected):
    """Only release L0C through UnitFlag when Fixpipe covers every computed column."""
    _dsl()
    import mega_mla.impl.mla_output_projection as projection

    stage = projection.MlaOutputProjection(
        projection.ProjectionShape(16, 1, True, True),
        16,
        grid,
        projection.ProjectionTiles(16, 256, second_n),
    )
    assert stage.mm2_use_unit_flag is expected


def test_projection_avoids_idle_cores_at_t96():
    """The 28-core MM2 tail fills the quota; the balanced 32-core plan is retained."""
    _dsl()
    import mega_mla.impl.mla_output_projection as projection

    rows, n1, n2 = projection.tiling_for_cores(28, t=96, ng=8)
    assert (rows, n1, n2) == (96, 128, 192)
    stage = projection.MlaOutputProjection(
        projection.ProjectionShape(96, 8, True, True),
        96,
        28,
        projection.ProjectionTiles(rows, n1, n2),
    )
    assert stage.balanced_n and stage.mm2_unit == 64
    assert 5120 // stage.mm2_unit >= 28
    assert projection.tiling_for_cores(32, t=96, ng=8) == (96, 256, 160)


if __name__ == "__main__":
    raise SystemExit(main())
