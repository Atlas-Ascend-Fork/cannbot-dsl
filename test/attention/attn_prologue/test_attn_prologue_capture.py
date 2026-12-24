# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""First-call Native capture, graph isolation and input refresh regressions."""

import dataclasses
import fcntl
from bisect import bisect_left
from importlib import import_module
import inspect
import json
import os
from pathlib import Path

import pytest
import torch

from test_attn_prologue import (
    Case,
    FP64Shadow,
    SharedWeights,
    device_input,
    make_case_inputs,
    quantize_mxfp8,
    validate_outputs,
)


def _operator():
    pytest.importorskip("torch_npu")
    return import_module("samples.attention.attn_prologue.attn_prologue")


def test_prepared_operand_keyword_abi():
    parameters = inspect.signature(_operator().prepare_attn_prologue).parameters
    assert parameters["qb_operand"].kind == inspect.Parameter.KEYWORD_ONLY
    assert parameters["qb_operand"].default is None
    assert parameters["norm_eps"].default == 1e-6


def test_fake_shapes_and_cache_mutation():
    op = _operator()
    tensors = {
        "x": torch.empty((6, 5120), device="meta", dtype=torch.bfloat16),
        "wqa": torch.empty((1280, 5120), device="meta"),
        "wqb": torch.empty((8192, 1280), device="meta"),
        "wkv": torch.empty((512, 5120), device="meta"),
    }
    other = torch.empty((), device="meta")
    e8m0 = torch.empty((), dtype=torch.float8_e8m0fnu, device="meta")
    tensors.update(
        descale_x=None,
        descale_wqa=e8m0,
        descale_wqb=e8m0,
        descale_wkv=e8m0,
        norm_weight_qr=other,
        norm_weight_kv=other,
        rope_sin=other,
        rope_cos=other,
        cache_index=other,
        kv_cache=other,
    )
    q, qr, qr_fp8, scales = op.attn_prologue(**tensors)
    assert qr_fp8.shape == (6, 1280) and qr_fp8.dtype == torch.int8
    assert qr_fp8.stride() == (1280, 1) and qr_fp8.is_meta
    assert (q.shape, qr.shape, scales.shape) == ((6, 16, 512), (6, 1280), (6, 20, 2))
    assert (q.dtype, qr.dtype, scales.dtype) == (
        torch.bfloat16,
        torch.bfloat16,
        torch.int8,
    )
    schema = torch.ops.cannbotdsl.attn_prologue.default._schema
    mutated = [
        arg.name
        for arg in schema.arguments
        if arg.alias_info and arg.alias_info.is_write
    ]
    assert mutated == ["kv_cache"]
    for name in ("descale_x", "descale_wqa", "descale_wqb", "descale_wkv"):
        with pytest.raises(TypeError, match=name):
            op.attn_prologue(**(tensors | {name: e8m0.view(torch.uint8)}))


@pytest.fixture(scope="module")
def native_runtime(tmp_path_factory, request):
    op = _operator()
    if not torch.npu.is_available():
        pytest.skip("NPU unavailable")
    import cannbotdsl as cbd

    device = os.environ.get("ATTN_PROLOGUE_TEST_DEVICE", "npu:0")
    torch.npu.set_device(device)
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    directory = os.environ.get("ATTN_PROLOGUE_NATIVE_DIR")
    if directory is None:
        shared = tmp_path_factory.getbasetemp()
        if hasattr(request.config, "workerinput"):
            shared = shared.parent
        shared = shared / "attn_prologue_native"
        shared.mkdir(exist_ok=True)
        directory = shared / "artifacts"
        registered_op = torch.ops.cannbotdsl.attn_prologue.default
        # CI uses xdist load scheduling; publish this module's Native set once per session.
        with (shared / "build.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not (directory / "manifest.json").is_file():
                cbd.aot.build(
                    collectors=Path(op.__file__).parent,
                    target="dav-3510",
                    output=directory,
                    operators=["attn_prologue"],
                )
        assert torch.ops.cannbotdsl.attn_prologue.default is registered_op
    cbd.aot.register_directory(directory)
    op._compile_functional.cache_clear()
    report = tmp_path_factory.mktemp("attn_prologue_report") / "native.json"
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("CANNBOTDSL_NATIVE_BINARY_MODE", "require")
        patch.setenv("CANNBOTDSL_NATIVE_BINARY_REPORT", str(report))
        yield op, device, report
    counts = json.loads(report.read_text())["counts"]
    assert counts.get("installed_hit", 0) > 0, counts
    assert counts.get("installed_miss", 0) == 0, counts


def _step(op, weights, device, tokens, pages, *, bf16, seed):
    inputs = make_case_inputs(
        Case("decode", tokens, 1, heads=weights.profile[2]), weights, seed=seed
    )
    generator = torch.Generator().manual_seed(seed)
    inputs = dataclasses.replace(
        inputs,
        kv_cache=torch.randint(
            0, 256, (pages, 128, 1, 544), dtype=torch.uint8, generator=generator
        ),
        cache_index=torch.randperm(pages * 128, generator=generator)[:tokens],
    )
    x = None
    if bf16:
        x = torch.randn(tokens, 5120, dtype=torch.bfloat16, generator=generator)
        x[:, :32] = 0
        payload, scales, _ = quantize_mxfp8(x.float())
        inputs = dataclasses.replace(inputs, x=payload, descale_x=scales)
    values = dict(weights.device_fields(device, op.to_nz))
    for name in ("x", "descale_x", "rope_sin", "rope_cos", "cache_index", "kv_cache"):
        values[name] = device_input(name, getattr(inputs, name), device, op.to_nz)
    if bf16:
        values["x"], values["descale_x"] = x.to(device), None
    return inputs, values


def _check(inputs, weights, shadow, outputs, cache):
    stats = validate_outputs(inputs, weights, outputs, cache, shadow=shadow)
    assert stats.passed, stats.output()


@pytest.mark.npu
@pytest.mark.slow
@pytest.mark.parametrize("heads", (16, 64))
@pytest.mark.parametrize("bf16", (False, True), ids=("fp8", "bf16"))
def test_first_call_native_capture(native_runtime, heads, bf16):
    op, device, _ = native_runtime
    weights = SharedWeights(profile=(5120, 1280, heads, 512, 64))
    shadow = FP64Shadow(weights)
    packed = op.pack_attn_prologue_weights(
        weights.device_fields(device, op.to_nz)["wqb"]
    )
    captures = []
    for index, tokens in enumerate(
        (1, 6, 8, 12, 16, 17, 24, 32, 33, 48, 64, 80, 96, 192, 256)
    ):
        inputs, values = _step(
            op, weights, device, tokens, index + 2, bf16=bf16, seed=2026 + index
        )
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            outputs = op.attn_prologue(**values, packed_wqb=packed)
        graph.replay()
        torch.npu.synchronize()
        _check(inputs, weights, shadow, outputs, values["kv_cache"])
        captures.append((graph, inputs, values, outputs))
    # A graph captured before other token/cache capacities must retain its own buffers.
    graph, inputs, values, outputs = captures[0]
    graph.replay()
    torch.npu.synchronize()
    _check(inputs, weights, shadow, outputs, values["kv_cache"])
    replacement, updated = _step(op, weights, device, 1, 2, bf16=bf16, seed=9001)
    for name in ("x", "descale_x", "rope_sin", "rope_cos", "cache_index", "kv_cache"):
        if values[name] is not None:
            values[name].copy_(updated[name])
    graph.replay()
    torch.npu.synchronize()
    _check(replacement, weights, shadow, outputs, values["kv_cache"])


def _network_inputs(weights, device):
    fields = weights.fields
    return (
        *(
            fields[name]
            .T.contiguous()
            .view(torch.int8)
            .to(device)
            .view(torch.float8_e4m3fn)
            for name in ("wqa", "wkv", "wqb")
        ),
        *(
            fields[name].transpose(0, 1).contiguous().view(torch.uint8).to(device)
            for name in ("descale_wqa", "descale_wkv", "descale_wqb")
        ),
        fields["norm_weight_qr"].to(device),
        fields["norm_weight_kv"].to(device),
    )


def _network(op, weights, device):
    return op.NetworkAttnPrologue(*_network_inputs(weights, device), norm_eps=1e-6)


@pytest.mark.npu
def test_network_rejects_disabled_nz_before_packing():
    op = _operator()
    device = os.environ.get("ATTN_PROLOGUE_TEST_DEVICE", "npu:0")
    torch.npu.set_device(device)
    weights = SharedWeights(profile=(5120, 1280, 16, 512, 64))
    args = _network_inputs(weights, device)
    with pytest.raises(ValueError, match="weight_nz=False.*FRACTAL_NZ"):
        op.NetworkAttnPrologue(*args, weight_nz=False)


def test_eager_quantization_zero_group():
    op = _operator()
    x = torch.zeros((1, 64), dtype=torch.bfloat16)
    x[0, 32] = 448
    payload, scales = op._quantize_mxfp8_x(x)
    assert scales.view(torch.uint8).tolist() == [[[105, 127]]]
    assert torch.equal(payload.float(), x.float())


@pytest.mark.npu
def test_eager_fallback_when_l1_capacity_is_insufficient(monkeypatch):
    # The module's Native package covers L1 decode only. Compile the generic tiling on demand.
    monkeypatch.setenv("CANNBOTDSL_NATIVE_BINARY_MODE", "off")
    op = _operator()
    tiling = import_module("samples.attention.attn_prologue.impl.attn_prologue_tiling")
    check_capacity = tiling._check_capacity

    def limit_l1(candidate, l1_cap, *capacities):
        check_capacity(candidate, min(l1_cap, 384 * 1024), *capacities)

    monkeypatch.setattr(tiling, "_check_capacity", limit_l1)
    device = os.environ.get("ATTN_PROLOGUE_TEST_DEVICE", "npu:0")
    torch.npu.set_device(device)
    weights = SharedWeights(profile=(5120, 1280, 16, 512, 64))
    inputs, values = _step(op, weights, device, 6, 2, bf16=True, seed=60)
    values["packed_wqb"] = op.pack_attn_prologue_weights(values["wqb"])
    values["wqb"] = None
    plan = op._run(((6, 5120, 1280, 16, 512, 64), True, 16)).plan
    assert not plan.l1_reuse and plan.token_count == 6

    with monkeypatch.context() as capture:
        capture.setattr(torch.npu, "is_current_stream_capturing", lambda: True)
        with pytest.raises(ValueError, match="L1-reuse"):
            op.attn_prologue(**values)

    outputs = op.attn_prologue(**values)
    _check(inputs, weights, FP64Shadow(weights), outputs, values["kv_cache"])


@pytest.mark.npu
@pytest.mark.parametrize("serialization_metadata", (True, False))
def test_padded_nz_qb_packing(serialization_metadata, monkeypatch):
    op = _operator()
    if not serialization_metadata:
        monkeypatch.setattr(torch._utils, "get_tensor_metadata", lambda _: {})
    if not torch.npu.is_available():
        pytest.skip("NPU unavailable")
    device = os.environ.get("ATTN_PROLOGUE_TEST_DEVICE", "npu:0")
    torch.npu.set_device(device)
    generator = torch.Generator().manual_seed(97)
    for transposed in (False, True):
        rows, cols = (1280, 256) if transposed else (256, 1280)
        host = torch.randint(
            -128, 128, (rows + 5, cols + 9), generator=generator, dtype=torch.int8
        )
        nz = op.to_nz(host.to(device).view(torch.float8_e4m3fn))
        # Both physical tiling axes have padding. The view also has an offset and a non-dense stride.
        region = (slice(2, rows + 2), slice(3, cols + 3))
        view = nz[region]
        expected = op.pack_attn_prologue_weights(host[region], transposed=transposed)
        actual = op.pack_attn_prologue_weights(view, transposed=transposed)
        torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


@pytest.mark.npu
@pytest.mark.slow
@torch.inference_mode()
def test_network_qb_memory_budget(native_runtime):
    op, device, _ = native_runtime
    weights = SharedWeights(profile=(5120, 1280, 64, 512, 64))
    args = list(_network_inputs(weights, device))
    for index, name in enumerate(("wqa", "wkv", "wqb")):
        model_weight = weights.fields[name].T.contiguous().view(torch.int8)
        rows, cols = model_weight.shape
        padded = torch.nn.functional.pad(model_weight, (1, 2, 1, 2))
        nz = op.to_nz(padded.to(device).view(torch.float8_e4m3fn))
        args[index] = nz.narrow(0, 1, rows).narrow(1, 1, cols)
    torch.npu.synchronize(device)
    before = torch.npu.memory_allocated(device)
    net = op.NetworkAttnPrologue(*args, norm_eps=1e-6)
    torch.npu.synchronize(device)
    allocated = torch.npu.memory_allocated(device) - before
    # QA + KV + QB panel, each with one E8M0 scale byte per 32 FP8 values.
    expected = (5120 * (1280 + 512) + 32768 * 1280) * 33 // 32
    assert net.memory_bytes() == expected
    mib = 2**20
    # memory_allocated also includes backend allocator rounding for these storages.
    assert expected <= allocated < expected + mib

    inputs, values = _step(op, weights, device, 6, 3, bf16=False, seed=60)
    with pytest.raises(ValueError, match="shape"):
        op.prepare_attn_prologue(
            **(values | {"wqb": None}), qb_operand=net.packed_wqb[:1]
        )
    inputs_with_network_weights = values | net.projection_inputs()
    step = op.prepare_attn_prologue(
        inputs_with_network_weights["x"],
        **{
            name: value
            for name, value in inputs_with_network_weights.items()
            if name != "x"
        },
        qb_operand=net.packed_wqb,
    )
    assert step.plan.l1_reuse and step._prepared._operands["wqb"] is net.packed_wqb
    outputs = step.run()
    _check(inputs, weights, FP64Shadow(weights), outputs, values["kv_cache"])
    prepared = op.prepare_attn_prologue(
        **net.projection_inputs(),
        token_count=6,
        rope_width=64,
        qb_operand=net.packed_wqb,
    )
    step_inputs = {
        name: values[name]
        for name in (
            "x",
            "descale_x",
            "rope_sin",
            "rope_cos",
            "cache_index",
            "kv_cache",
        )
    }
    for actual, expected_output in zip(
        prepared.run(**step_inputs), outputs, strict=True
    ):
        torch.testing.assert_close(actual, expected_output, rtol=0, atol=0)


def _metadata(values):
    return {
        "cos_sin": {"win": (values["rope_cos"], values["rope_sin"])},
        "cache_slot_mapping": {"win_kv": values["cache_index"]},
    }


def _check_network_outputs(op, weights, device, packed_wqb, inputs, outputs):
    cache, qr, q = outputs
    reference_cache = inputs.kv_cache.to(device)
    refs = dict(weights.device_fields(device, op.to_nz))
    for name in ("x", "descale_x", "rope_sin", "rope_cos", "cache_index"):
        refs[name] = device_input(name, getattr(inputs, name), device, op.to_nz)
    expected_q, expected_qr, _, _ = op.attn_prologue(
        **refs, kv_cache=reference_cache, packed_wqb=packed_wqb
    )
    torch.testing.assert_close(q, expected_q, rtol=0, atol=0)
    torch.testing.assert_close(qr, expected_qr, rtol=0, atol=0)
    torch.testing.assert_close(cache, reference_cache, rtol=0, atol=0)


@pytest.mark.npu
@pytest.mark.slow
def test_network_wrapper_has_only_static_state(native_runtime):
    op, device, _ = native_runtime
    weights = SharedWeights(profile=(5120, 1280, 16, 512, 64))
    net = _network(op, weights, device)
    state = dict(vars(net))
    graphs = []
    for tokens, pages in ((6, 2), (8, 3)):
        inputs, values = _step(
            op, weights, device, tokens, pages, bf16=True, seed=tokens
        )
        metadata = _metadata(values)
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            outputs = net.compute_win_cache(values["x"], values["kv_cache"], metadata)
        graphs.append((graph, outputs, inputs, values))
        assert vars(net).keys() == state.keys()
        assert all(vars(net)[key] is value for key, value in state.items())
    for graph, outputs, inputs, values in reversed(graphs):
        graph.replay()
        torch.npu.synchronize()
        assert outputs[0].data_ptr() == values["kv_cache"].data_ptr()
        _check_network_outputs(op, weights, device, net.packed_wqb, inputs, outputs)


@pytest.mark.npu
@pytest.mark.slow
@torch.inference_mode()
def test_npugraph_ex_network_first_call_and_replay(native_runtime):
    op, device, _ = native_runtime
    weights = SharedWeights(profile=(5120, 1280, 16, 512, 64))
    net = _network(op, weights, device)
    compiled = torch.compile(
        net.compute_win_cache, backend="npugraph_ex", fullgraph=True, dynamic=False
    )
    for pages, tokens in enumerate((1, 6, 8, 12, 16, 24, 32), start=2):
        inputs, values = _step(
            op, weights, device, tokens, pages, bf16=True, seed=tokens
        )
        metadata = _metadata(values)
        op._compile_functional.cache_clear()
        outputs = compiled(values["x"], values["kv_cache"], metadata)
        assert outputs[0].data_ptr() == values["kv_cache"].data_ptr()
        _check_network_outputs(op, weights, device, net.packed_wqb, inputs, outputs)

        inputs, updated = _step(
            op, weights, device, tokens, pages, bf16=True, seed=tokens + 100
        )
        for name in ("x", "rope_cos", "rope_sin", "cache_index", "kv_cache"):
            values[name].copy_(updated[name])
        outputs = compiled(values["x"], values["kv_cache"], metadata)
        assert outputs[0].data_ptr() == values["kv_cache"].data_ptr()
        _check_network_outputs(op, weights, device, net.packed_wqb, inputs, outputs)


@pytest.mark.npu
@pytest.mark.slow
@torch.inference_mode()
def test_npugraph_ex_fp8_input_scale(native_runtime):
    op, device, _ = native_runtime
    weights = SharedWeights(profile=(5120, 1280, 64, 512, 64))
    inputs, values = _step(op, weights, device, 6, 3, bf16=False, seed=6)
    packed = op.pack_attn_prologue_weights(values["wqb"])
    op._compile_functional.cache_clear()
    compiled = torch.compile(
        op.attn_prologue,
        backend="npugraph_ex",
        fullgraph=True,
        dynamic=False,
        options={"clone_input": False},
    )
    outputs = compiled(**values, packed_wqb=packed)
    _check(inputs, weights, FP64Shadow(weights), outputs, values["kv_cache"])


def test_default_aot_covers_decode_and_cache_capacity(monkeypatch):
    from types import SimpleNamespace

    op = _operator()
    capacities = {"l1": 524288, "ub": 253952, "l0c": 262144, "l0b": 65536, "l0a": 65536}
    monkeypatch.setattr(
        op.cbd, "get_platform_info", lambda: SimpleNamespace(cube_core_num=32)
    )
    monkeypatch.setattr(op.cbd, "get_mem_size", capacities.__getitem__)
    requests, closed = [], []

    def collect(_, *specs):
        requests.append(specs)
        return SimpleNamespace(close=lambda: closed.append(specs))

    monkeypatch.setattr(op.cbd, "compile", collect)
    op.export_attn_prologue()
    assert len(requests) == len(closed) == 48
    functional = [specs for specs in requests if len(specs) == 27]
    assert len(functional) == 32
    for heads in (16, 64):
        for bf16 in (False, True):
            for tokens in (1, 6, 8, 12, 16, 24, 32, 48, 64, 80, 96, 192, 256):
                upper = op._TOKEN_RANGE_UPPERS[
                    bisect_left(op._TOKEN_RANGE_UPPERS, tokens)
                ]
                dtype = op.cbd.dtypes.bfloat16 if bf16 else op.cbd.dtypes.int8
                matches = [
                    specs
                    for specs in functional
                    if specs[14].shape[1] == heads * 512
                    and specs[22].shape[0].max == upper
                    and specs[22].dtype == dtype
                ]
                assert len(matches) == 1
                specs = matches[0]
                dim = specs[22].shape[0]
                assert dim.min <= tokens <= dim.max and dim.multiple_of == 1
                assert (
                    specs[12].shape[0]
                    == specs[24].shape[0]
                    == specs[25].shape[0]
                    == dim
                )
                cache_rows = specs[13].shape[0]
                assert cache_rows.min == 1 and cache_rows.max is None
    op._compile_functional.cache_clear()
    for heads in (16, 64):
        for upper in op._TOKEN_RANGE_UPPERS:
            binding = op._run(((upper, 5120, 1280, heads, 512, 64), True, upper))
            for bf16 in (False, True):
                op._compile_functional(binding, bf16)
    assert requests[48:] == functional
    op._compile_functional.cache_clear()


@pytest.mark.npu
@pytest.mark.slow
def test_native_capture_reuses_program_across_stream_quotas(native_runtime):
    op, device, _ = native_runtime
    weights = SharedWeights(profile=(5120, 1280, 16, 512, 64))
    shadow = FP64Shadow(weights)
    packed = op.pack_attn_prologue_weights(
        weights.device_fields(device, op.to_nz)["wqb"]
    )
    stream = torch.npu.Stream(device=device)
    cores = op.cbd.get_platform_info(stream=stream).cube_core_num
    if cores < 2:
        pytest.skip("requires two distinct stream quotas")
    op._compile_functional.cache_clear()
    captured = []
    with torch.npu.stream(stream):
        try:
            for quota in (cores, cores // 2):
                torch.npu.set_stream_limit(stream, cube_num=quota)
                inputs, values = _step(op, weights, device, 6, 3, bf16=True, seed=quota)
                graph = torch.npu.NPUGraph()
                with torch.npu.graph(graph):
                    outputs = op.attn_prologue(**values, packed_wqb=packed)
                graph.replay()
                torch.npu.synchronize(device)
                _check(inputs, weights, shadow, outputs, values["kv_cache"])
                captured.append((quota, graph, values, outputs, inputs))
            assert op._compile_functional.cache_info().misses == 1
            for quota, graph, values, outputs, inputs in reversed(captured):
                torch.npu.set_stream_limit(stream, cube_num=quota)
                graph.replay()
                torch.npu.synchronize(device)
                _check(inputs, weights, shadow, outputs, values["kv_cache"])
        finally:
            torch.npu.reset_stream_limit(stream)
