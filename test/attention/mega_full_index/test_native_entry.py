# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Normal public entry: Native matching, one launch per call and dynamic reuse."""

import ast
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def entry_double():
    source = (
        Path(__file__).resolve().parents[3]
        / "samples/attention/mega_full_index/mega_full_index.py"
    )
    tree = ast.parse(source.read_text(encoding="utf-8"))
    prepared = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "PreparedFusion"
    )
    prepared.body = [
        node
        for node in prepared.body
        if isinstance(node, ast.FunctionDef) and node.name == "run"
    ]
    prepared.decorator_list = []
    public = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "mega_full_index"
    )
    requests, launches = [], []
    state = SimpleNamespace(cores=32)

    def compile_program(config, mode, long_k):
        requests.append((config, mode, long_k))

        class Program:
            closed = False

            def __call__(self, *args):
                launches.append(args)

        return Program()

    namespace = dict(
        os=os,
        _COMPILED={},
        _compile_stages=compile_program,
        _current_core_count=lambda device: state.cores,
    )
    exec(
        compile(
            ast.Module(body=[prepared, public], type_ignores=[]), str(source), "exec"
        ),
        namespace,
    )

    def prepare(*args, **kwargs):
        obj = namespace["PreparedFusion"]()
        total = args[0]
        obj.qw_args = (SimpleNamespace(device="npu:0", shape=(total, 5120)),) + (
            None,
        ) * 13
        obj.k_args = (None,) * 10
        qli_args = [None] * 36
        qli_args[19], qli_args[22] = 32, state.capacity
        obj.qli_stage = SimpleNamespace(config=("same-contract",), args=tuple(qli_args))
        obj.args = (*obj.qw_args, *obj.k_args, *qli_args, None)
        obj.storage_mode = kwargs["storage_mode"]
        obj.fast_decode = True
        obj.outputs = (object(),)
        state.prepared = obj
        return obj

    namespace["prepare_mega_full_index"] = prepare

    def call(total, *, storage_mode=1, capacity=128):
        state.capacity = capacity
        required = len(public.args.args) - len(public.args.defaults)
        return namespace["mega_full_index"](
            total, *([None] * (required - 1)), storage_mode=storage_mode
        )

    return SimpleNamespace(
        namespace=namespace,
        requests=requests,
        launches=launches,
        state=state,
        call=call,
    )


@pytest.mark.parametrize("mode", (0, 1))
@pytest.mark.parametrize("capacity", (128, 32768))
def test_public_entry_requests_once_and_launches_once_per_call(
    entry_double, monkeypatch, mode, capacity
):
    monkeypatch.setenv("CANNBOTDSL_NATIVE_BINARY_MODE", "require")
    e = entry_double
    for total, cores in ((6, 32), (24, 28), (64, 32), (12, 28)):
        e.state.cores = cores
        before = len(e.launches)
        outputs = e.call(total, storage_mode=mode, capacity=capacity)
        assert outputs is e.state.prepared.outputs
        assert len(e.launches) == before + 1
        assert e.launches[-1][43] == cores
        assert e.state.prepared.args[43] == 32
    assert e.requests == [(("same-contract",), mode, capacity > 16384)]


def test_native_miss_never_launches_or_caches(entry_double, monkeypatch):
    monkeypatch.setenv("CANNBOTDSL_NATIVE_BINARY_MODE", "require")
    e = entry_double

    def missing(*args):
        raise RuntimeError("Native binary required but not found")

    e.namespace["_compile_stages"] = missing
    with pytest.raises(RuntimeError, match="Native binary required"):
        e.call(6, storage_mode=1)
    assert not e.launches and not e.namespace["_COMPILED"]


def test_require_does_not_reuse_off_policy_handle(entry_double, monkeypatch):
    e = entry_double
    monkeypatch.setenv("CANNBOTDSL_NATIVE_BINARY_MODE", "off")
    e.call(6, storage_mode=1)

    def missing(*args):
        raise RuntimeError("Native binary required but not found")

    monkeypatch.setenv("CANNBOTDSL_NATIVE_BINARY_MODE", "require")
    e.namespace["_compile_stages"] = missing
    with pytest.raises(RuntimeError, match="Native binary required"):
        e.call(8, storage_mode=1)
    assert len(e.launches) == 1


def test_closed_handle_is_reacquired(entry_double):
    e = entry_double
    e.call(6, storage_mode=1)
    next(iter(e.namespace["_COMPILED"].values())).closed = True
    e.call(8, storage_mode=1)
    assert len(e.requests) == len(e.launches) == 2


@pytest.mark.npu
@pytest.mark.parametrize("mode", (0, 1), ids=("mode0", "mode1"))
@pytest.mark.parametrize("kv", (257, 16385), ids=("short", "long"))
def test_native_public_entry(monkeypatch, tmp_path, mode, kv):
    """Use the installed wheel in require mode; never substitute load() for compile()."""
    if os.environ.get("CANNBOTDSL_TEST_NATIVE_MEGA_FULL_INDEX") != "1":
        pytest.skip("Requires the installed Native mega_full_index wheel")
    if os.environ.get("CANNBOTDSL_NATIVE_BINARY_MODE") != "require":
        pytest.skip("Set CANNBOTDSL_NATIVE_BINARY_MODE=require for Native acceptance")
    import torch

    if __package__:
        from . import test_mega_full_index_batch as batches
    else:
        import test_mega_full_index_batch as batches

    entry = batches.reference.entry
    assert entry.__name__ == "ops.mega_full_index"
    report = tmp_path / "native.json"
    monkeypatch.setenv("CANNBOTDSL_NATIVE_BINARY_REPORT", str(report))
    monkeypatch.setattr(entry, "_COMPILED", {})
    requests, launches = [], []
    compile_program = entry.cbd.compile

    class Program:
        def __init__(self, program):
            self.program = program

        @property
        def closed(self):
            return self.program.closed

        def __call__(self, *args):
            launches.append(args[43])
            return self.program(*args)

        def close(self):
            self.program.close()

    def record_compile(*args, **kwargs):
        requests.append(True)
        return Program(compile_program(*args, **kwargs))

    monkeypatch.setattr(entry.cbd, "compile", record_compile)
    max_cores = entry._current_core_count(torch.device("npu:0"))
    alt_cores = max(1, max_cores - 4)
    try:
        for cores, batch, seq in (
            (max_cores, 1, 6),
            (alt_cores, 3, 8),
            (max_cores, 4, 16),
            (alt_cores, 2, 6),
        ):
            monkeypatch.setattr(entry, "_current_core_count", lambda device, n=cores: n)
            spec = batches.BatchCase(batch, seq, mode, kv=kv, values=True)
            _, inputs, _ = batches.make_batch(spec)
            before = len(launches)
            outputs = entry.mega_full_index(
                **inputs, storage_mode=mode, return_value=True
            )
            torch.npu.synchronize()
            assert len(requests) == 1
            assert len(launches) == before + 1 and launches[-1] == cores
            expected = batches.run_batch_case(spec)
            batches.reference.assert_identical(
                [value.cpu() for value in expected.outputs],
                [value.cpu() for value in outputs],
            )
        counts = json.loads(report.read_text())["counts"]
        assert counts.get("installed_hit", 0) >= 1, counts
        assert counts.get("installed_miss", 0) == 0, counts
        assert counts.get("backend_pipeline", 0) == 0, counts
        assert len(requests) == len(entry._COMPILED) == 1
        print(
            "NATIVE_PUBLIC_ENTRY_PASS",
            mode,
            kv,
            counts,
            "compile_requests=1",
            flush=True,
        )
    finally:
        torch.npu.synchronize()
        for program in entry._COMPILED.values():
            program.close()
