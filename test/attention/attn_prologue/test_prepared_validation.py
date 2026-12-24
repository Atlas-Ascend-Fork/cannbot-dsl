# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Focused host-side regression tests for prepared execution and AOT fallback."""

from importlib import import_module
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


@pytest.fixture
def modules():
    torch_npu = pytest.importorskip("torch_npu")
    package = "samples.attention.attn_prologue"
    host = import_module(f"{package}.attn_prologue")
    tiling = import_module(f"{package}.impl.attn_prologue_tiling")
    return torch_npu, host, tiling


def test_aot_rejects_generic_fallback(modules, monkeypatch):
    _, host, tiling = modules
    check_capacity = tiling._check_capacity

    def reject_l1(candidate, *capacities):
        if candidate["l1_reuse"]:
            raise ValueError("simulated L1 capacity failure")
        check_capacity(candidate, *capacities)

    monkeypatch.setattr(tiling, "_check_capacity", reject_l1)
    compile_host = Mock()
    monkeypatch.setattr(host.cbd, "compile", compile_host)

    invocation = host._run(((16, 5120, 1280, 16, 512, 64), True, 16))
    assert not invocation.plan.l1_reuse
    with pytest.raises(
        ValueError, match="AOT template T=16, N=16 requires dynamic L1 reuse"
    ):
        host.export_attn_prologue()
    compile_host.assert_not_called()


@pytest.mark.parametrize(
    ("tokens", "hidden", "head_size", "template", "resident", "branch"),
    [
        (1, 1024, 128, "split_k", False, False),
        (32, 192, 128, "split_k", False, False),
        (32, 1024, 128, "split_k", False, True),
        (128, 1024, 128, "split_k", False, True),
        (288, 1024, 256, "split_t", True, True),
    ],
)
def test_generic_planning_does_not_query_launch_quota(
    modules, monkeypatch, tokens, hidden, head_size, template, resident, branch
):
    _, host, tiling = modules
    monkeypatch.setattr(
        host.cbd,
        "get_platform_info",
        Mock(side_effect=AssertionError("queried launch quota")),
    )
    plan = tiling.make_tiling(
        tokens, hidden, 512, 16, head_size, 32, whole_qb_storage=True, token_upper=None
    )
    assert not plan.l1_reuse
    assert (plan.template, plan.b_resident) == (template, resident)
    assert plan.use_branch_pipeline is branch
    assert head_size % plan.bn_b == 0


@pytest.mark.parametrize(
    ("l1_reuse", "branch", "resident", "expected"),
    [
        (True, True, False, "L1ReuseAttnPrologueKernel"),
        (False, False, True, "GenericBResidentAttnPrologueKernel"),
        (False, False, False, "GenericBStreamingAttnPrologueKernel"),
        (False, True, False, "BranchBStreamingAttnPrologueKernel"),
        (False, True, True, "BranchBResidentAttnPrologueKernel"),
    ],
)
def test_kernel_selection_uses_only_tiling(
    modules, l1_reuse, branch, resident, expected
):
    kernel = import_module("samples.attention.attn_prologue.impl.attn_prologue_kernel")
    tiling = SimpleNamespace(
        l1_reuse=l1_reuse, use_branch_pipeline=branch, b_resident=resident
    )
    assert kernel._select_kernel(tiling) is getattr(kernel, expected)


@pytest.mark.parametrize("bf16", [False, True])
def test_functional_single_launch(modules, monkeypatch, bf16):
    """每种输入与动态分桶均向同一 MIX kernel 透传实际 stream 配额和 26 个操作数。"""
    _, host, _ = modules
    kernel = import_module("samples.attention.attn_prologue.impl.attn_prologue_kernel")
    capacities = dict(l1=524288, ub=253952, l0c=262144, l0b=65536, l0a=65536)
    monkeypatch.setattr(host.cbd, "get_mem_size", capacities.__getitem__)
    monkeypatch.setattr(host.cbd, "host", lambda fn: fn)
    calls = []

    class RecordLaunch:
        def __init__(self, plan, input_bf16):
            self.plan = plan
            self.input_bf16 = input_bf16

        def __getitem__(self, blocks):
            return lambda *args: calls.append(
                (self.plan, self.input_bf16, blocks, args)
            )

    monkeypatch.setattr(kernel, "FunctionalL1ReuseAttnPrologueKernel", RecordLaunch)
    operands = tuple(object() for _ in range(26))
    for heads in (16, 64):
        for upper in host._TOKEN_RANGE_UPPERS:
            binding = host._run(((upper, 5120, 1280, heads, 512, 64), True, upper))
            assert binding.plan.l1_reuse and binding.plan.dynamic_tokens
            launch = binding.make_functional_launch(bf16)
            for quota in (1, 7, 32):
                calls.clear()
                launch(*operands, quota)
                assert calls == [(binding._tiling, bf16, quota, operands)]


@pytest.mark.parametrize("bf16", [False, True])
def test_functional_aot_single_launch(modules, monkeypatch, bf16):
    """函数式程序在 AOT 降级后应仅包含一个设备入口和一个 kernel 变体。"""
    from cannbotdsl.aot.collection import observe_compilations
    from cannbotdsl.core.compiler.builder import lower_to_source

    _, host, _ = modules
    monkeypatch.setenv("CANNBOTDSL_NPU_ARCH", "dav-3510")
    monkeypatch.delenv("CANNBOTDSL_DUMP_ASCENDC", raising=False)
    monkeypatch.delenv("CANNBOTDSL_DUMP_DIR", raising=False)
    binding = host._run(((30, 5120, 1280, 64, 512, 64), True, 32))
    artifacts = []
    with (
        lower_to_source(),
        observe_compilations(lambda a, fn: artifacts.append(a), aot_only=True),
    ):
        program = host.cbd.compile(
            binding.make_functional_launch(bf16), *host._functional_specs(binding, bf16)
        )
        program.close()
    [artifact] = artifacts
    assert len(artifact.kernel_variants) == len(artifact.device_functions) == 1


def test_generic_compile_without_cube_count(modules, monkeypatch):
    _, host, _ = modules
    unavailable = Mock(side_effect=AssertionError("queried Cube core count"))
    monkeypatch.setattr(host.torch.npu, "get_device_properties", unavailable)
    monkeypatch.setattr(host.cbd, "get_platform_info", unavailable)
    compile_host = Mock()
    monkeypatch.setattr(host.cbd, "compile", compile_host)
    invocation = host._run(((128, 1024, 512, 16, 128, 32), True, None))
    assert not invocation.plan.l1_reuse
    assert host.compile_cached.__wrapped__(invocation, ()) is compile_host.return_value
    compile_host.assert_called_once()


@pytest.fixture
def prepared_run(modules, monkeypatch):
    _, host, _ = modules
    torch = host.torch
    plan = SimpleNamespace(
        token_count=256,
        dynamic_tokens=True,
        hidden_size=64,
        rank_size=64,
        head_size=64,
        head_count=16,
        work_rows=288,
        pad_rows=288,
        workspace_rows=288,
        workspace_bytes=288 * 128 * 4,
        l1_reuse=True,
        qr_groups=2,
        rope_width=16,
    )
    binding = SimpleNamespace(plan=plan, table_width=64)
    operands = {
        name: torch.zeros(1, device="npu")
        for name in (
            "wqa",
            "wqb",
            "wkv",
            "dswqa",
            "dswqb",
            "dswkv",
            "gamma_qr",
            "gamma_kv",
        )
    }
    compiled = Mock()
    monkeypatch.setattr(host, "compile_cached", lambda *args: compiled)
    return torch, host.PreparedAttnPrologue(binding, operands), compiled


def _inputs(torch, tokens):
    return dict(
        x=torch.full((tokens, 64), 3, dtype=torch.int8).view(torch.float8_e4m3fn).npu(),
        descale_x=torch.full((tokens, 1, 2), 5, dtype=torch.int8)
        .view(torch.float8_e8m0fnu)
        .npu(),
        rope_sin=torch.full((tokens, 16), 2.0, device="npu"),
        rope_cos=torch.full((tokens, 16), 4.0, device="npu"),
        cache_index=torch.arange(tokens, device="npu"),
        kv_cache=torch.zeros((4, 64, 1, 68), dtype=torch.uint8, device="npu"),
    )


@pytest.mark.npu
@pytest.mark.parametrize("tokens", [0, 257])
def test_run_checks_logical_capacity(prepared_run, tokens):
    torch, prepared, compiled = prepared_run
    with pytest.raises(ValueError, match="outside prepared range"):
        prepared.run(**_inputs(torch, tokens))
    compiled.assert_not_called()


@pytest.mark.npu
@pytest.mark.parametrize("invalid", ["missing", "shape", "dtype", "eps", "static"])
def test_run_rejects_invalid_inputs(prepared_run, invalid):
    torch, prepared, compiled = prepared_run
    inputs = _inputs(torch, 2)
    if invalid == "missing":
        del inputs["cache_index"]
    elif invalid == "shape":
        inputs["rope_cos"] = torch.empty((2, 64), device="npu")
    elif invalid == "dtype":
        inputs["cache_index"] = inputs["cache_index"].int()
    elif invalid == "static":
        prepared.plan.dynamic_tokens = False
    else:
        inputs["norm_eps"] = float("nan")
    with pytest.raises((TypeError, ValueError)):
        prepared.run(**inputs)
    compiled.assert_not_called()


@pytest.mark.npu
def test_runs_bind_current_inputs_and_reuse_workspace(
    prepared_run, modules, monkeypatch
):
    torch, prepared, compiled = prepared_run
    _, host, _ = modules
    quotas = iter((32, 16))
    monkeypatch.setattr(
        host.cbd,
        "get_platform_info",
        lambda *, stream: SimpleNamespace(cube_core_num=next(quotas)),
    )
    first = _inputs(torch, 256)
    second = _inputs(torch, 2)
    second["x"].view(torch.int8).fill_(7)
    first_q, _, first_fp8, _ = prepared.run(**first)
    second_q, _, second_fp8, _ = prepared.run(**second, norm_eps=2e-6)
    args, next_args = [call.args for call in compiled.call_args_list]
    assert len(args) == len(next_args) == 23
    assert (args[-1], next_args[-1]) == (32, 16)
    assert args[18] is next_args[18] and args[19] is next_args[19]
    assert next_args[13].data_ptr() == second["kv_cache"].data_ptr()
    assert args[13].data_ptr() == first["kv_cache"].data_ptr()
    assert next_args[20] == 2e-6
    assert torch.all(next_args[0][:2] == 7) and torch.all(next_args[0][2:] == 0)
    assert first_q.shape[0] == 256 and second_q.shape[0] == 2
    assert first_q.data_ptr() != second_q.data_ptr()
    assert first_fp8.shape == (256, 64) and second_fp8.shape == (2, 64)
    assert first_fp8.data_ptr() == args[15].data_ptr()
    assert second_fp8.data_ptr() == next_args[15].data_ptr()
    assert first_fp8.data_ptr() != second_fp8.data_ptr()


def test_runtime_weight_contracts_use_operand_metadata(modules, monkeypatch):
    torch_npu, host, _ = modules
    torch = host.torch
    nz_weight = torch.empty((128, 64), dtype=torch.int8)
    packed_qb = torch.empty((2, 4096), dtype=torch.int8)
    monkeypatch.setattr(
        torch_npu, "get_npu_format", lambda t: 29 if t is nz_weight else 2
    )
    args = dict.fromkeys(host._KERNEL_ARGS, 1e-6)
    args.update(wqa=nz_weight, wqb=packed_qb, wkv=nz_weight)
    *operand_contracts, launch_blocks = host._runtime_contracts(
        tuple(args.values()), False
    )
    assert launch_blocks == ("scalar", host.cbd.dtypes.int64)
    contracts = dict(zip(host._KERNEL_ARGS, operand_contracts, strict=True))
    for name, operand, fmt in (
        ("wqa", nz_weight, "nz"),
        ("wqb", packed_qb, "nd"),
        ("wkv", nz_weight, "nz"),
    ):
        assert contracts[name] == (
            "tensor",
            tuple(operand.shape),
            operand.stride(),
            operand.dtype,
            "cpu",
            fmt,
        )
