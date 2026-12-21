# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Precision, tiling-budget and input-contract tests for fused_matmul."""

import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from cannbotdsl import get_mem_size

sys.path.insert(
    0, str(Path(__file__).resolve().parents[3] / "samples/matmul/fused_matmul")
)
from fused_matmul import FusedMatmulTiling, MatmulTiling, fused_matmul  # noqa: E402


_FP16, _BF16, _FP32 = torch.float16, torch.bfloat16, torch.float32
_SEED = 42
_MAX_ERROR_RATIO = 1e-2
# Tanh-approximation GELU coefficients, evaluated independently in CPU FP64.
_GELU_ALPHA, _GELU_BETA = -1.5957691, 0.044715


@dataclass(frozen=True)
class CaseSpec:
    m: int
    n: int
    k: int
    activation: str = "none"
    has_add: bool = False
    has_mul: bool = False
    in_dtype: torch.dtype = _FP16
    bias_dtype: torch.dtype | None = None
    out_dtype: torch.dtype | None = None


_PRECISION_CASES = [
    # Normal: aligned shape with the full epilogue.
    pytest.param(
        CaseSpec(1024, 1024, 1024, "gelu", True, True),
        id="normal-gelu-add-mul",
    ),
    # Network shapes: LLM linear layers with epilogue (bf16, token count not
    # aligned).
    pytest.param(
        CaseSpec(3000, 14336, 4096, "gelu", True, True, in_dtype=_BF16),
        id="network-mlp-gelu-add-mul-bf16",
    ),
    pytest.param(
        CaseSpec(
            2049, 7168, 7168, "relu", True, False, in_dtype=_BF16, out_dtype=_FP32
        ),
        id="network-attn-relu-add-bf16-fp32",
    ),
    # Typical shapes: non-aligned M/N/K tails with one epilogue stage per case,
    # Add/Mul dtypes different from the input dtype, and the small-size device
    # boundaries (M below one fractal per AIV, a single N fractal, a
    # single-tile M/N/K tail) that multi-tile tails of large matrices cannot
    # stand in for.
    pytest.param(
        CaseSpec(2047, 6145, 895, "gelu", False, True, out_dtype=_FP32),
        id="typical-mnk-tail-gelu-mul-fp32",
    ),
    pytest.param(
        CaseSpec(1000, 1041, 1089, "none", True, False),
        id="typical-mnk-tail-add",
    ),
    pytest.param(
        CaseSpec(
            1537, 3073, 1025, "relu", True, True, in_dtype=_BF16, bias_dtype=_FP16
        ),
        id="typical-relu-add-mul-bf16-fp16-vectors",
    ),
    pytest.param(
        CaseSpec(16, 32, 1024, "gelu", True, True, out_dtype=_FP32),
        id="typical-vector-small-m-fp32",
    ),
    pytest.param(
        CaseSpec(64, 17, 64, "gelu", True, True),
        id="typical-vector-single-n-fractal",
    ),
    pytest.param(
        CaseSpec(17, 33, 65, "gelu", True, True),
        id="typical-vector-mnk-tail",
    ),
    # Performance shapes: cube-only and vector epilogue on one large shape.
    pytest.param(CaseSpec(8192, 8192, 8192), id="perf-cube", marks=pytest.mark.slow),
    pytest.param(
        CaseSpec(8192, 8192, 8192, "gelu", True, True, in_dtype=_BF16),
        id="perf-gelu-add-mul-bf16",
        marks=pytest.mark.slow,
    ),
]


def _golden(a, b, add, mul, activation, output_dtype):
    result = a.double() @ b.double().T
    if add is not None:
        result = result + add.double()
    if activation == "relu":
        result = result.clamp_min(0.0)
    elif activation == "gelu":
        result = result / (
            1.0 + torch.exp(_GELU_ALPHA * (result + _GELU_BETA * result.pow(3)))
        )
    if mul is not None:
        result = result * mul.double()
    return result.to(output_dtype)


def _assert_precision(actual, expected):
    assert actual.shape == expected.shape, "output shape mismatch"
    assert actual.dtype == expected.dtype, "output dtype mismatch"
    actual, expected = actual.detach().cpu().double(), expected.double()
    assert torch.isfinite(actual).all() and torch.isfinite(expected).all(), (
        "precision check requires finite output and golden"
    )
    error = (actual - expected).abs().max().item()
    threshold = _MAX_ERROR_RATIO * max(expected.abs().max().item(), 1.0)
    assert error < threshold, f"max|err|={error:.6e} >= threshold={threshold:.6e}"


@pytest.mark.npu
@pytest.mark.parametrize("spec", _PRECISION_CASES)
def test_fused_matmul_precision(spec):
    pytest.importorskip("torch_npu")
    generator = torch.Generator(device="cpu").manual_seed(_SEED)
    a = torch.randn((spec.m, spec.k), generator=generator, dtype=spec.in_dtype)
    b = torch.randn((spec.n, spec.k), generator=generator, dtype=spec.in_dtype)
    vector_dtype = spec.bias_dtype or spec.in_dtype
    add = (
        torch.randn(spec.n, generator=generator, dtype=vector_dtype)
        if spec.has_add
        else None
    )
    mul = (
        torch.randn(spec.n, generator=generator, dtype=vector_dtype)
        if spec.has_mul
        else None
    )
    expected = _golden(a, b, add, mul, spec.activation, spec.out_dtype or spec.in_dtype)
    actual = fused_matmul(
        a.npu(),
        b.npu(),
        add=add.npu() if add is not None else None,
        mul=mul.npu() if mul is not None else None,
        activation=spec.activation,
        out_dtype=spec.out_dtype,
    )
    torch.npu.synchronize()
    _assert_precision(actual, expected)
    if spec.activation == "relu" and not spec.has_mul:
        assert (actual.cpu() >= 0).all(), "ReLU emitted negative values"


@pytest.mark.parametrize("core_num", [28, 32])
@pytest.mark.parametrize(
    "shape,need_vec,out_fp32,has_bias",
    [
        pytest.param((16, 32, 1024), True, True, False, id="small-vector"),
        pytest.param((16, 16, 4096), False, True, True, id="bias-l1-budget"),
        pytest.param((4096, 4096, 4096), True, False, False, id="single-l0c-buffer"),
    ],
)
def test_tiling_budgets(shape, need_vec, out_fp32, has_bias, core_num, monkeypatch):
    stream = object()
    platform_query = Mock(return_value=SimpleNamespace(cube_core_num=core_num))
    # This host-side test also runs before torch_npu registers torch.npu.
    monkeypatch.setattr(
        torch, "npu", SimpleNamespace(current_stream=lambda: stream), raising=False
    )
    monkeypatch.setattr(
        sys.modules[MatmulTiling.__module__], "get_platform_info", platform_query
    )
    tiling = FusedMatmulTiling(
        *shape,
        _FP16,
        _FP16,
        _FP32 if out_fp32 else _FP16,
        need_vec=need_vec,
        has_bias=has_bias,
    )
    platform_query.assert_called_once_with(stream=stream)
    input_bytes, accumulator_bytes, double_buffer = 2, 4, 2
    bias_n = (tiling.base_n + 15) // 16 * 16
    l1_bytes = (
        (tiling.base_m + tiling.base_n)
        * tiling.k_l1
        * input_bytes
        * tiling.l1_buffer_num
    )
    if has_bias:
        l1_bytes += bias_n * input_bytes * double_buffer
        assert bias_n * accumulator_bytes * double_buffer <= get_mem_size("bt")
    for memory, required in (
        ("l1", l1_bytes),
        ("l0a", tiling.base_m * tiling.base_k * input_bytes * double_buffer),
        ("l0b", tiling.base_n * tiling.base_k * input_bytes * double_buffer),
        ("l0c", tiling.base_m * tiling.base_n * accumulator_bytes * tiling.l0c_db),
    ):
        assert required <= get_mem_size(memory), f"{memory} requires {required} bytes"
    assert tiling.base_m % 16 == tiling.base_n % 16 == 0
    assert 1 <= tiling.used_core_num <= core_num
    if need_vec:
        assert tiling.base_m >= 32
        assert tiling.tile_vec_m == tiling.base_m // 2
        ub_bytes = (
            tiling.tile_vec_m * tiling.base_n * accumulator_bytes * tiling.cv_buffer_num
            + tiling.base_n * input_bytes * 4
        )
        assert ub_bytes <= get_mem_size("ub") - tiling.UB_RESERVED_BYTES
    m_tiles = (shape[0] + tiling.base_m - 1) // tiling.base_m
    n_tiles = (shape[1] + tiling.base_n - 1) // tiling.base_n
    total_tiles = m_tiles * n_tiles
    if total_tiles > core_num and total_tiles % core_num:
        imbalance = ((total_tiles + core_num - 1) // core_num) / (
            total_tiles / core_num
        )
        assert imbalance <= tiling.CORE_LOAD_IMBALANCE_LIMIT + 1e-9


def test_precision_rejects_nonfinite():
    for actual_value, golden_value in (
        (float("nan"), 0.0),
        (float("inf"), 0.0),
        (0.0, float("nan")),
        (0.0, float("inf")),
    ):
        with pytest.raises(AssertionError, match="finite output and golden"):
            _assert_precision(
                torch.full((16, 16), actual_value, dtype=_FP16),
                torch.full((16, 16), golden_value, dtype=_FP16),
            )


@pytest.mark.parametrize(
    "updates,error,message",
    [
        pytest.param(
            {"b": torch.empty(64, 64, dtype=_BF16)},
            TypeError,
            "same dtype",
            id="input-dtypes",
        ),
        pytest.param(
            {"a": torch.empty(1, 64, 64, dtype=_FP16)}, ValueError, "2-D", id="a-rank"
        ),
        pytest.param({"activation": "silu"}, ValueError, "activation", id="activation"),
        pytest.param(
            {"out_dtype": torch.int32}, TypeError, "out_dtype", id="int-output"
        ),
        pytest.param(
            {"a": torch.empty(15, 64, dtype=_FP16)},
            ValueError,
            "outside supported range",
            id="m-below-min",
        ),
        pytest.param(
            {"add": torch.empty(63, dtype=_FP16)},
            ValueError,
            "add must have shape",
            id="add-shape",
        ),
        pytest.param(
            {"b": torch.empty(64, 32, dtype=_FP16)},
            ValueError,
            "reduction mismatch",
            id="k-mismatch",
        ),
        pytest.param({}, ValueError, "NPU tensors", id="cpu-inputs"),
    ],
)
def test_reject_invalid_inputs(updates, error, message):
    inputs = {
        "a": torch.empty(64, 64, dtype=_FP16),
        "b": torch.empty(64, 64, dtype=_FP16),
    }
    inputs.update(updates)
    with pytest.raises(error, match=message):
        fused_matmul(**inputs)
