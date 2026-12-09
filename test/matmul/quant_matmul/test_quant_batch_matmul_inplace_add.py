# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Precision tests for the Ascend950 MX ``quant_batch_matmul_inplace_add``.

Formula: Y_out[M,N] = Y_in[M,N] + dequant(X1)[M,K] @ dequant(X2)[K,N]

The CPU golden is implemented independently of the kernel: it decodes the
public rank-3 E8M0 paired-scale tensors (the (G, outer, 2) storage needs
``permute(1, 0, 2)`` before byte decoding), performs an FP32 per-32-group
matmul, and adds the initial ``y0``.

Every case is positive (an input the operator is specified to accept) and
is shaped after real usage.  Shape triples in ids are MxKxN.

  normal   the four FP8 dtype combinations, the three y0 initial states,
           and the mainline-parity keyword surface (MX-canonical
           group_sizes, uint8 transport views with dtype hints)
  network  MX-FP8 training shapes: the Llama-7B FFN projection of one
           2048-token micro-batch, and a backward pass with an E5M2
           gradient against E4M3 activations
  typical  m/n/k tails with a K group tail, a half-filled MX scale group
           (K < 64), a single-block long-K shape, the one-row/column tail
           re-split shapes, N = 1 and the minimum shape
  perf     large square, wide-N and long-K micro-batch shapes
           (marker=slow)

Run:  source /usr/local/Ascend/ascend-toolkit/set_env.sh
      python3 -m pytest test/matmul/quant_matmul/test_quant_batch_matmul_inplace_add.py -v
"""

from __future__ import annotations

import dataclasses
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(
    0,
    os.path.join(
        os.path.dirname(__file__),
        "..",
        "..",
        "..",
        "samples",
        "matmul",
        "quant_matmul",
    ),
)

from quant_batch_matmul_inplace_add import (  # noqa: E402
    quant_batch_matmul_inplace_add,
)

_E4 = torch.float8_e4m3fn
_E5 = torch.float8_e5m2

# Public MX ABI constants, duplicated here so the golden stays
# independent of the kernel module internals.
MX_GROUP_SIZE = 32
MX_K_ALIGN = 64
MX_SCALE_PAIR = 2

_RTOL = _ATOL = 1e-3
_PTOL = 1e-3  # allowed element mismatch ratio (0.1%)


def _ceil_div(value, divisor):
    return (value + divisor - 1) // divisor


# ---------------------------------------------------------------------------
# Input construction and CPU golden (independent of the kernel internals)
# ---------------------------------------------------------------------------


def _make_paired_scale(outer_size, scale_k_len, *, generator):
    """Build the public E8M0 storage with shape [outer, G, 2]."""
    exponents = torch.randint(
        -2, 3, (outer_size, scale_k_len), dtype=torch.int16, generator=generator
    )
    return (
        (exponents + 127)
        .to(torch.uint8)
        .view(torch.int8)
        .reshape(outer_size, scale_k_len // MX_SCALE_PAIR, MX_SCALE_PAIR)
        .contiguous()
    )


def _make_inputs(m, k, n, *, a_dtype=_E4, b_dtype=_E4, seed=42):
    """Build deterministic X1 (k, m) / X2 (k, n) and (G, outer, 2) scales.

    The frozen transA=T / transB=F contract stores X1 as the physical
    (k, m) transpose of the logical (m, k) operand; X2 keeps (k, n).
    """
    generator = torch.Generator(device="cpu").manual_seed(seed)
    a_logical = (torch.randn((m, k), generator=generator) * 0.5).to(a_dtype)
    b_logical = (torch.randn((n, k), generator=generator) * 0.5).to(b_dtype)
    scale_k_len = _ceil_div(k, MX_K_ALIGN) * MX_SCALE_PAIR
    scale_a = _make_paired_scale(m, scale_k_len, generator=generator)
    scale_b = _make_paired_scale(n, scale_k_len, generator=generator)
    return (
        a_logical.T.contiguous(),
        b_logical.T.contiguous(),
        scale_a.permute(1, 0, 2).contiguous(),
        scale_b.permute(1, 0, 2).contiguous(),
    )


def _decode_e8m0_scale(scale_pairs, outer_size, k):
    """Decode (G, outer, 2) E8M0 bytes to one FP32 value per 32 K elements.

    The permute(1, 0, 2) first is essential: the pair lane is K-major, so a
    plain reshape of the public layout mixes group bytes across outers.
    """
    valid_scale_k_len = _ceil_div(k, MX_GROUP_SIZE)
    per_row = (
        scale_pairs.permute(1, 0, 2)
        .contiguous()
        .view(torch.uint8)
        .reshape(outer_size, -1)
    )
    exponents = per_row[:, :valid_scale_k_len].to(torch.int16) - 127
    return torch.pow(2.0, exponents.float())


def _golden_inplace_add(x1, x2, x1_scale, x2_scale, y0):
    """CPU golden: E8M0 decode -> FP32 per-32-group matmul -> + y0."""
    k, m = x1.shape
    n = x2.shape[1]
    a = x1.T.contiguous().float()
    b = x2.T.contiguous().float()
    scale_a = _decode_e8m0_scale(x1_scale, m, k)
    scale_b = _decode_e8m0_scale(x2_scale, n, k)
    scale_a = scale_a.repeat_interleave(MX_GROUP_SIZE, dim=1)[:, :k]
    scale_b = scale_b.repeat_interleave(MX_GROUP_SIZE, dim=1)[:, :k]
    return (a * scale_a) @ (b * scale_b).T + y0


def _make_y0(mode, m, n):
    if mode == "zeros":
        return torch.zeros((m, n))
    if mode == "ones":
        return torch.ones((m, n))
    generator = torch.Generator().manual_seed(1234)
    return torch.randn((m, n), generator=generator)


def _assert_isclose(actual, golden, *, label):
    """Require at least 99.9% of elements inside atol=rtol=1e-3."""
    np_actual = actual.float().cpu().numpy()
    np_golden = golden.float().cpu().numpy()
    match = np.isclose(np_actual, np_golden, rtol=_RTOL, atol=_ATOL, equal_nan=True)
    mismatch_ratio = 1.0 - float(match.sum() / match.size)
    if mismatch_ratio <= _PTOL:
        return
    max_error = float((actual.float() - golden.float()).abs().max())
    raise AssertionError(
        f"QBMM-IA {label} mismatch: max|err|={max_error:.4e}, "
        f"mismatch={mismatch_ratio:.4%}, "
        f"rtol={_RTOL}, atol={_ATOL}, ptol={_PTOL}"
    )


def _require_mx_npu():
    pytest.importorskip("torch_npu")
    if not os.environ.get("ASCEND_HOME_PATH"):
        pytest.skip("ASCEND_HOME_PATH not set")
    if torch.npu.device_count() == 0:
        pytest.skip("no NPU device is available")
    if "Ascend950" not in torch.npu.get_device_name(0):
        pytest.skip("MX MMAD requires Ascend950")


# ---------------------------------------------------------------------------
# Test cases
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class _Case:
    id: str
    m: int
    k: int
    n: int
    a_dtype: torch.dtype = _E4
    b_dtype: torch.dtype = _E4
    y0_mode: str = "randn"  # zeros | ones | randn
    group_sizes: tuple | None = None  # kw-only group_sizes (MX canonical value)
    uint8_views: bool = False  # uint8 transport views + *_dtype hints


_NORMAL_CASES = [
    _Case("normal-e4e4-1024x2048x1024-y0zeros", 1024, 2048, 1024, y0_mode="zeros"),
    _Case(
        "normal-e4e5-2048x1024x4096-y0randn-groupsizes",
        2048,
        1024,
        4096,
        b_dtype=_E5,
        group_sizes=(1, 1, 32),
    ),
    _Case(
        "normal-e5e4-4096x512x512-y0ones",
        4096,
        512,
        512,
        a_dtype=_E5,
        y0_mode="ones",
    ),
    _Case(
        "normal-e5e5-512x4096x2048-uint8views",
        512,
        4096,
        2048,
        a_dtype=_E5,
        b_dtype=_E5,
        uint8_views=True,
    ),
]

_NETWORK_CASES = [
    # Llama-7B FFN projection (4096 -> 11008) of one 2048-token micro-batch.
    _Case("net-llama7b-ffn-e4e4-m2048-k4096-n11008", 2048, 4096, 11008),
    # Backward pass: an E5M2 gradient against E4M3 activations, hidden 4096.
    _Case("net-backward-dy-e5-x-e4-m4096-k4096-n4096", 4096, 4096, 4096, a_dtype=_E5),
]

_TYPICAL_CASES = [
    # m/n/k tails with a K group tail (3-buffer L1 tiling regime).
    _Case("typical-tails-3998x4093x512", 3998, 4093, 512),
    # K below one MX scale pair: the second 32-element group is half filled.
    _Case("typical-half-group-2048x33x2048", 2048, 33, 2048),
    # k above 16384 with a single output block (single-core K loop).
    _Case("typical-long-k-single-block-128x32768x128", 128, 32768, 128),
    # One-row / one-column tail remainders on the tiny axis (tail re-split;
    # a negative sub-block extent here used to fault the MTE).
    _Case("typical-tiny-tail-n-1x64x129", 1, 64, 129),
    _Case("typical-tiny-tail-m-257x64x64", 257, 64, 64),
    _Case("typical-tiny-tail-mn-129x64x129", 129, 64, 129),
    # N = 1 (one scalar output per row) and the single-core minimum shape.
    _Case("typical-n1-4096x4096x1", 4096, 4096, 1),
    _Case("typical-min-8x16x8", 8, 16, 8),
]

_PERF_CASES = [
    _Case("perf-e4e4-4096cube", 4096, 4096, 4096),
    _Case(
        "perf-e5e5-4096x4096x8192",
        4096,
        4096,
        8192,
        a_dtype=_E5,
        b_dtype=_E5,
    ),
    _Case("perf-microbatch-e4e5-512x32768x4096", 512, 32768, 4096, b_dtype=_E5),
]


# ---------------------------------------------------------------------------
# NPU precision tests
# ---------------------------------------------------------------------------


def _check_case(case: _Case) -> None:
    """Run the public interface in place and compare with the CPU golden."""
    _require_mx_npu()
    x1, x2, x1_scale, x2_scale = _make_inputs(
        case.m, case.k, case.n, a_dtype=case.a_dtype, b_dtype=case.b_dtype
    )
    y0 = _make_y0(case.y0_mode, case.m, case.n)
    golden = _golden_inplace_add(x1, x2, x1_scale, x2_scale, y0)
    y = y0.clone().npu()
    x1_npu, x2_npu = x1.npu(), x2.npu()
    s1_npu = x1_scale.npu().view(torch.float8_e8m0fnu)
    s2_npu = x2_scale.npu().view(torch.float8_e8m0fnu)
    kwargs = {}
    if case.group_sizes is not None:
        kwargs["group_sizes"] = case.group_sizes
    if case.uint8_views:
        x1_npu, x2_npu = x1_npu.view(torch.uint8), x2_npu.view(torch.uint8)
        s1_npu, s2_npu = s1_npu.view(torch.uint8), s2_npu.view(torch.uint8)
        kwargs.update(
            x1_dtype=case.a_dtype,
            x2_dtype=case.b_dtype,
            x1_scale_dtype=torch.float8_e8m0fnu,
            x2_scale_dtype=torch.float8_e8m0fnu,
        )
    out = quant_batch_matmul_inplace_add(x1_npu, x2_npu, s1_npu, s2_npu, y, **kwargs)
    torch.npu.synchronize()
    assert out is y, "in-place contract: wrapper must return the same y tensor"
    assert tuple(out.shape) == (case.m, case.n), (
        f"{case.id}: shape {tuple(out.shape)} != {(case.m, case.n)}"
    )
    _assert_isclose(out.cpu(), golden, label=case.id)


@pytest.mark.npu
@pytest.mark.parametrize("case", [pytest.param(c, id=c.id) for c in _NORMAL_CASES])
def test_normal(case: _Case) -> None:
    _check_case(case)


@pytest.mark.npu
@pytest.mark.parametrize("case", [pytest.param(c, id=c.id) for c in _NETWORK_CASES])
def test_network(case: _Case) -> None:
    _check_case(case)


@pytest.mark.npu
@pytest.mark.parametrize("case", [pytest.param(c, id=c.id) for c in _TYPICAL_CASES])
def test_typical(case: _Case) -> None:
    _check_case(case)


@pytest.mark.npu
@pytest.mark.slow
@pytest.mark.parametrize("case", [pytest.param(c, id=c.id) for c in _PERF_CASES])
def test_perf(case: _Case) -> None:
    _check_case(case)
