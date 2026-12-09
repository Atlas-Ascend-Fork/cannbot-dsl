# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Precision tests for the MX-quantized GroupedMatmulFinalizeRouting kernel.

Formula (per expert g with row window [start_g, end_g) from group_list):
  gmm_out[i, :] = (x1[i, :] * pertokenScale[i]) @ (x2[g] * scale[g])  (+ bias[g])
  y[rowIndex[i], :] += logit[i] * gmm_out[i, :]
  y[off:off+len, :]  = sharedInputWeight * sharedInput[:, :]

The CPU golden decodes the public E8M0 paired-scale tensors independently of
the NPU kernel (2^(byte-127); pair (g, j) covers K elements [64g+32j, 64g+32j+32)).

Every case is positive (an input the operator is specified to accept) and
is shaped after real MoE usage (tokens x top-k routed rows).  Shape triples
in ids are MxKxN.

  normal   the feature matrix: count / cumsum group lists, E4M3 / E5M2 /
           mixed dtypes, bias, the shared-expert blend, and the out= +
           validate=False fast path with shuffled destinations
  network  Mixtral-style up projection (1024 tokens x top-2), a
           DeepSeek-style down projection with a shared expert (1024 tokens
           x top-8), and an 8-token decode step
  typical  ~3k M/N tails with a K tail, unbalanced routing (empty experts
           and padding rows past the group total), E8M0 = 0x00 scales, the
           routing-degenerate outputs (M = 0 with the shared expert, N = 0,
           shared expert only) and a single expert
  perf     prefill up / down projections (32768 and 16384 routed rows) and
           a 512-row decode step (marker=slow)

Run:  source /usr/local/Ascend/ascend-toolkit/set_env.sh
      python3 -m pytest test/matmul/grouped_matmul_finalize_routing/ -v
"""

from __future__ import annotations

import dataclasses
import os
import sys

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
        "grouped_matmul_finalize_routing",
    ),
)

from grouped_matmul_finalize_routing import grouped_matmul_finalize_routing  # noqa: E402


_E4 = torch.float8_e4m3fn
_E5 = torch.float8_e5m2
_E8M0_LUT = 2.0 ** (torch.arange(256).to(torch.uint8).int() - 127)
_RTOL = 2e-2
_ATOL = 2e-2


# ---------------------------------------------------------------------------
# CPU golden
# ---------------------------------------------------------------------------


def _e8m0_bytes(tensor):
    return tensor.view(torch.uint8).long()


def golden(
    x1,
    x2,
    scale,
    pertoken_scale,
    group_sizes,
    logit,
    row_index,
    batch,
    bias=None,
    shared=None,
    shared_weight=1.0,
    shared_offset=0,
):
    m, k = x1.shape
    e, _, n = x2.shape
    kk = torch.arange(k)
    x1d = (
        x1.float()
        * _E8M0_LUT[_e8m0_bytes(pertoken_scale)[:, kk // 64, (kk % 64) // 32]]
    )
    y = torch.zeros(batch, n)
    prev = 0
    for g in range(e):
        end = prev + group_sizes[g]
        sel = _E8M0_LUT[_e8m0_bytes(scale[g])[kk // 64, :, (kk % 64) // 32]]
        out = x1d[prev:end] @ (x2[g].float() * sel)
        if bias is not None:
            out = out + bias[g].float()
        for i in range(group_sizes[g]):
            y[int(row_index[prev + i])] += float(logit[prev + i]) * out[i]
        prev = end
    if shared is not None:
        y[shared_offset : shared_offset + shared.shape[0]] += (
            shared_weight * shared.float()
        )
    return y


# ---------------------------------------------------------------------------
# Input builders
# ---------------------------------------------------------------------------


def _paired_scale(shape, gen, low=120, high=130):
    return torch.randint(low, high, shape, generator=gen, dtype=torch.int16).to(
        torch.uint8
    )


def make_inputs(
    m,
    k,
    n,
    e,
    batch,
    group_sizes=None,
    *,
    seed=42,
    x_dtype=_E4,
    w_dtype=None,
    has_bias=False,
    shared_len=0,
    scale_low=120,
    scale_high=130,
    row_index=None,
):
    w_dtype = x_dtype if w_dtype is None else w_dtype
    gen = torch.Generator().manual_seed(seed)
    g = (k + 63) // 64
    if group_sizes is None:
        base, extra = divmod(m, e)
        group_sizes = [base + (1 if gi < extra else 0) for gi in range(e)]
    total_m = sum(group_sizes)
    x1 = (torch.randn((m, k), generator=gen) * 0.5).to(x_dtype)
    x2 = (torch.randn((e, k, n), generator=gen) * 0.5).to(w_dtype)
    pertoken_scale = _paired_scale((m, g, 2), gen, scale_low, scale_high)
    scale = _paired_scale((e, g, n, 2), gen, scale_low, scale_high)
    logit = torch.randn((m,), generator=gen)
    if row_index is None:
        # Round-robin destinations: with m = batch * top-k every token
        # receives exactly top-k routed rows, as in real routing.
        row_index = torch.arange(total_m, dtype=torch.int64) % batch
        if total_m < m:
            rest = torch.arange(m - total_m, dtype=torch.int64) % batch
            row_index = torch.cat([row_index, rest])
        row_index = row_index.clamp(0, batch - 1)
    bias = (
        (torch.randn((e, n), generator=gen) * 0.5).to(torch.bfloat16)
        if has_bias
        else None
    )
    shared = (
        (torch.randn((shared_len, n), generator=gen) * 0.5).to(torch.bfloat16)
        if shared_len
        else None
    )
    return {
        "x1": x1,
        "x2": x2,
        "scale": scale,
        "pertoken_scale": pertoken_scale,
        "group_sizes": group_sizes,
        "logit": logit,
        "row_index": row_index,
        "bias": bias,
        "shared": shared,
    }


# ---------------------------------------------------------------------------
# Test cases
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class _Case:
    id: str
    m: int  # routed rows (tokens x top-k, plus padding)
    k: int
    n: int
    e: int  # number of experts in x2
    batch: int  # tokens = output rows
    group_sizes: list | None = None  # None -> rows split evenly over e
    x_dtype: torch.dtype = _E4
    w_dtype: torch.dtype | None = None  # None -> same as x_dtype
    has_bias: bool = False
    shared_len: int = 0  # shared-expert rows (0 -> no shared expert)
    glt: int = 1  # group_list_type: 1 count, 0 cumsum
    seed: int = 42
    out: bool = False  # caller-allocated output, validate=False
    shuffle_rows: bool = False  # random (repeated) scatter destinations
    zero_scales: bool = False  # sprinkle E8M0 = 0x00 activation scales


_NORMAL_CASES = [
    _Case(
        "normal-e4e4-count-bias-m4096-k2048-n4096-e4-b1024",
        4096,
        2048,
        4096,
        4,
        1024,
        has_bias=True,
    ),
    _Case(
        "normal-e5e5-cumsum-m2048-k4096-n2048-e8-b512",
        2048,
        4096,
        2048,
        8,
        512,
        x_dtype=_E5,
        glt=0,
        seed=7,
    ),
    _Case(
        "normal-e4e5-shared-m2048-k4096-n2048-e8-b512",
        2048,
        4096,
        2048,
        8,
        512,
        w_dtype=_E5,
        shared_len=64,
        seed=3,
    ),
    _Case(
        "normal-out-validate-false-shuffled-m2048-k2048-n2048-e4-b512",
        2048,
        2048,
        2048,
        4,
        512,
        out=True,
        shuffle_rows=True,
        seed=13,
    ),
]

_NETWORK_CASES = [
    # Mixtral-style up projection: 1024 tokens x top-2 -> 2048 routed rows.
    _Case("net-moe-up-mixtral-m2048-k4096-n14336-e8-b1024", 2048, 4096, 14336, 8, 1024),
    # DeepSeek-style down projection (hidden 7168, intermediate 2048) with a
    # shared expert: 1024 tokens x top-8 -> 8192 routed rows.
    _Case(
        "net-moe-down-shared-m8192-k2048-n7168-e32-b1024",
        8192,
        2048,
        7168,
        32,
        1024,
        shared_len=256,
    ),
    # Decode: 8 tokens x top-8 -> 64 routed rows.
    _Case("net-decode-m64-k7168-n2048-e8-b8", 64, 7168, 2048, 8, 8),
]

_TYPICAL_CASES = [
    # ~3k M/N tails with a K tail (k not a multiple of 64).
    _Case(
        "typical-tails-m3000-k2000-n3000-e5-b1000", 3000, 2000, 3000, 5, 1000, seed=7
    ),
    # Unbalanced routing: empty experts and padding rows past the group total.
    _Case(
        "typical-unbalanced-groups-m4096-k2048-n4096-e4-b1024",
        4096,
        2048,
        4096,
        4,
        1024,
        group_sizes=[2048, 0, 1024, 0],
        seed=4,
    ),
    # E8M0 = 0x00 (2^-127) annihilates the elements it covers.
    _Case(
        "typical-zero-scales-m2048-k2048-n2048-e4-b512",
        2048,
        2048,
        2048,
        4,
        512,
        zero_scales=True,
        seed=9,
    ),
    # Routing degenerate: every expert is empty and only the shared expert
    # contributes.
    _Case(
        "typical-shared-only-m256-k2048-n4096-e2-b256",
        256,
        2048,
        4096,
        2,
        256,
        group_sizes=[0, 0],
        shared_len=64,
        seed=15,
    ),
    # M = 0 (no routed rows): y carries only the shared expert.
    _Case(
        "typical-zero-m-shared-m0-k2048-n4096-e2-b256",
        0,
        2048,
        4096,
        2,
        256,
        shared_len=64,
    ),
    # N = 0: the output has no columns.
    _Case("typical-zero-n-m512-k2048-n0-e2-b256", 512, 2048, 0, 2, 256),
    # One expert: the grouped call degenerates to a plain routed GEMM.
    _Case(
        "typical-single-expert-m4096-k2048-n4096-e1-b1024", 4096, 2048, 4096, 1, 1024
    ),
]

_PERF_CASES = [
    # Prefill down projection: 1024 tokens x top-8 -> 32768 routed rows.
    _Case(
        "perf-prefill-down-m32768-k2048-n7168-e32-b1024", 32768, 2048, 7168, 32, 1024
    ),
    # Prefill up projection: 2048 tokens x top-8 -> 16384 routed rows.
    _Case("perf-prefill-up-m16384-k7168-n2048-e32-b2048", 16384, 7168, 2048, 32, 2048),
    # Decode: 64 tokens x top-8 -> 512 routed rows over 32 experts.
    _Case("perf-decode-m512-k7168-n2048-e32-b64", 512, 7168, 2048, 32, 64),
]


# ---------------------------------------------------------------------------
# NPU precision tests
# ---------------------------------------------------------------------------


def _check_case(case: _Case) -> None:
    pytest.importorskip("torch_npu")

    row_index = None
    if case.shuffle_rows:
        gen = torch.Generator().manual_seed(11)
        row_index = torch.randint(
            0, case.batch, (case.m,), generator=gen, dtype=torch.int64
        )
    inputs = make_inputs(
        case.m,
        case.k,
        case.n,
        case.e,
        case.batch,
        case.group_sizes,
        seed=case.seed,
        x_dtype=case.x_dtype,
        w_dtype=case.w_dtype,
        has_bias=case.has_bias,
        shared_len=case.shared_len,
        row_index=row_index,
    )
    if case.zero_scales:
        gen = torch.Generator().manual_seed(9)
        g = (case.k + 63) // 64
        ps = torch.randint(120, 136, (case.m, g, 2), generator=gen, dtype=torch.int16)
        ps = ps.to(torch.uint8)
        ps[::8, 0, 0] = 0
        ps[::16, 1, 1] = 0
        inputs["pertoken_scale"] = ps
        inputs["scale"] = _paired_scale((case.e, g, case.n, 2), gen, 120, 132)

    group_sizes = inputs["group_sizes"]
    if case.glt == 0:
        group_list = torch.tensor(
            [sum(group_sizes[: i + 1]) for i in range(len(group_sizes))],
            dtype=torch.int64,
        )
    else:
        group_list = torch.tensor(group_sizes, dtype=torch.int64)

    has_shared = inputs["shared"] is not None
    shared_weight = 1.5 if has_shared else 1.0
    shared_offset = 16 if case.shared_len else 0
    kwargs = {"batch_size": case.batch, "validate": not case.out}
    if inputs["bias"] is not None:
        kwargs["bias"] = inputs["bias"].npu()
    if has_shared:
        kwargs["shared_input"] = inputs["shared"].npu()
        kwargs["shared_input_weight"] = shared_weight
        kwargs["shared_input_offset"] = shared_offset
    if case.out:
        kwargs["out"] = torch.zeros(case.batch, case.n, dtype=torch.float32).npu()

    got = grouped_matmul_finalize_routing(
        inputs["x1"].npu(),
        inputs["x2"].npu(),
        inputs["scale"].npu(),
        inputs["pertoken_scale"].npu(),
        group_list.npu(),
        inputs["logit"].npu(),
        inputs["row_index"].npu(),
        group_list_type=case.glt,
        **kwargs,
    )
    torch.npu.synchronize()
    assert tuple(got.shape) == (case.batch, case.n), (
        f"{case.id}: shape {tuple(got.shape)} != {(case.batch, case.n)}"
    )
    if case.out:
        assert got is kwargs["out"], (
            f"{case.id}: wrapper must return the provided out tensor"
        )

    want = golden(
        inputs["x1"],
        inputs["x2"],
        inputs["scale"],
        inputs["pertoken_scale"],
        inputs["group_sizes"],
        inputs["logit"],
        inputs["row_index"],
        case.batch,
        bias=inputs["bias"],
        shared=inputs["shared"],
        shared_weight=shared_weight,
        shared_offset=shared_offset,
    )
    assert torch.allclose(got.cpu(), want, rtol=_RTOL, atol=_ATOL), (
        f"{case.id}: maxdiff={(got.cpu() - want).abs().max().item()}"
    )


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
