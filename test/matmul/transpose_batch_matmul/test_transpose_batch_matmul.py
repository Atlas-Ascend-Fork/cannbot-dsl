# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Precision tests for transpose_batch_mat_mul.

r[b, m, n] = sum_k A[b, m, k] * Bmat[b, k, n] with A = x1.permute(perm_x1)
and Bmat = x2.permute(perm_x2); the result is stored under perm_y=[1, 0, 2]
(out[m, b, n] for bsf=1, out[s, m, j*N+n] = r[s*inner+j, m, n] with
inner = B/bsf for bsf>1).

Every case is positive (an input the operator is specified to accept) and
is shaped after real usage.  Shape triples in ids are MxKxN; perm tags are
bmm/trans for perm_x1 and kmaj/nmaj for perm_x2.

  normal   the feature matrix on regular shapes: all four perm
           combinations, fp16/bf16/fp32/HF32, bsf = B and bsf = 2, the
           out= preallocated output, and the WeightNZ 5-D panel on plain
           ND storage (format bridge)
  network  shapes taken from transformer networks: MHA QK^T with a
           token-major Q (skip-read), attention PV (x2 as a canonical
           transpose view), per-expert WeightNZ weights (3-D FRACTAL_NZ and
           the 5-D panel on an NZ allocation), and multi-LoRA B matrices
           (rank-sized K = one L0 K block)
  typical  a deep batch of small matrices, ~1k-scale tails with
           K = 4*k_l1 + 1, and the fp32 K%16 in [1..8] tail on both x2
           layouts
  perf     large GEMM / batch-heavy / long-K shapes and the HF32 round-away
           mode (cube_math_type = 3) (marker=slow)

Tolerances: element-wise isclose(rtol, atol) against the dtype-cast golden
with a ptol mismatch-fraction allowance.

Run:  source /usr/local/Ascend/ascend-toolkit/set_env.sh
      python3 -m pytest test/matmul/transpose_batch_matmul/ -v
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
        "transpose_batch_matmul",
    ),
)

from transpose_batch_matmul import transpose_batch_mat_mul  # noqa: E402

_PERM_A_BMM = (0, 1, 2)
_PERM_A_TRANS = (1, 0, 2)
_PERM_B_KMAJ = (0, 1, 2)
_PERM_B_NMAJ = (0, 2, 1)


# ---------------------------------------------------------------------------
# Golden kit (CPU, independent of the NPU implementation)
# ---------------------------------------------------------------------------


def tbmm_golden(x1, x2, perm_x1, perm_x2, bsf):
    """Independent CPU reference.

    r[b, m, n] = sum_k A[b, m, k] * Bmat[b, k, n] with A = x1.permute(perm_x1)
    and Bmat = x2.permute(perm_x2); the output is stored under permY=[1, 0, 2]
    (out[m, b, n] for bsf=1; out[s, m, j*N+n] = r[s*inner+j, m, n] for bsf>1).
    fp32 upcast throughout; the caller casts to the output dtype.
    """
    a = x1.float().permute(*perm_x1)  # (B, M, K)
    bmat = x2.float().permute(*perm_x2)  # (B, K, N)
    bsz, m, _ = a.shape
    n = bmat.shape[2]
    r = torch.einsum("bmk,bkn->bmn", a, bmat)  # (B, M, N)
    if bsf == 1:
        return r.transpose(0, 1).contiguous()  # (M, B, N)
    inner = bsz // bsf
    out = torch.empty(bsf, m, inner * n, dtype=r.dtype)
    for s in range(bsf):
        for j in range(inner):
            out[s, :, j * n : (j + 1) * n] = r[s * inner + j]
    return out  # (bsf, M, inner*N)


# dtype/mode -> (rtol, ptol, atol).  Observed mismatch fractions:
# fp16 <= 2.4e-4, bf16 <= 1.4e-4, fp32 <= 7.8e-5, HF32 <= 1.46e-2 —
# i.e. 4x/7x/38x/3.4x headroom under the ptol gates.
_TOL_FP16 = (1e-3, 1e-3, 1e-8)
_TOL_BF16 = (1e-3, 1e-3, 1e-8)
_TOL_FP32 = (3e-4, 3e-3, 1e-6)
_TOL_HF32 = (1e-2, 5e-2, 1e-3)


def _tolerances(dtype, cube_math_type):
    if dtype == torch.float32 and cube_math_type in (2, 3):
        return _TOL_HF32
    if dtype == torch.float32:
        return _TOL_FP32
    return _TOL_FP16 if dtype == torch.float16 else _TOL_BF16


def assert_isclose(actual, golden, tolerances, ctx):
    """Precision-tolerant comparison allowing a ptol mismatch fraction."""
    rtol, ptol, atol = tolerances
    a = actual.detach().cpu().float().reshape(-1)
    g = golden.detach().cpu().float().reshape(-1)
    if a.numel() != g.numel():
        raise AssertionError(
            f"{ctx}: output size mismatch actual={a.numel()} golden={g.numel()}"
        )
    close = torch.isclose(a, g, rtol=rtol, atol=atol, equal_nan=False)
    fail_ratio = 1.0 - close.float().mean().item()
    if bool(torch.isnan(a).any()):
        raise AssertionError(f"{ctx}: NaN in NPU output")
    if fail_ratio > ptol:
        bad = (~close).nonzero(as_tuple=False)
        first = int(bad[0]) if bad.numel() else 0
        raise AssertionError(
            f"{ctx}: fail_ratio={fail_ratio:.3e} > ptol={ptol:.3e} "
            f"(rtol={rtol:.1e}, atol={atol:.1e}); first flat index {first}: "
            f"actual={a[first].item():.6g} golden={g[first].item():.6g}"
        )


def make_nd_inputs(b, m, n, k, dtype, perm_x1, perm_x2, seed=0):
    """Deterministic physical-layout operands for the given perms.

    Returns (x1, x2_phys, x2_logical) on CPU; x2_logical is the pre-permute
    (B, K, N) tensor the golden consumes (Bmat = x2_logical for kmaj, its
    transpose for nmaj).
    """
    gen = torch.Generator(device="cpu").manual_seed(seed)
    if perm_x1 == _PERM_A_TRANS:
        x1 = torch.randn(m, b, k, generator=gen, dtype=dtype)  # (M, B, K)
    else:
        x1 = torch.randn(b, m, k, generator=gen, dtype=dtype)  # (B, M, K)
    x2_logical = torch.randn(b, k, n, generator=gen, dtype=dtype)  # (B, K, N)
    if perm_x2 == _PERM_B_NMAJ:
        x2_phys = x2_logical.transpose(-1, -2).contiguous()  # (B, N, K)
    else:
        x2_phys = x2_logical  # (B, K, N)
    return x1, x2_phys, x2_logical


# ---------------------------------------------------------------------------
# Test cases
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class _Case:
    id: str
    b: int
    m: int
    k: int
    n: int
    dtype: torch.dtype = torch.float16
    perm_x1: tuple = _PERM_A_BMM
    perm_x2: tuple = _PERM_B_KMAJ
    bsf: int = 1  # batch_split_factor
    cube_math_type: int = 0  # 0 KEEP_DTYPE, 2 HF32 (fp32 only)
    out: bool = False  # write into a caller-allocated buffer
    # nd: x2 physical per make_nd_inputs; nd-transpose-view: nmaj x2 as a
    # canonical transpose(-1,-2) view of (B, K, N) storage; nz-*: WeightNZ
    # x2 (3-D FRACTAL_NZ / 5-D panel on an NZ allocation / 5-D panel on
    # plain ND storage).
    x2_view: str = "nd"


_NORMAL_CASES = [
    _Case("normal-fp16-b8-512x1024x512-bmm-kmaj-bsf8", 8, 512, 1024, 512, bsf=8),
    _Case(
        "normal-bf16-b4-1024x1024x512-trans-nmaj-out",
        4,
        1024,
        1024,
        512,
        dtype=torch.bfloat16,
        perm_x1=_PERM_A_TRANS,
        perm_x2=_PERM_B_NMAJ,
        out=True,
    ),
    _Case(
        "normal-fp32-b4-1024cube-bmm-nmaj",
        4,
        1024,
        1024,
        1024,
        dtype=torch.float32,
        perm_x2=_PERM_B_NMAJ,
    ),
    _Case(
        "normal-hf32-b4-1024cube-trans-kmaj",
        4,
        1024,
        1024,
        1024,
        dtype=torch.float32,
        perm_x1=_PERM_A_TRANS,
        cube_math_type=2,
    ),
    _Case(
        "normal-fp16-b8-1024x512x256-trans-kmaj-bsf2",
        8,
        1024,
        512,
        256,
        perm_x1=_PERM_A_TRANS,
        bsf=2,
    ),
    _Case(
        "normal-fp16-b4-512cube-nz-plain-panel",
        4,
        512,
        512,
        512,
        perm_x1=_PERM_A_TRANS,
        x2_view="nz-plain-panel",
    ),
]

_NETWORK_CASES = [
    # MHA scores with a token-major Q: x1 (S, H, D) is read with an H*D
    # row stride, x2 = K (H, S, D), out (S, H, S).
    _Case(
        "net-mha-qk-bf16-h32-s1024-d128-trans-nmaj",
        32,
        1024,
        128,
        1024,
        dtype=torch.bfloat16,
        perm_x1=_PERM_A_TRANS,
        perm_x2=_PERM_B_NMAJ,
    ),
    # attention PV: x1 = P (H, S, S), x2 = V (H, S, D) passed as a canonical
    # transpose view; out (S, H, D).
    _Case(
        "net-attn-pv-fp16-h32-s1024-d128-transpose-view",
        32,
        1024,
        1024,
        128,
        perm_x2=_PERM_B_NMAJ,
        x2_view="nd-transpose-view",
    ),
    # per-expert WeightNZ weights (hidden 4096 -> 1024) on 2048 tokens.
    _Case(
        "net-nz-weight-fp16-e8-t2048-k4096-n1024",
        8,
        2048,
        4096,
        1024,
        perm_x1=_PERM_A_TRANS,
        x2_view="nz-3d",
    ),
    _Case(
        "net-nz-panel-bf16-e8-t2048-k4096-n1024",
        8,
        2048,
        4096,
        1024,
        dtype=torch.bfloat16,
        perm_x1=_PERM_A_TRANS,
        x2_view="nz-panel",
    ),
    # multi-LoRA B matrices (rank 64 -> 1024) on 1024 tokens: the rank-sized
    # K loads as a single L0 K block.
    _Case(
        "net-lora-b-fp16-e8-t1024-r64-n1024",
        8,
        1024,
        64,
        1024,
        perm_x2=_PERM_B_NMAJ,
    ),
]

_TYPICAL_CASES = [
    _Case("typical-deep-batch-fp16-b128-128cube", 128, 128, 128, 128),
    # ~1k M/N tails with K = 4*k_l1 + 1: the last L1 segment carries one
    # valid K element.
    _Case(
        "typical-tails-fp16-b2-1000x1025x1000-nmaj",
        2,
        1000,
        1025,
        1000,
        perm_x2=_PERM_B_NMAJ,
    ),
    # fp32 K%16 in [1..8]: the nd2nz zero fill stops at ceil8(K); both x2
    # layouts (N-major ND and K-major with its GM zero pad).
    _Case(
        "typical-tails-fp32-b2-1000cube-nmaj",
        2,
        1000,
        1000,
        1000,
        dtype=torch.float32,
        perm_x2=_PERM_B_NMAJ,
    ),
    _Case(
        "typical-tails-fp32-b2-1000cube-kmaj",
        2,
        1000,
        1000,
        1000,
        dtype=torch.float32,
    ),
    _Case("typical-single-m-tile-m-tail-fp16-b2-1x128x128", 2, 1, 128, 128),
    _Case("typical-single-m-tile-mn-tail-fp16-b2-17x16x8", 2, 17, 16, 8),
]

_PERF_CASES = [
    _Case("perf-fp16-b1-4096cube", 1, 4096, 4096, 4096),
    _Case("perf-fp16-b32-512cube", 32, 512, 512, 512),
    _Case("perf-fp16-b4-1024x16384x1024-long-k", 4, 1024, 16384, 1024),
    _Case(
        "perf-hf32-round-away-b4-2048cube",
        4,
        2048,
        2048,
        2048,
        dtype=torch.float32,
        cube_math_type=3,
    ),
]


# ---------------------------------------------------------------------------
# NPU precision tests
# ---------------------------------------------------------------------------


def _check_case(case: _Case) -> None:
    pytest.importorskip("torch_npu")
    import torch_npu  # noqa: F401, PLC0415

    b, m, n, k = case.b, case.m, case.n, case.k
    x1, x2_phys, x2_logical = make_nd_inputs(
        b, m, n, k, case.dtype, case.perm_x1, case.perm_x2
    )
    # x2_golden is the tensor the golden permutes with perm_x2 (Bmat =
    # x2_golden.permute(perm_x2)): the physical x2 for ND, the logical
    # (B, K, N) tensor for WeightNZ (perm_x2 is kmaj there).
    x2_format = "nd"
    x2_golden = x2_phys
    if case.x2_view == "nd-transpose-view":
        x2_golden = x2_logical.transpose(-1, -2)
        x2_npu = x2_golden.npu()
    elif case.x2_view == "nz-3d":
        x2_format = "nz"
        x2_golden = x2_logical
        x2_npu = torch_npu.npu_format_cast(x2_logical.npu(), 29)
    elif case.x2_view == "nz-panel":
        x2_format = "nz"
        x2_golden = x2_logical
        nz = torch_npu.npu_format_cast(x2_logical.npu(), 29)
        x2_npu = nz.view(b, n // 16, k // 16, 16, 16)
    elif case.x2_view == "nz-plain-panel":
        x2_format = "nz"
        x2_golden = x2_logical
        x2_npu = (
            x2_logical.reshape(b, k // 16, 16, n // 16, 16)
            .permute(0, 3, 1, 2, 4)
            .contiguous()
            .npu()
        )
    else:
        x2_npu = x2_phys.npu()

    out = None
    if case.out:
        out_shape = (m, b, n) if case.bsf == 1 else (case.bsf, m, (b // case.bsf) * n)
        out = torch.full(out_shape, float("nan"), dtype=case.dtype).npu()

    got = transpose_batch_mat_mul(
        x1.npu(),
        x2_npu,
        perm_x1=case.perm_x1,
        perm_x2=case.perm_x2,
        cube_math_type=case.cube_math_type,
        batch_split_factor=case.bsf,
        out=out,
        x2_format=x2_format,
    )
    torch.npu.synchronize()
    ref = tbmm_golden(x1, x2_golden, case.perm_x1, case.perm_x2, case.bsf)
    if case.dtype != torch.float32:
        ref = ref.to(case.dtype)
    assert tuple(got.shape) == tuple(ref.shape), (
        f"{case.id}: shape {tuple(got.shape)} != golden {tuple(ref.shape)}"
    )
    assert_isclose(got, ref, _tolerances(case.dtype, case.cube_math_type), case.id)
    if out is not None:
        assert got is out, f"{case.id}: wrapper must return the provided out tensor"
        assert not bool(torch.isnan(got.cpu().float()).any()), (
            f"{case.id}: out= buffer not fully overwritten"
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
