# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Precision tests for the batch_matmul wrapper (stride-derived layouts).

Formula:  C[c_batch, M, N] = A[a_batch, M, K] @ B[b_batch, N, K]^T (+ bias),
          c_batch = broadcast(a_batch, b_batch), K always last, ranks 2..6.

Every case is positive (an input the operator is specified to accept) and
is shaped after real usage; each carries a distinct feature or tiling
regime on top of a realistic workload.  Shape triples in ids are MxKxN.

  normal   dtype x bias x storage-layout matrix on regular shapes, including
           the two short-N pad contracts (bias present / 4-byte dtype with a
           (K, N) b storage)
  network  shapes taken from transformer networks: GQA QK^T (5-D batch
            broadcast), batched MHA scores with a per-(sequence, head) key
            bias (rank 4, multi-dim per-batch bias), attention PV (K-major b
            view), FFN linear (3-D x 2-D shared weight + bias), linear
            weight gradient (both operands as K-major views) and multi-LoRA
            (2-D x 3-D, a-side broadcast)
  typical  plain 2-D linear layer, rank-6 batch broadcast on both sides,
            degenerate shapes (M = 0, K = 0 with and without bias) and
            ~1k-scale unaligned tails: M/N tails with K = 4*k_l1 + 1 (fp16),
            the fp32 K tail in the K%16 in [1..8] domain (zero-filled only
            to c0 = 8), and K tails on K-major operands (b-side fp32 /
            a-side fp16, GM zero pad)
  perf     the README performance-table shapes (marker=slow)

Run:  python3 -m pytest test/matmul/batch_matmul/ -v
"""

from __future__ import annotations

import dataclasses
import logging
import os
import sys

import numpy as np
import pytest
import torch
from ml_dtypes import bfloat16

sys.path.insert(
    0,
    os.path.join(
        os.path.dirname(__file__), "..", "..", "..", "samples", "matmul", "batch_matmul"
    ),
)

from batch_matmul import batch_matmul


# ---------------------------------------------------------------------------
# Test cases
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class _Case:
    id: str
    batch_shape_a: tuple  # leading batch dims of a, () = rank 2
    m: int
    k: int
    n: int
    dtype: torch.dtype = torch.float16
    batch_shape_b: tuple | None = None  # None -> same as batch_shape_a
    a_k_major: bool = False  # logical a [*a,M,K] as a view of (K,M) storage
    b_k_major: bool = False  # logical b [*b,N,K] as a view of (K,N) storage
    bias: str | None = None  # None | "shared" [N] | "per_batch" [*c,N]
    bias_input_dtype: bool = False
    hf32: bool = False
    a_2d: bool = False  # squeeze a to 2-D before the call (batch_shape_a must be (1,))
    b_2d: bool = False  # squeeze b to 2-D before the call (batch_shape_b must be (1,))


# ---- normal: dtype x bias x storage layout on regular shapes ----
_NORMAL_CASES = [
    _Case(
        "normal-fp16-b4-1024x1024x1024-shared-bias",
        (4,),
        1024,
        1024,
        1024,
        bias="shared",
    ),
    _Case(
        "normal-bf16-b8-512x1024x512-perbatch-bias",
        (8,),
        512,
        1024,
        512,
        dtype=torch.bfloat16,
        bias="per_batch",
    ),
    # 200-class head: one short N tile, not 16-aligned -> host pads N to base_n
    _Case(
        "normal-fp16-b8-2048x1024x200-short-n-bias",
        (8,),
        2048,
        1024,
        200,
        bias="shared",
        bias_input_dtype=True,
    ),
    # fp32 exact with a (K, N) weight: the 4-byte short-N pad contract
    _Case(
        "normal-fp32-b4-2048x1024x200-kmajor-short-n",
        (4,),
        2048,
        1024,
        200,
        dtype=torch.float32,
        b_k_major=True,
    ),
]

# ---- network: shapes taken from transformer networks ----
_NETWORK_CASES = [
    # GQA QK^T (Llama-3-8B heads: 32 q = 8 kv x 4 group, D=128):
    # Q [1, 8, 4, S, D] x K [1, 8, 1, S, D] -> [1, 8, 4, S, S]
    _Case(
        "net-gqa-qk-bf16-h8-g4-s1024-d128",
        (1, 8, 4),
        1024,
        128,
        1024,
        dtype=torch.bfloat16,
        batch_shape_b=(1, 8, 1),
    ),
    # attention PV: P [B*H, S, S] x V^T with V [B*H, S, D] as a K-major view
    _Case("net-attn-pv-fp16-b32-s1024-d128", (32,), 1024, 1024, 128, b_k_major=True),
    # FFN linear (GPT-2-XL fc, H=2048): x [B, S, H] x shared 2-D weight + bias
    _Case(
        "net-ffn-linear-fp16-b4-s512-h2048-bias",
        (4,),
        512,
        2048,
        2048,
        batch_shape_b=(1,),
        b_2d=True,
        bias="shared",
    ),
    # weight gradient dW = dY^T @ X per micro-batch (Linear 1024 -> 2048):
    # both operands are K-major views of the saved dY / X tensors
    _Case(
        "net-linear-wgrad-bf16-b4-1024-2048-kmajor",
        (4,),
        2048,
        1024,
        1024,
        dtype=torch.bfloat16,
        a_k_major=True,
        b_k_major=True,
    ),
    # multi-LoRA: shared 2-D x [T, H] x per-adapter A [E, r, H]
    _Case(
        "net-multilora-a-bf16-e8-t2048-h4096-r64",
        (1,),
        2048,
        4096,
        64,
        dtype=torch.bfloat16,
        batch_shape_b=(8,),
        a_2d=True,
    ),
    # batched MHA scores: Q, K [B, H, S, D] (rank 4) with a per-(sequence,
    # head) key-position bias [*c_batch, N]
    _Case(
        "net-mha-qk-bf16-b4-h8-s1024-d128-perbatch-bias",
        (4, 8),
        1024,
        128,
        1024,
        dtype=torch.bfloat16,
        bias="per_batch",
    ),
]

# ---- typical: classic call forms and common unaligned tails ----
_TYPICAL_CASES = [
    # plain linear layer through the wrapper (both inputs 2-D -> 2-D output)
    _Case(
        "typical-2d-linear-fp16-2048x2048x2048-bias",
        (1,),
        2048,
        2048,
        2048,
        a_2d=True,
        b_2d=True,
        bias="shared",
    ),
    # ~1k M/N tails with K = 4*k_l1 + 1: the last L1 segment carries one valid K
    _Case("typical-tails-fp16-b4-1000x1025x1000", (4,), 1000, 1025, 1000),
    # fp32 with K % 16 in [1..8]: the nd2nz zero fill stops at ceil8(K) while
    # the 16-granular L0 block used to read past it
    _Case(
        "typical-tails-fp32-b4-1000x1000x1000",
        (4,),
        1000,
        1000,
        1000,
        dtype=torch.float32,
    ),
    # K-major weight / activation with a K tail: the wrapper zero-pads the
    # operands up to the base_k-multiple K-loop bound
    _Case(
        "typical-tails-fp32-b4-1000x1000x1000-bkmajor",
        (4,),
        1000,
        1000,
        1000,
        dtype=torch.float32,
        b_k_major=True,
    ),
    _Case(
        "typical-tails-fp16-b4-1000x1000x1000-akmajor",
        (4,),
        1000,
        1000,
        1000,
        a_k_major=True,
    ),
    # rank 6: four batch dims with a size-1 dim broadcast on each side
    # (a batch (2, 1, 2, 1) x b batch (1, 4, 1, 2) -> c batch (2, 4, 2, 2))
    _Case(
        "typical-rank6-bcast-fp16-2x1x2x1-1x4x1x2-512x128x512",
        (2, 1, 2, 1),
        512,
        128,
        512,
        batch_shape_b=(1, 4, 1, 2),
    ),
    # degenerate shapes resolved on the host: an empty M axis, and K = 0
    # with the bias broadcast (torch baddbmm semantics) or without it
    _Case("typical-degenerate-zero-m-fp16-b4-0x1024x512", (4,), 0, 1024, 512),
    _Case(
        "typical-degenerate-k0-bias-fp16-b4-512x0x512",
        (4,),
        512,
        0,
        512,
        bias="shared",
    ),
    _Case("typical-degenerate-k0-fp16-b4-512x0x512", (4,), 512, 0, 512),
]

# ---- perf: the README performance-table shapes ----
_PERF_CASES = [
    _Case("perf-fp16-b1-4096x4096x4096", (1,), 4096, 4096, 4096),
    _Case("perf-fp16-b32-128x128x128", (32,), 128, 128, 128),
    _Case("perf-fp32-b4-1024x1024x1024", (4,), 1024, 1024, 1024, dtype=torch.float32),
    _Case(
        "perf-hf32-b4-1024x1024x1024",
        (4,),
        1024,
        1024,
        1024,
        dtype=torch.float32,
        hf32=True,
    ),
]


# ---------------------------------------------------------------------------
# Golden kit (CPU, independent of the NPU implementation)
# ---------------------------------------------------------------------------


def _batch_shape_b(case: _Case) -> tuple:
    return case.batch_shape_b if case.batch_shape_b is not None else case.batch_shape_a


def make_inputs(case: _Case) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Deterministic logical a [*a,M,K] / b [*b,N,K] (+ bias)."""
    gen = torch.Generator(device="cpu").manual_seed(42)
    shape_b = _batch_shape_b(case)
    if case.a_k_major:
        a = torch.randn(
            (*case.batch_shape_a, case.k, case.m), generator=gen, dtype=case.dtype
        ).transpose(-1, -2)
    else:
        a = torch.randn(
            (*case.batch_shape_a, case.m, case.k), generator=gen, dtype=case.dtype
        )
    if case.b_k_major:
        b = torch.randn(
            (*shape_b, case.k, case.n), generator=gen, dtype=case.dtype
        ).transpose(-1, -2)
    else:
        b = torch.randn((*shape_b, case.n, case.k), generator=gen, dtype=case.dtype)
    bias = None
    if case.bias == "shared":
        bdtype = case.dtype if case.bias_input_dtype else torch.float32
        bias = torch.randn(case.n, generator=gen, dtype=bdtype) * 2.0
    elif case.bias == "per_batch":
        c_batch = torch.broadcast_shapes(case.batch_shape_a, shape_b)
        bias = torch.randn(*c_batch, case.n, generator=gen, dtype=case.dtype) * 2.0
    return a, b, bias


def torch_tensor_to_numpy(tensor: torch.Tensor) -> np.ndarray:
    """Convert a (possibly bfloat16) torch tensor to numpy (logical order)."""
    tensor = tensor.detach().cpu().contiguous()
    if tensor.dtype == torch.bfloat16:
        return tensor.view(torch.int16).numpy().view(bfloat16)
    return tensor.numpy()


def bmm_golden(
    case: _Case, a: torch.Tensor, b: torch.Tensor, bias: torch.Tensor | None
) -> np.ndarray:
    """CPU golden: fp32 upcast -> np.matmul (batch broadcast) -> cast back."""
    a_np = torch_tensor_to_numpy(a).astype(np.float32)
    b_np = torch_tensor_to_numpy(b).astype(np.float32)
    g = np.matmul(a_np, np.swapaxes(b_np, -1, -2))
    if bias is not None:
        bias_np = torch_tensor_to_numpy(bias).astype(np.float32)
        g = g + bias_np.reshape(
            *bias_np.shape[:-1], *((1,) * (g.ndim - bias_np.ndim)), -1
        )
    if case.dtype == torch.float16:
        return g.astype(np.float16)
    if case.dtype == torch.bfloat16:
        return g.astype(bfloat16)
    return g


_DEFAULT_ATOL = 1e-8
# dtype -> (rtol, ptol, atol).  fp32 rtol covers NPU-vs-BLAS accumulation
# reassociation noise (~K * eps); the compute itself is exact fp32.
_DTYPE_TOLERANCES = {
    torch.float16: (0.001, 0.001, 1e-8),
    torch.bfloat16: (0.001, 0.001, 1e-8),
    torch.float32: (3e-4, 3e-3, 1e-6),
}
_DEFAULT_TOLERANCES = (0.0001, 0.0001, 1e-8)
# HF32 fast mode: TF32-tier operand truncation (~2^-11 per operand).
# Scale-normalized error stays ~3e-4; element-wise rel can reach ~1e-2 on
# long-K cancellation-heavy sums.
_HF32_TOLERANCES = (1e-2, 5e-2, 1e-3)


def _normalize_compare_dtype(array: np.ndarray) -> np.ndarray:
    """Promote bfloat16 to float32 so numpy comparison primitives accept it."""
    if (
        hasattr(array, "dtype")
        and hasattr(array.dtype, "name")
        and array.dtype.name == "bfloat16"
    ):
        return array.astype("float32", copy=False)
    return array


def assert_isclose(actual: np.ndarray, golden: np.ndarray, tolerances: tuple) -> None:
    """Precision-tolerant comparison: allows a small fraction (ptol) of mismatches."""
    actual = actual.reshape(-1)
    golden = golden.reshape(-1)
    if actual.size != golden.size:
        raise AssertionError(
            f"Output size mismatch: actual={actual.size}, golden={golden.size}"
        )

    rtol, ptol, atol = tolerances
    actual = _normalize_compare_dtype(actual)
    golden = _normalize_compare_dtype(golden)

    diff_results = np.isclose(actual, golden, rtol=rtol, atol=atol, equal_nan=True)
    diff_indices = np.where(~diff_results)[0]
    precision = (golden.size - diff_indices.size) / golden.size
    if (1 - precision) <= ptol:
        return

    first = int(diff_indices[0]) if diff_indices.size else 0
    raise AssertionError(
        f"batch_matmul mismatch: "
        f"precision={precision * 100:.6f}%, "
        f"failed_ratio={1 - precision:.6e}, ptol={ptol:.6e}, "
        f"rtol={rtol:.6e}, atol={atol:.6e}, first_index={first}, "
        f"actual={actual[first]}, golden={golden[first]}"
    )


# ---------------------------------------------------------------------------
# NPU precision tests
# ---------------------------------------------------------------------------


def _check_case(case: _Case) -> None:
    pytest.importorskip("torch_npu")

    a, b, bias = make_inputs(case)
    if case.a_2d:
        a = a[0]
    if case.b_2d:
        b = b[0]

    c_npu = batch_matmul(
        a.npu(),
        b.npu(),
        bias=(bias.npu() if bias is not None else None),
        hf32=case.hf32,
    )
    torch.npu.synchronize()

    expect_shape = torch.broadcast_shapes(case.batch_shape_a, _batch_shape_b(case)) + (
        case.m,
        case.n,
    )
    if case.a_2d and case.b_2d:
        expect_shape = expect_shape[1:]
    assert tuple(c_npu.shape) == expect_shape, (
        f"{case.id}: shape {tuple(c_npu.shape)} != {expect_shape}"
    )

    golden = bmm_golden(case, a, b, bias)
    if c_npu.numel() == 0:
        # Degenerate shape: only the output shape is defined.
        assert tuple(golden.shape) == tuple(c_npu.shape), case.id
        return
    tolerances = (
        _HF32_TOLERANCES
        if case.hf32
        else _DTYPE_TOLERANCES.get(case.dtype, _DEFAULT_TOLERANCES)
    )
    try:
        assert_isclose(torch_tensor_to_numpy(c_npu.cpu()), golden, tolerances)
    except AssertionError as e:
        raise AssertionError(f"{case.id}: {e}") from None

    max_err = float(
        np.abs(
            _normalize_compare_dtype(torch_tensor_to_numpy(c_npu)).astype(np.float32)
            - _normalize_compare_dtype(golden).astype(np.float32)
        ).max()
    )
    logging.info(
        "batch_matmul (%s, dtype=%s, bias=%s, hf32=%s) max|err|=%.4e finished!",
        case.id,
        case.dtype,
        case.bias,
        case.hf32,
        max_err,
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
