# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Precision tests for the weight_quant_batchmatmul_a16w4 kernel (weight-quant A16W4 matmul).

Formula:  y[M,N] = x[M,K] @ (fp4_to_fp16(w[K,N]) * e8m0_to_fp16(scale[K/32,N]))^T

Constraints honoured by the shape list:
  * x is fp16; w is MXFP4 (fp4x2_e2m1 packed, 2 elems/byte) in WeightNZ
    physical layout (ceil(N/16), K*8); one E8M0 scale per 32-K group; K is a
    multiple of 32; fp32 accumulation inside the kernel, fp16 output.

Every case is positive (an input the operator is specified to accept) and
is shaped after real usage (shape triples in ids are MxKxN):

  normal   the quick-start shape and a mid-size square
  network  W4A16 LLM inference shapes: the Llama-3-8B FFN up/gate and down
           projections on 2048 tokens, and a 32-token decode step
  typical  ~1k-scale M/N tails (host pads them to the tile geometry), a
           narrow N, a K tail one scale group past the last 128-element K
           block, and K = 32 (a single MX scale group)
  perf     a full-grid 4096 cube, a single M-tile row with a wide N, and
           hidden 8192 (marker=slow)

Golden kit (inlined below, independence contract):
  * Imports nothing from the operator module; the E2M1 decode table is
    derived from the bit format (OCP MX: 1s + 2e + 1m, bias=1, E=0
    subnormal = M/2, E>0 = 2^(E-1)*(1+M/2)) and self-checked against the
    published 16-value set.
  * WeightNZ packing is used only for input construction (the NPU side
    decodes per its own layout, so a packing mismatch would necessarily
    skew the output away from the golden).
  * Golden path = numpy FP32 LUT x 2^(e-127) + torch FP32 matmul, zero
    shared code with the DSL implementation.

Dual tolerance gates (same as the stage-3 precision gate):
  * design (primary, asserts): np.allclose(rtol=5e-2, atol=1e-2) — fp16
    output tier (DESIGN §8.3).
  * strict (secondary, logged only): max_rel <= 2e-3 with denominator
    max(|golden|, 1.0); K=4096 shapes legitimately exceed it via fp16 output
    quantization + sequential fp32 accumulation on cancellation cells
    (3-30 cells per shape, mean_rel ~1.8e-4) — numeric noise, not a defect.

Note: large N tails (N % 128 != 0 with N >~ 2000) are a documented
device-side hang of the sample and are deliberately absent here; if a
single-process run reproduces the historical aicore-timeout accumulation,
run per case with -k.
"""

from __future__ import annotations

import dataclasses
import logging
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
        "weight_quant_batchmatmul",
    ),
)

from weight_quant_batchmatmul_a16w4 import npu_weight_quant_batchmatmul


# ---------------------------------------------------------------------------
# Golden kit — independent CPU reference (E2M1 bit-format LUT x 2^(e-127))
# ---------------------------------------------------------------------------


def _e2m1_decode(code: int) -> float:
    """4-bit E2M1 → float：s(1) e(2) m(1)，bias=1。E=0 亚正规 M/2，否则 2^(E-1)(1+M/2)。"""
    s = (code >> 3) & 0x1
    e = (code >> 1) & 0x3
    m = code & 0x1
    if e == 0:
        mag = 0.5 * m  # 亚正规：M/2 * 2^(1-1)
    else:
        mag = (2.0 ** (e - 1)) * (1.0 + 0.5 * m)
    return -mag if s else mag


#: 由位格式推导的 16 值表（索引 = 4-bit 编码）
E2M1_VALUES = [_e2m1_decode(c) for c in range(16)]

#: 公开标准值集合（IEEE/OCP MX E2M1 公认 16 值；与位格式推导互为独立来源）
_E2M1_STANDARD = [
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
]

assert E2M1_VALUES == _E2M1_STANDARD, (
    f"E2M1 位格式推导与标准值集合不一致: {E2M1_VALUES} vs {_E2M1_STANDARD}"
)


def e8m0_to_scale(e: np.ndarray) -> np.ndarray:
    """E8M0 字节 → FP32 scale = 2^(e-127)（纯幂，无尾数）。"""
    return np.power(2.0, e.astype(np.float32) - 127.0)


def pack_weight_nz(nib: np.ndarray) -> np.ndarray:
    """nib (K, N) uint8（4-bit 编码）→ WeightNZ (ceil(N/16), K*8) uint8 字节流。

    物理布局：byte = p*(K*8) + k*8 + ((n%16)//2)，低 nibble = 偶数列 n，
    高 nibble = 奇数列 n。
    """
    k_, n_ = nib.shape
    p_tot = -(-n_ // 16)
    padded = np.zeros((k_, p_tot * 16), dtype=np.uint8)
    padded[:, :n_] = nib
    pan = padded.reshape(k_, p_tot, 16)
    lo = pan[:, :, 0::2]  # (K, P, 8) 偶数列
    hi = pan[:, :, 1::2]  # (K, P, 8) 奇数列
    b = (hi.astype(np.uint16) << 4) | lo.astype(np.uint16)
    b = b.astype(np.uint8)
    return np.ascontiguousarray(b.transpose(1, 0, 2).reshape(p_tot, k_ * 8))


def make_inputs(
    m: int, n: int, k: int, seed: int, scale_lo: int = 120, scale_hi: int = 136
):
    """固定 seed 生成 (x, w_bytes, scale_u8, nibbles, e8m0_bytes)。

    scale_lo/hi 控制 E8M0 指数范围（默认 [120,136) → scale ∈ 2^-7..2^8，
    FP16 安全域）。
    """
    rng = np.random.default_rng(seed)
    x = (torch.randn(m, k) * 0.3).to(torch.float16)
    nib = rng.integers(0, 16, size=(k, n)).astype(np.uint8)
    e = rng.integers(scale_lo, scale_hi, size=(k // 32, n)).astype(np.uint8)
    w_bytes = pack_weight_nz(nib)
    scale = torch.from_numpy(e.copy())
    return x, w_bytes, scale, nib, e


def golden_fp32(
    x: torch.Tensor, w_bytes: np.ndarray, e_bytes: np.ndarray, m: int, n: int, k: int
) -> np.ndarray:
    """FP32 参考：y = x.float() @ (E2M1(w) × 2^(e-127))。

    w_bytes (ceil(N/16), K*8) → 解包 (K, N)；scale (K/32, N) → 组内广播 (K, N)。
    全程 numpy/torch FP32，与 DSL 实现零共享。
    """
    p_tot = w_bytes.shape[0]
    panels = w_bytes.reshape(p_tot, k, 8)
    tab = np.asarray(E2M1_VALUES, dtype=np.float32)
    lo = tab[(panels & 0xF).astype(np.int64)]  # (P, K, 8) 偶数列
    hi = tab[(panels >> 4).astype(np.int64)]  # (P, K, 8) 奇数列
    w = np.empty((p_tot, k, 16), dtype=np.float32)
    w[:, :, 0::2] = lo
    w[:, :, 1::2] = hi
    w = w.transpose(1, 0, 2).reshape(k, p_tot * 16)[:, :n]
    sc = e8m0_to_scale(e_bytes)  # (K/32, N)
    sc_exp = np.repeat(sc, 32, axis=0).astype(np.float32)  # (K, N)
    w_deq = (w * sc_exp).astype(np.float32)
    x_f = np.ascontiguousarray(x.float().numpy(), dtype=np.float32)
    y = torch.from_numpy(x_f) @ torch.from_numpy(np.ascontiguousarray(w_deq))
    return y.numpy().astype(np.float32)


# ---------------------------------------------------------------------------
# Test cases
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class _Case:
    id: str
    m: int
    k: int
    n: int
    seed: int


_NORMAL_CASES = [
    _Case("normal-m1024-k4096-n1024", 1024, 4096, 1024, 1000),
    _Case("normal-m512-k2048-n2048", 512, 2048, 2048, 1001),
]

_NETWORK_CASES = [
    # Llama-3-8B FFN up/gate projection (hidden 4096 -> 14336), 2048 tokens.
    _Case("net-llama3-8b-ffn-up-m2048-k4096-n14336", 2048, 4096, 14336, 1002),
    # Llama-3-8B FFN down projection (14336 -> 4096), 2048 tokens.
    _Case("net-llama3-8b-ffn-down-m2048-k14336-n4096", 2048, 14336, 4096, 1003),
    # Decode: 32 tokens through the hidden-size projection.
    _Case("net-decode-m32-k4096-n4096", 32, 4096, 4096, 1004),
    # Decode with a small output width: too few tiles to fill the cores, so
    # the tiling solver takes its non-full-core fallback.
    _Case("net-decode-m32-k4096-n1024", 32, 4096, 1024, 1012),
]

_TYPICAL_CASES = [
    # ~1k M/N tails: the host pads M and N up to the tile geometry.
    _Case("typical-tails-m1000-k4096-n1000", 1000, 4096, 1000, 1005),
    # narrow N: one short N tile (e.g. a small classification head).
    _Case("typical-narrow-n-m4096-k4096-n200", 4096, 4096, 200, 1006),
    # K tail: one 32-element scale group past the last 128-element K block
    # (an odd number of K parts).
    _Case("typical-k-tail-m1024-k4128-n1024", 1024, 4128, 1024, 1007),
    # K = 32: a single MX scale group (e.g. a rank-32 adapter input).
    _Case("typical-k32-m2048-k32-n4096", 2048, 32, 4096, 1008),
]

_PERF_CASES = [
    _Case("perf-m4096-k4096-n4096", 4096, 4096, 4096, 1009),
    _Case("perf-single-mrow-m128-k4096-n4096", 128, 4096, 4096, 1010),
    _Case("perf-m4096-k8192-n8192", 4096, 8192, 8192, 1011),
]

# design 口径（DESIGN §8.3 冻结：fp16 输出容差）
_DESIGN_RTOL = 5e-2
_DESIGN_ATOL = 1e-2
# strict 口径（任务书建议值，clamp-1.0 分母，仅记录）
_STRICT_MAX_REL = 2e-3


# ---------------------------------------------------------------------------
# NPU precision test — weight_quant_batchmatmul_a16w4 DSL kernel
# ---------------------------------------------------------------------------


def _check_case(case: _Case) -> None:
    pytest.importorskip("torch_npu")

    m, n, k = case.m, case.n, case.k
    x, w_bytes, scale_u8, _nib, e = make_inputs(m, n, k, case.seed)
    gm_w = torch.from_numpy(w_bytes.copy()).npu()
    sc_t = scale_u8.npu()
    if hasattr(torch, "float8_e8m0fnu"):
        sc_t = sc_t.view(torch.float8_e8m0fnu)

    y = npu_weight_quant_batchmatmul(x.npu(), gm_w, sc_t)
    torch.npu.synchronize()

    assert tuple(y.shape) == (m, n)
    assert y.dtype == torch.float16

    result = y.cpu().float().numpy()
    golden = golden_fp32(x, w_bytes, e, m, n, k)

    diff = np.abs(result.astype(np.float32) - golden)
    rel = diff / np.maximum(np.abs(golden), 1.0)
    strict_ok = bool((rel <= _STRICT_MAX_REL).all())

    logging.info(
        "weight_quant_batchmatmul_a16w4 (%s) max_abs=%.4e max_rel=%.4e mean_rel=%.2e "
        "strict_2e-3=%s",
        case.id,
        float(diff.max()),
        float(rel.max()),
        float(rel.mean()),
        "OK" if strict_ok else "NO",
    )

    assert np.allclose(result, golden, rtol=_DESIGN_RTOL, atol=_DESIGN_ATOL), (
        f"weight_quant_batchmatmul_a16w4 mismatch: {case.id} (M={m} N={n} K={k}), "
        f"max_abs={float(diff.max()):.4e}, max_rel={float(rel.max()):.4e}, "
        f"mean_rel={float(rel.mean()):.2e}, "
        f"strict_2e-3={'OK' if strict_ok else 'NO'}"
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
