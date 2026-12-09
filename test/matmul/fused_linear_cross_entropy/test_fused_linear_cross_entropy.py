# Copyright (c) 2026 CANN Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

from types import SimpleNamespace

import pytest
import torch
from _samples_path import load_sample as load


@pytest.fixture(scope="module")
def sample():
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Ascend 950 NPU required")
    return load("matmul/fused_linear_cross_entropy/fused_linear_cross_entropy.py")


def _inputs(m, h, v, label_dtype, mask_dtype):
    device = "npu:0"
    torch.manual_seed(42 + m + h + v)
    x = torch.randn((m, h), dtype=torch.bfloat16, device=device) * 0.25
    weight = torch.randn((v, h), dtype=torch.bfloat16, device=device) * 0.25
    target = torch.randint(v, (m,), device=device).to(label_dtype)
    target[0] = -100
    grad = torch.full((m,), 1 / m, device=device)
    grad[0] = float("nan")
    mask = torch.ones(m, dtype=mask_dtype, device=device) if mask_dtype else None
    if mask is not None:
        mask[1] = 0
        grad[1] = float("nan")
    if v > 4096:
        target[2:6] = torch.tensor([0, v - 1, 4096, v // 2], device=device)
    if v == 4352:
        target[6:8] = torch.tensor([v, -1], device=device)
    return x, weight, target, grad, mask


def _reference(x, weight, target, grad, mask, supplied_lse):
    small = weight.shape[0] <= 4096
    dtype, device = (torch.float64, "cpu") if small else (torch.float32, x.device)
    z = x.to(device=device, dtype=dtype) @ weight.to(device=device, dtype=dtype).T
    labels = target.to(device).long()
    active = (labels != -100) & (mask.to(device).bool() if mask is not None else True)
    invalid = active & ((labels < 0) | (labels >= weight.shape[0]))
    index = labels.clamp(0, weight.shape[0] - 1)[:, None]
    lse = z.logsumexp(1)
    loss = torch.where(active, lse - z.gather(1, index).squeeze(1), 0)
    loss[invalid] = float("nan")
    dx = (z - supplied_lse.to(device=device, dtype=dtype)[:, None]).exp()
    dx.scatter_add_(1, index, -(active & ~invalid).to(dtype)[:, None])
    dx *= torch.where(active, grad.to(device=device, dtype=dtype), 0)[:, None]
    dx[invalid] = float("nan")
    return loss.to(x.device), lse.to(x.device), dx.to(x.device, dtype=torch.bfloat16)


i32, i64, u8 = torch.int32, torch.int64, torch.uint8
_CASES = [
    (m, 64, v, label, mask, "")
    for m, v in ((32, 256), (64, 512))
    for label, mask in ((i32, None), (i32, torch.bool), (i64, u8))
] + [
    (128, 128, 4096, i64, torch.bool, ""),
    (128, 128, 4096, i32, None, ""),
    (128, 128, 4096, i64, u8, ""),
    (128, 2048, 4352, i64, torch.bool, ""),
    (128, 4096, 4352, i64, torch.bool, ""),
    (32, 8192, 256, i32, torch.bool, ""),
    (928, 64, 256, i32, torch.bool, ""),
    (384, 1024, 155648, i32, torch.bool, ""),
    (512, 1024, 155648, i64, u8, ""),
    (128, 2048, 128256, i32, torch.bool, ""),
    (128, 3584, 152064, i64, u8, ""),
    (32, 64, 256, i64, torch.bool, "shifted-lse"),
    (32, 64, 256, i64, torch.bool, "invalid-labels"),
]


@pytest.mark.npu
@pytest.mark.parametrize("m,h,v,label_dtype,mask_dtype,mode", _CASES)
def test_forward_backward(sample, m, h, v, label_dtype, mask_dtype, mode):
    x, weight, target, grad, mask = _inputs(m, h, v, label_dtype, mask_dtype)
    if mode == "invalid-labels":
        target[2:4] = torch.tensor([v, -1], device=x.device)
    loss, lse = sample.fused_linear_ce_forward(x, weight, target, mask)
    used_lse = (lse + 0.75).contiguous() if mode == "shifted-lse" else lse
    actual = sample.fused_linear_ce_backward(x, weight, target, grad, used_lse, mask)
    assert actual.dtype == torch.bfloat16
    expected_loss, expected_lse, expected = _reference(
        x, weight, target, grad, mask, used_lse
    )
    tol = 1e-3 if v <= 4096 else 3e-3
    for got, ref in ((loss, expected_loss), (lse, expected_lse)):
        torch.testing.assert_close(got, ref.float(), rtol=0, atol=tol, equal_nan=True)
    rtol, atol = (0.03, 1e-7) if v <= 4096 else (0.05, 1e-10)
    torch.testing.assert_close(
        actual.float(), expected.float(), rtol=rtol, atol=atol, equal_nan=True
    )


@pytest.mark.npu
@pytest.mark.parametrize("cube,vector", [(1, 2), (4, 2), (2, 8), (0, 2), (1, 1)])
def test_stream_core_limits(sample, cube, vector):
    if cube == 0 or vector < 2:
        info = SimpleNamespace(cube_core_num=cube, vector_core_num=vector)
        with pytest.raises(RuntimeError, match="current stream"):
            sample._mixed_cores(info)
        return
    stream = torch.npu.Stream()
    try:
        torch.npu.set_stream_limit(stream, cube_num=cube, vector_num=vector)
        with torch.npu.stream(stream):
            assert sample._geometry(128, 128, 4096)[2] == min(cube, vector // 2)
            assert sample._blocks(128, 128, 16) == min(cube, vector // 2)
            test_forward_backward(sample, 128, 128, 4096, i32, torch.bool, "")
    finally:
        torch.npu.reset_stream_limit(stream)
