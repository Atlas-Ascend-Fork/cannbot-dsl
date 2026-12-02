# Copyright (c) 2026 CANN Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Independent CPU golden and NPU coverage for explicit loss/LSE CE."""

import pytest
import torch

from _samples_path import load_sample
from cross_entropy_reference import make_inputs, golden_forward, golden_backward

ce = load_sample("vector/cross_entropy/cross_entropy.py")


@pytest.fixture(scope="module")
def device():
    if not torch.npu.is_available():
        pytest.skip("Ascend950 required")
    return torch.device("npu:0")


@pytest.mark.npu
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("ids_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("shape", [(0, 7), (1, 1), (3, 7), (5, 8201), (2, 32769)])
def test_forward_backward(device, dtype, ids_dtype, shape):
    x_cpu, y_cpu = make_inputs(shape, dtype, ids_dtype)
    x, y = x_cpu.to(device), y_cpu.to(device)
    loss, lse = ce.cross_entropy_forward(x, y)
    expected_loss, expected_lse = golden_forward(x_cpu, y_cpu)
    assert loss.shape == lse.shape == (shape[0],)
    assert loss.dtype == lse.dtype == torch.float32
    torch.testing.assert_close(loss.cpu().double(), expected_loss, rtol=0, atol=1e-4)
    torch.testing.assert_close(lse.cpu().double(), expected_lse, rtol=0, atol=1e-4)
    torch.testing.assert_close(x.cpu(), x_cpu, rtol=0, atol=0)
    upstream = torch.full((shape[0],), 0.25, dtype=torch.float32)
    if shape[0] > 1:
        upstream[0] = float("nan")
    dx = ce.cross_entropy_backward(x, y, upstream.to(device), lse)
    expected = golden_backward(x_cpu, y_cpu, upstream, lse.cpu())
    torch.testing.assert_close(
        dx.cpu(), expected, rtol=1e-4 if dtype == torch.float32 else 0.01, atol=1e-7
    )
    torch.testing.assert_close(x.cpu(), x_cpu, rtol=0, atol=0)


@pytest.mark.npu
@pytest.mark.parametrize("rows", [128, 512])
def test_large_vocabulary(device, rows):
    x_cpu, y_cpu = make_inputs((rows, 155648), torch.bfloat16, torch.int64)
    x, y = x_cpu.to(device), y_cpu.to(device)
    loss, lse = ce.cross_entropy_forward(x, y)
    expected_loss, expected_lse = golden_forward(x_cpu, y_cpu)
    torch.testing.assert_close(loss.cpu().double(), expected_loss, rtol=0, atol=1e-4)
    torch.testing.assert_close(lse.cpu().double(), expected_lse, rtol=0, atol=1e-4)
    upstream = torch.full((rows,), 1 / rows, dtype=torch.float32)
    dx = ce.cross_entropy_backward(x, y, upstream.to(device), lse)
    expected = golden_backward(x_cpu, y_cpu, upstream, lse.cpu())
    torch.testing.assert_close(dx.cpu(), expected, rtol=0.01, atol=1e-7)


@pytest.mark.npu
def test_supplied_lse_and_output_views(device):
    x_cpu, y_cpu = make_inputs((3, 193), torch.bfloat16, torch.int64)
    y_cpu[1], y_cpu[2] = 192, 193
    x, y = x_cpu.to(device), y_cpu.to(device)
    loss_buffer = torch.full((5,), 123.0, device=device)
    lse_buffer = torch.full((5,), 456.0, device=device)
    loss, lse = ce.cross_entropy_forward(
        x, y, out=(loss_buffer[1:4], lse_buffer[1:4]), tile_size=64, core_num=1
    )
    expected_loss, expected_lse = golden_forward(x_cpu, y_cpu)
    torch.testing.assert_close(
        loss.cpu().double(), expected_loss, rtol=0, atol=1e-4, equal_nan=True
    )
    torch.testing.assert_close(lse.cpu().double(), expected_lse, rtol=0, atol=1e-4)
    torch.testing.assert_close(loss_buffer[[0, 4]].cpu(), torch.full((2,), 123.0))
    torch.testing.assert_close(lse_buffer[[0, 4]].cpu(), torch.full((2,), 456.0))
    upstream = torch.tensor([float("nan"), -0.5, 0.25], dtype=torch.float32)
    supplied_lse = (lse + 0.75).contiguous()
    output = torch.empty((5, 193), dtype=x.dtype, device=device)[1:4]
    dx = ce.cross_entropy_backward(
        x, y, upstream.to(device), supplied_lse, out=output, tile_size=64
    )
    expected = golden_backward(x_cpu, y_cpu, upstream, supplied_lse.cpu())
    torch.testing.assert_close(dx.cpu(), expected, rtol=0.01, atol=1e-6, equal_nan=True)
    inplace = ce.cross_entropy_backward(
        x, y, upstream.to(device), supplied_lse, inplace=True, tile_size=64
    )
    assert inplace.data_ptr() == x.data_ptr() and dx.data_ptr() == output.data_ptr()
    torch.testing.assert_close(inplace.cpu(), dx.cpu(), rtol=0, atol=0, equal_nan=True)


@pytest.mark.npu
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_negative_infinity_tiles(device, dtype):
    x_cpu = torch.full((4, 257), -float("inf"), dtype=dtype)
    # Two empty tiles before finite values, then an empty tile and a one-element tail.
    x_cpu[0, 128:131] = torch.tensor([0.0, 2.0, -1.0], dtype=dtype)
    x_cpu[1, -1] = -3
    y_cpu = torch.tensor([129, 256, 0, -100], dtype=torch.int64)
    loss, lse = ce.cross_entropy_forward(
        x_cpu.to(device), y_cpu.to(device), tile_size=64, core_num=1
    )
    expected_loss, expected_lse = golden_forward(x_cpu, y_cpu)
    torch.testing.assert_close(
        loss.cpu().double(), expected_loss, rtol=0, atol=1e-4, equal_nan=True
    )
    torch.testing.assert_close(lse.cpu().double(), expected_lse, rtol=0, atol=1e-4)


@pytest.mark.npu
def test_loss_with_large_common_offset(device):
    base = -4.0 * (torch.arange(65, dtype=torch.float32) % 3)
    base = base.expand(2, -1)
    offsets = torch.tensor([2.0**24, -(2.0**24)], dtype=torch.float32)
    x_cpu = base + offsets[:, None]
    y_cpu = torch.tensor([0, 1], dtype=torch.int64)
    loss, lse = ce.cross_entropy_forward(
        x_cpu.to(device), y_cpu.to(device), tile_size=64
    )
    # Use the unshifted FP64 reference: the common offset cancels in the loss.
    expected_loss, base_lse = golden_forward(base, y_cpu)
    expected_lse = (base_lse + offsets.double()).float()
    torch.testing.assert_close(loss.cpu().double(), expected_loss, rtol=0, atol=1e-4)
    torch.testing.assert_close(lse.cpu(), expected_lse, rtol=0, atol=0)


@pytest.mark.npu
def test_reject_invalid_buffers(device):
    x = torch.zeros(3, 7, dtype=torch.bfloat16, device=device)
    y = torch.zeros(3, dtype=torch.int64, device=device)
    vector = torch.zeros(3, device=device)
    with pytest.raises(ValueError, match="overlap"):
        ce.cross_entropy_forward(x, y, out=(vector, vector))
    backing = torch.empty(22, dtype=x.dtype, device=device)
    with pytest.raises(ValueError, match="partial overlap"):
        ce.cross_entropy_backward(
            backing[:21].view(3, 7), y, vector, vector, out=backing[1:].view(3, 7)
        )
    with pytest.raises(ValueError, match="tile_size"):
        ce.cross_entropy_forward(x, y, tile_size=65)
    with pytest.raises(ValueError, match="contiguous"):
        ce.cross_entropy_forward(x.t(), torch.zeros(7, dtype=y.dtype, device=device))
    with pytest.raises(TypeError, match="FP32"):
        ce.cross_entropy_forward(x.to(torch.int32), y)
