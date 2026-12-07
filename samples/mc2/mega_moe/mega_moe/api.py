# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Reference-compatible business inputs, one local workspace and communication context."""

from typing import Optional

import torch
import torch_npu
from torch import Tensor

from ..comm_context.comm_context import MegaMoeCommContext
from .kernel import MegaMoE
from .config import MegaMoEConfig
from .layout import (
    COMPUTE_WORKSPACE_BYTES,
    DEVICE_CONTEXT_LAYOUT,
    INPUT_LAYOUTS,
    OUTPUT_LAYOUTS,
    SMOOTH_LAYOUT,
    UINT32_BYTES,
    WEIGHT_LAYOUTS,
    WORKSPACE_ALIGNMENT_BYTES,
)


@torch.library.custom_op(
    "mega_moe::mega_moe",
    mutates_args={"workspace", "comm_context"},
    device_types="npu",
)
def _mega_moe_op(
    shared_input_q: Tensor,
    shared_input_sf: Tensor,
    routed_input_q: Tensor,
    routed_input_sf: Tensor,
    topk_ids: Tensor,
    topk_weights: Tensor,
    shared_gate_up: Tensor,
    shared_gate_up_sf: Tensor,
    shared_down: Tensor,
    shared_down_sf: Tensor,
    expert_gate_up: Tensor,
    expert_gate_up_sf: Tensor,
    expert_down: Tensor,
    expert_down_sf: Tensor,
    smooth: Optional[Tensor],
    workspace: Tensor,
    comm_context: Tensor,
    clamp: float,
    scale_alg: int,
) -> tuple[Tensor, Tensor, Tensor]:
    tensors = (
        shared_input_q,
        shared_input_sf,
        routed_input_q,
        routed_input_sf,
        topk_ids,
        topk_weights,
        shared_gate_up,
        shared_gate_up_sf,
        shared_down,
        shared_down_sf,
        expert_gate_up,
        expert_gate_up_sf,
        expert_down,
        expert_down_sf,
    )
    outputs = _mega_moe_fake(
        *tensors,
        smooth,
        workspace,
        comm_context,
        clamp,
        scale_alg,
    )
    inputs = (*tensors, comm_context, *((smooth,) if smooth is not None else ()))
    linear_formats = (
        torch_npu.Format.ND,
        torch_npu.Format.NCHW,
        torch_npu.Format.NCDHW,
    )
    if any(
        torch_npu.get_npu_format(value) not in linear_formats
        for value in (*inputs, workspace)
    ):
        raise ValueError(
            "inputs and workspace must use contiguous linear storage, not blocked NPU formats"
        )
    begin, end = workspace.data_ptr(), workspace.data_ptr() + workspace.numel()
    if begin % WORKSPACE_ALIGNMENT_BYTES:
        raise ValueError("workspace must be 512-byte aligned")
    if any(
        begin < value.data_ptr() + value.numel() * value.element_size()
        and value.data_ptr() < end
        for value in inputs
    ):
        raise ValueError(
            "workspace must not overlap inputs or the communication descriptor"
        )
    has_smooth = smooth is not None
    if smooth is None:
        shape = SMOOTH_LAYOUT[0]
        smooth = (
            workspace[: shape[0] * shape[1] * UINT32_BYTES]
            .view(torch.float32)
            .reshape(shape)
        )
    operator = MegaMoE(scale_alg=scale_alg, clamp=clamp, has_smooth=has_smooth)
    operator(*tensors, smooth, workspace, *outputs, comm_context)
    return outputs


@_mega_moe_op.register_fake
def _mega_moe_fake(
    shared_input_q,
    shared_input_sf,
    routed_input_q,
    routed_input_sf,
    topk_ids,
    topk_weights,
    shared_gate_up,
    shared_gate_up_sf,
    shared_down,
    shared_down_sf,
    expert_gate_up,
    expert_gate_up_sf,
    expert_down,
    expert_down_sf,
    smooth,
    workspace,
    comm_context,
    clamp,
    scale_alg,
):
    MegaMoEConfig(scale_alg=scale_alg, clamp=clamp)
    tensors = (
        shared_input_q,
        shared_input_sf,
        routed_input_q,
        routed_input_sf,
        topk_ids,
        topk_weights,
        shared_gate_up,
        shared_gate_up_sf,
        shared_down,
        shared_down_sf,
        expert_gate_up,
        expert_gate_up_sf,
        expert_down,
        expert_down_sf,
        comm_context,
    )
    layouts = INPUT_LAYOUTS + WEIGHT_LAYOUTS + (DEVICE_CONTEXT_LAYOUT,)
    if smooth is not None:
        tensors, layouts = (*tensors, smooth), (*layouts, SMOOTH_LAYOUT)
    for index, (value, (shape, dtype)) in enumerate(zip(tensors, layouts)):
        if tuple(value.shape) != shape or value.dtype != getattr(torch, dtype):
            raise ValueError(f"tensor argument {index} must be {dtype} {shape}")
        if value.device != shared_input_q.device or not value.is_contiguous():
            raise ValueError("all inputs must be contiguous on the same device")
    if (
        workspace.dtype != torch.int8
        or workspace.ndim != 1
        or workspace.numel() < COMPUTE_WORKSPACE_BYTES
    ):
        raise ValueError(
            f"workspace must be a one-dimensional int8 Tensor of at least {COMPUTE_WORKSPACE_BYTES} bytes"
        )
    if workspace.device != shared_input_q.device or not workspace.is_contiguous():
        raise ValueError("workspace must be contiguous on the input device")
    return tuple(
        torch.empty(shape, dtype=getattr(torch, dtype), device=shared_input_q.device)
        for shape, dtype in OUTPUT_LAYOUTS
    )


def mega_moe(
    shared_input_q: Tensor,
    shared_input_sf: Tensor,
    routed_input_q: Tensor,
    routed_input_sf: Tensor,
    topk_ids: Tensor,
    topk_weights: Tensor,
    shared_gate_up: Tensor,
    shared_gate_up_sf: Tensor,
    shared_down: Tensor,
    shared_down_sf: Tensor,
    expert_gate_up: Tensor,
    expert_gate_up_sf: Tensor,
    expert_down: Tensor,
    expert_down_sf: Tensor,
    smooth: Optional[Tensor],
    workspace: Tensor,
    comm_context: MegaMoeCommContext,
    *,
    clamp: float = 10.0,
    scale_alg: int = 0,
):
    """Return shared BF16, routed FP8 bytes and scales. Workspace is temporary; context owns all synchronization."""
    return torch.ops.mega_moe.mega_moe(
        shared_input_q,
        shared_input_sf,
        routed_input_q,
        routed_input_sf,
        topk_ids,
        topk_weights,
        shared_gate_up,
        shared_gate_up_sf,
        shared_down,
        shared_down_sf,
        expert_gate_up,
        expert_gate_up_sf,
        expert_down,
        expert_down_sf,
        smooth,
        workspace,
        comm_context.kernel_arg,
        clamp,
        scale_alg,
    )
