# Copyright (c) 2026 CANN Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Independent CPU FP64 references for loss/LSE and logits gradients."""

import torch


def make_inputs(shape, dtype, ids_dtype):
    generator = torch.Generator().manual_seed(42)
    logits = torch.randn(shape, generator=generator, dtype=torch.float32).to(dtype)
    target = torch.randint(shape[1], (shape[0],), generator=generator, dtype=ids_dtype)
    if shape[0] > 1:
        target[0] = -100
    return logits, target


def golden_forward(logits, target, ignore_index=-100):
    x = logits.double()
    lse = x.logsumexp(-1)
    labels = target.long()
    ignored = labels == ignore_index
    valid = (labels >= 0) & (labels < x.shape[1]) & ~ignored
    loss = torch.full((x.shape[0],), float("nan"), dtype=torch.float64)
    loss[ignored] = 0
    loss[valid] = lse[valid] - x[valid, labels[valid]]
    return loss, lse


def golden_backward(logits, target, grad_loss, supplied_lse, ignore_index=-100):
    labels = target.long()
    ignored = labels == ignore_index
    valid = (labels >= 0) & (labels < logits.shape[1]) & ~ignored
    output = torch.full(logits.shape, float("nan"), dtype=torch.float64)
    output[ignored] = 0
    probabilities = (
        logits[valid].double() - supplied_lse[valid].double()[:, None]
    ).exp()
    probabilities[torch.arange(valid.sum()), labels[valid]] -= 1
    output[valid] = probabilities * grad_loss[valid].double()[:, None]
    return output.to(logits.dtype)
