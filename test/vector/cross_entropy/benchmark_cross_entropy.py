# Copyright (c) 2026 CANN Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Reproducible CE-only latency and output-storage diagnostics; use an idle NPU."""

import argparse
import json
from pathlib import Path
import statistics
import sys

import torch
import torch_npu

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from _samples_path import load_sample  # noqa: E402

ce = load_sample("vector/cross_entropy/cross_entropy.py")


def latency(call, repeats):
    for _ in range(5):
        call()
    torch.npu.synchronize()
    elapsed = []
    for _ in range(repeats):
        begin, end = (
            torch.npu.Event(enable_timing=True),
            torch.npu.Event(enable_timing=True),
        )
        begin.record()
        call()
        end.record()
        end.synchronize()
        elapsed.append(begin.elapsed_time(end) * 1000)
    return statistics.median(elapsed)


def benchmark(rows, vocab, repeats, device):
    generator = torch.Generator().manual_seed(42)
    x = torch.randn(rows, vocab, generator=generator).bfloat16().to(device)
    y = torch.randint(vocab, (rows,), generator=generator).to(device)
    upstream = torch.full((rows,), 1 / rows, device=device)
    loss, lse = ce.cross_entropy_forward(x, y)
    dx = ce.cross_entropy_backward(x, y, upstream, lse)
    original = torch_npu.npu_cross_entropy_loss(x, y, reduction="none")
    torch.npu.synchronize()
    return {
        "shape": [rows, vocab],
        "dtype": "bfloat16",
        "dsl_forward_us": latency(
            lambda: ce.cross_entropy_forward(x, y, out=(loss, lse)), repeats
        ),
        "dsl_backward_us": latency(
            lambda: ce.cross_entropy_backward(x, y, upstream, lse, out=dx), repeats
        ),
        "stock_forward_us": latency(
            lambda: torch_npu.npu_cross_entropy_loss(x, y, reduction="none"), repeats
        ),
        "stock_log_prob_bytes": original[1].numel() * original[1].element_size(),
        "dsl_lse_bytes": lse.numel() * lse.element_size(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, nargs="+", default=[128, 512])
    parser.add_argument("--vocab", type=int, default=155648)
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.repeats < 1 or min(args.rows) < 1 or args.vocab < 1:
        parser.error("rows, vocabulary and repeats must be positive")
    torch.npu.set_device(args.device)
    with torch.no_grad():
        result = {
            "torch": torch.__version__,
            "torch_npu": torch_npu.__version__,
            "device": torch.npu.get_device_name(),
            "scope": "CE-only interface event latency; includes dispatch gaps; use an idle device",
            "cases": [
                benchmark(rows, args.vocab, args.repeats, args.device)
                for rows in args.rows
            ],
        }
    text = json.dumps(result, indent=2) + "\n"
    print(text, end="")
    if args.output:
        args.output.write_text(text, encoding="utf-8")
