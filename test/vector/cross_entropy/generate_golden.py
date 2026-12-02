# Copyright (c) 2026 CANN Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Generate synthetic raw inputs and CPU golden outputs without NPU dependencies."""

import argparse
import hashlib
import json
from pathlib import Path

import torch

from cross_entropy_reference import make_inputs, golden_forward, golden_backward


def write_tensor(directory, name, value):
    data = value.contiguous().view(torch.uint8).numpy().tobytes()
    path = directory / f"{name}.bin"
    path.write_bytes(data)
    return {
        "file": path.name,
        "dtype": str(value.dtype).removeprefix("torch."),
        "shape": list(value.shape),
        "bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
    }


def generate(output, large_rows):
    output.mkdir(parents=True, exist_ok=False)
    cases = []
    shapes = [(0, 7), (1, 1), (3, 7), (5, 8201), (2, 155648)]
    shapes.extend((rows, 155648) for rows in large_rows)
    for dtype in (torch.bfloat16, torch.float16, torch.float32):
        for rows, vocab in shapes:
            if rows in large_rows and dtype != torch.bfloat16:
                continue
            name = f"{str(dtype).removeprefix('torch.')}_{rows}x{vocab}"
            directory = output / name
            directory.mkdir()
            x, y = make_inputs((rows, vocab), dtype, torch.int64)
            loss, lse = golden_forward(x, y)
            lse = lse.float()
            upstream = torch.full((rows,), 0.25, dtype=torch.float32)
            dx = golden_backward(x, y, upstream, lse)
            tensors = {
                key: write_tensor(directory, key, value)
                for key, value in {
                    "logits": x,
                    "target": y,
                    "grad_loss": upstream,
                    "loss": loss.float(),
                    "lse": lse,
                    "dlogits": dx,
                }.items()
            }
            cases.append({"id": name, "ignore_index": -100, "tensors": tensors})
    manifest = {
        "seed": 42,
        "reference": "CPU FP64; backward consumes serialized FP32 LSE",
        "encoding": "raw little-endian row-major, BF16 as 16-bit words",
        "torch": torch.__version__,
        "cases": cases,
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--large-rows", type=int, choices=(128, 512), nargs="*", default=[]
    )
    args = parser.parse_args()
    generate(args.output, sorted(set(args.large_rows)))
