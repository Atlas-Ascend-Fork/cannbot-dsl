# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Pytest entry points for the MegaMoE sample."""

from pathlib import Path
import sys
import tempfile

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cpu_golden import Golden, ROUTES  # noqa: E402


def test_cpu_golden_packed_model():
    golden = Golden(
        1, scale_alg=0, smooth=False, structured=True, clamp=10.0, cases=ROUTES[:1]
    ).build_golden()
    logical = golden.get_model(0)
    packed = golden.get_packed_model(0)
    assert tuple(logical["shared_gate_up"].shape) == (3072, 3072)
    assert tuple(packed["shared_gate_up"].shape) == (12, 256, 3072)
    assert tuple(packed["shared_gate_up_sf"].shape) == (12, 48, 256, 2)
    assert tuple(packed["expert_gate_up"].shape) == (64, 12, 256, 768)
    assert tuple(packed["expert_gate_up_sf"].shape) == (64, 12, 24, 256, 2)
    reference = golden.get_reference(0, 0)
    golden.compare_outputs((reference[0], reference[2], reference[3]), 0, 0)


@pytest.mark.npu
def test_precision_and_graph(monkeypatch):
    from graph import main as graph_main
    from precision import main as precision_main

    root = Path(__file__).resolve().parents[3]
    monkeypatch.chdir(root)
    with tempfile.TemporaryDirectory(prefix="mega-moe-artifact-") as program_dir:
        monkeypatch.setattr(sys, "argv", ["precision", "--program-dir", program_dir])
        precision_main()
    monkeypatch.setattr(sys, "argv", ["graph"])
    graph_main()
