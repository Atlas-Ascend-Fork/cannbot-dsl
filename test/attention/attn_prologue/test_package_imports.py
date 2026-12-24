# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Public imports and the Native collector must share the operator's package layout."""

import runpy
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
SAMPLE = ROOT / "samples/attention/attn_prologue"


@pytest.mark.parametrize(
    ("entry", "package_name"),
    [(ROOT, "samples.attention.attn_prologue"), (SAMPLE.parent, "attn_prologue")],
)
def test_source_package_exports(entry, package_name, tmp_path):
    pytest.importorskip("torch_npu")
    code = """
from importlib import import_module
from pathlib import Path
import sys

entry, name, sample = sys.argv[1:]
sys.path.insert(0, entry)
package = import_module(name)
assert Path(package.__file__).resolve() == Path(sample) / "__init__.py"
host = import_module(f"{name}.attn_prologue")
assert set(package.__all__) == {
    "attn_prologue", "export_attn_prologue", "pack_attn_prologue_weights", "NetworkAttnPrologue"
}
assert not hasattr(package, "prepare_attn_prologue")
assert not hasattr(package, "to_nz")
for symbol in package.__all__:
    assert callable(getattr(package, symbol))
    assert getattr(package, symbol) is getattr(host, symbol)
"""
    subprocess.run(
        [sys.executable, "-c", code, str(entry), package_name, str(SAMPLE)],
        cwd=tmp_path,
        check=True,
    )


def test_native_package_layout_and_aot_collection(tmp_path):
    pytest.importorskip("torch_npu")

    builder = runpy.run_path(str(ROOT / "packaging/native/build.py"))
    operators, _ = builder["load_catalog"]()
    sources = tmp_path / "sources"
    builder["materialize_sources"](
        sources, ["attn_prologue", "attn_epilogue"], operators
    )
    project = tmp_path / "wheel"
    builder["stage_python_package"](project, sources, None)
    for tree in (sources, project / "src/ops"):
        for name in operators["attn_prologue"]:
            src = builder["OPS_ROOT"] / name
            assert (
                tree / src.relative_to(SAMPLE.parent)
            ).read_bytes() == src.read_bytes()
        assert (tree / "attn_epilogue.py").is_file()
        assert not (tree / "attn_prologue.py").exists()

    # Discovery imports a second copy of the operator from the staged package.
    # Keep its process-wide Torch registrations separate from the source package.
    code = """
from pathlib import Path
import sys
from unittest.mock import Mock, patch

import cannbotdsl as cbd
from cannbotdsl.aot.collection import discover

with (
    patch.object(cbd, "get_platform_info", side_effect=AssertionError("AOT queried the launch core quota")),
    patch.object(cbd, "compile", return_value=Mock()) as compile_host,
):
    with discover(collectors=Path(sys.argv[1]), operators=["attn_prologue"]) as tasks:
        tasks["attn_prologue"]()
assert compile_host.call_count == 48
assert sum(len(call.args) == 24 for call in compile_host.call_args_list) == 16
assert sum(len(call.args) == 28 for call in compile_host.call_args_list) == 32
assert all(call.args[-1] == cbd.dtypes.int64 for call in compile_host.call_args_list)
assert all(
    call.args[0].fn.__module__.endswith(".attn_prologue.impl.attn_prologue_kernel")
    for call in compile_host.call_args_list
)
"""
    subprocess.run([sys.executable, "-c", code, str(sources)], check=True)
