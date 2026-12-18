# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""CPU checks of the on-device routing, padding and Native wheel layout."""

from pathlib import Path
import runpy

import pytest
import torch

from _samples_path import load_sample

_ROOT = "attention/mixed_quant_sparse_flash_mla/"
_source = load_sample(_ROOT + "mixed_quant_sparse_flash_mla_v2.py")
metadata_v2 = load_sample(
    _ROOT + "mixed_quant_sparse_flash_mla_metadata_v2.py"
).mixed_quant_sparse_flash_mla_metadata_v2
attention_v2 = _source.mixed_quant_sparse_flash_mla_v2
_prepare_indices = _source._prepare_indices


def _i32(values):
    return torch.tensor(values, dtype=torch.int32)


@pytest.mark.parametrize("heads", [8, 16, 64])
def test_source_routing(heads):
    # Requests 0 and 2 are empty, query 2 exceeds used_q, 5 is graph padding.
    cu = _i32([0, 0, 3, 3, 5])
    used_q = _i32([0, 2, 0, 2])
    used_win = _i32([0, 5, 0, 4])
    wl = _i32([4, 0, 4, 3, 2, 4])[:, None]
    cl = _i32([5, 3, 4, 4, 0, 4])[:, None]
    meta = metadata_v2(wl, cl, cu_seqlens_q=cu, num_heads_q=heads)
    assert meta.shape == (2048,) and meta.dtype == torch.int32
    assert meta[:6].tolist() == [1, 1, 1, 3, 3, -1]
    win = torch.empty(4, 4, 1, 544, dtype=torch.uint8)
    cmp = torch.empty(5, 2, 1, 320, dtype=torch.uint8)
    wt = _i32([[-1, -1], [3, 2], [-1, -1], [1, 0]])
    ct = _i32([[-1] * 4, [2, -1, 4, 5], [-1] * 4, [3, 2, 1, 0]])
    wi = _i32([2, 3, 4, 5]).expand(6, 1, 4)
    ci = _i32([5, -1, 1, 2, 5, 0]).expand(6, 1, 6).clone()
    ci[1, 0] = _i32([6, 10, 0, 1, 4, 5])
    a, b, nw, nc = _prepare_indices(
        meta, cu, used_q, used_win, win, cmp, wi, ci, wt, ct, wl, cl
    )
    assert nw.tolist() == [3, 0, 0, 2, 2, 0]
    assert nc.tolist() == [3, 1, 0, 3, 0, 0]
    assert a[0].tolist() == [14, 15, 8, 0]
    assert a[3].tolist() == [6, 7, 0, 0]
    assert b[0].tolist() == [9, 5, 9, 0, 0, 0]
    assert b[1].tolist() == [4, 0, 0, 0, 0, 0]
    assert b[3].tolist() == [3, 7, 4, 0, 0, 0]
    assert all(x.is_contiguous() and x.dtype == torch.int32 for x in (a, b, nw, nc))


def test_long_step_and_page_padding():
    tokens = 2050
    cu = _i32([0, 2047, 2047, 2049])
    used = _i32([2047, 0, 2])
    table = _i32([[2], [-1], [1]])
    idx = _i32([0]).expand(tokens, 1, 1)
    lengths = torch.ones(tokens, dtype=torch.int32)
    meta = metadata_v2(lengths, lengths, cu_seqlens_q=cu, num_heads_q=8)
    cache = torch.empty(3, 129, 1, 320, dtype=torch.uint8)[:, :128]
    _, slots, _, counts = _prepare_indices(
        meta,
        cu,
        used,
        used,
        cache,
        cache,
        idx,
        idx,
        table,
        table,
        lengths,
        lengths,
    )
    assert slots[-4:, 0].tolist() == [256, 128, 128, 0]
    assert counts[-4:].tolist() == [1, 1, 1, 0]


def test_routing_across_metadata_boundary_with_empty_requests():
    # A strided prefix-sum view, with several requests ending at the first uncached query.
    cu = _i32([1, 2048, 2048, 2048, 2050, 2050, 4098]).repeat_interleave(2)[::2]
    lengths = torch.ones(4100, dtype=torch.int32)
    meta = metadata_v2(lengths, lengths, cu_seqlens_q=cu, num_heads_q=8)
    assert meta[0] == -1 and (meta[1:] == 0).all()
    owners = _source._owners(cu, 2048, lengths.numel())
    assert owners.dtype == torch.int32
    assert owners.tolist() == [3, 3] + [5] * 2048 + [-1, -1]


@pytest.mark.parametrize("tokens", [1, 2])
def test_compaction_produces_contiguous_slots_for_transposed_indices(tokens):
    cache = torch.empty(2, 4, 1, 320, dtype=torch.uint8)
    table = _i32([[1, 0], [0, 1]])
    idx = _i32([[3, 1], [-1, 0], [5, 4]]).T[:tokens, None, :]
    slots, counts = _source._compact(
        cache,
        table,
        idx,
        _i32([3] * tokens),
        torch.arange(tokens),
        torch.ones(tokens, dtype=torch.bool),
    )
    assert slots.stride() == (3, 1) and counts.stride() == (1,)
    assert slots.tolist() == [[7, 1, 0], [1, 0, 4]][:tokens]
    assert counts.tolist() == [2, 3][:tokens]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"quant_mode": 1},
        {"head_dim": 128},
        {"num_heads_q": 4},
        {"layout_q": "BSND"},
        {"layout_kv": "ND"},
        {"has_cmp_kv": False},
        {"num_heads_kv": 2},
    ],
)
def test_reject_other_formats(kwargs):
    args = dict(num_heads_q=64, cu_seqlens_q=_i32([0, 1]))
    args.update(kwargs)
    with pytest.raises(ValueError):
        metadata_v2(_i32([1]), _i32([1]), **args)


def test_source_contract_is_checked_before_launch():
    q = torch.empty(2, 8, 512, dtype=torch.bfloat16)
    idx = torch.zeros(2, 1, 128, dtype=torch.int32)
    args = dict(
        ori_kv=torch.empty(1, 128, 1, 544, dtype=torch.uint8),
        cmp_kv=torch.empty(1, 128, 1, 320, dtype=torch.uint8),
        ori_sparse_indices=idx,
        cmp_sparse_indices=idx,
        ori_block_table=_i32([[0]]),
        cmp_block_table=_i32([[0]]),
        cu_seqlens_q=_i32([0, 2]),
        seqused_q=_i32([2]),
        seqused_ori_kv=_i32([2]),
        ori_topk_length=_i32([1, 2]),
        cmp_topk_length=_i32([1, 1]),
        sinks=torch.zeros(8),
        metadata=torch.zeros(2048, dtype=torch.int32),
    )
    with pytest.raises(ValueError, match="NPU tensors"):
        attention_v2(q, 4, **args)
    for name, bad in (
        ("cmp_kv", args["ori_kv"]),
        ("sinks", torch.zeros(16)),
        ("metadata", _i32([0])),
        ("softmax_scale", float("nan")),
        ("cmp_topk_length", _i32([1])),
        ("ori_block_table", _i32([0])),
    ):
        with pytest.raises(ValueError, match=name):
            attention_v2(q, 4, **{**args, name: bad})


@pytest.mark.parametrize("width", [1, 31, 128, 129, 512])
def test_random_compaction_matches_scalar_oracle(width):
    generator = torch.Generator().manual_seed(317)
    rows = 16
    cache = torch.empty(7, 128, 1, 320, dtype=torch.uint8)
    table = torch.randint(-1, 9, (rows, 5), generator=generator, dtype=torch.int32)
    idx = torch.randint(
        -32, 680, (rows, 1, width), generator=generator, dtype=torch.int32
    )
    lengths = torch.randint(
        -1, width + 2, (rows,), generator=generator, dtype=torch.int32
    )
    active = torch.arange(rows) % 3 != 0
    slots, counts = _source._compact(
        cache, table, idx, lengths, torch.arange(rows), active
    )
    for t in range(rows):
        expected = []
        if active[t]:
            for logical in idx[t, 0, : max(0, lengths[t].item())].tolist():
                page, offset = divmod(logical, 128)
                if 0 <= page < 5 and 0 <= table[t, page] < 7:
                    expected.append(table[t, page].item() * 128 + offset)
        assert counts[t].item() == len(expected)
        assert slots[t].tolist() == expected + [0] * (width - len(expected))


def test_native_sources(tmp_path):
    root = Path(__file__).resolve().parents[3]
    build = runpy.run_path(str(root / "packaging/native/build.py"))
    operators, groups = build["load_catalog"]()
    assert {"mqsmla_v2", "mega_mla"} <= set(groups["ds41"])
    for selection in (["mqsmla_v2"], ["mega_mla", "mqsmla_v2"]):
        base = tmp_path / str(len(selection))
        build["materialize_sources"](base / "src", selection, operators)
        build["stage_python_package"](base / "project", base / "src", None)
        ops = base / "project/src/ops"
        assert (ops / "mega_mla_continuous.py").exists() == ("mega_mla" in selection)
        for name in (
            "mixed_quant_sparse_flash_mla_v2",
            "mixed_quant_sparse_flash_mla_metadata_v2",
            "mixed_quant_sparse_flash_mla_v2_kernel",
            "sparse_mla_attention",
            "squeeze_store",
        ):
            assert (ops / f"{name}.py").is_file()
