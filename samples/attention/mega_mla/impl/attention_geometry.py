# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Host geometry validation and compressed-cache decode strategy selection.

The policy uses public tensor geometry; it never copies device index or length
values to the host.
"""

from numbers import Integral


SUPPORTED_QUERY_HEADS = (8, 16, 64)
HEAD_DIM = 512
ATTENTION_K_ALIGNMENT = 128
# Maximum index storage retained by the M64 adapter alongside its live rings.
# Larger index domains stream through the N64 adapter's bounded index channel.
NATIVE_INDEX_CACHE_BYTES = 10 * 1024


def validate_aic_grid(grid, physical_cores=None):
    """Accept positive AIC counts, bounded by the input device when available."""
    if isinstance(grid, bool) or not isinstance(grid, Integral) or grid <= 0:
        raise ValueError("grid must be a positive integer")
    if physical_cores is not None and grid > physical_cores:
        raise ValueError(
            f"grid={grid} exceeds the input device's physical AIC count {physical_cores}"
        )
    return int(grid)


def validate_cache_layout(name, cache, record_bytes, *, page_size=None):
    """Accept tightly packed records with an independent, nonoverlapping page stride.

    Inspect the original tensor only: page padding is neither copied nor included
    in logical row indices. A nonzero storage offset is already part of data_ptr.
    """
    if (
        cache.ndim != 4
        or cache.shape[0] <= 0
        or cache.shape[1] <= 0
        or tuple(cache.shape[2:]) != (1, record_bytes)
    ):
        raise ValueError(f"{name} must have shape [N,page_size,1,{record_bytes}]")
    rows = int(cache.shape[1])
    if page_size is not None and rows != page_size:
        raise ValueError(f"{name} page_size must equal {page_size}")
    strides = tuple(cache.stride())
    if (
        strides[1:] != (record_bytes, record_bytes, 1)
        or strides[0] < rows * record_bytes
    ):
        raise ValueError(
            f"{name} requires tight records and stride (S,{record_bytes},{record_bytes},1), "
            "with S >= page_size * record_bytes"
        )
    return rows


def validate_attention_geometry(
    *, k=None, page_size=128, win_len=128, grid=32, tokens=None
):
    """Validate scalar geometry before constructing channels or GM workspace.

    The public K alignment is shared by both online adapters. Window boundaries
    remain identical in cache reads and index masks.
    """
    for name, value in (
        ("k", k),
        ("page_size", page_size),
        ("win_len", win_len),
        ("tokens", tokens),
    ):
        if value is None and name in ("k", "tokens"):
            continue
        if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    validate_aic_grid(grid)
    if win_len % 64 or win_len % page_size:
        raise ValueError("win_len must be a multiple of 64 and page_size")
    if k is not None and (k <= win_len or k % ATTENTION_K_ALIGNMENT):
        raise ValueError("k must exceed win_len and be a multiple of 128")


def validate_query_heads(heads):
    """Reject implicit rounding / bools before allocating or compiling anything."""
    if (
        isinstance(heads, bool)
        or not isinstance(heads, Integral)
        or heads not in SUPPORTED_QUERY_HEADS
    ):
        raise ValueError("heads must be one of 8, 16, 64")
    return int(heads)


def select_resident_projection(
    heads,
    tokens,
    grid,
    *,
    mode="attn",
    rope_dim=64,
    ub_bytes=256 * 1024,
    l1_bytes=512 * 1024,
):
    """Choose an aligned resident M tile from capacity and available N work.

    Each paired AIV consumes half an M tile. Its live C2V/output rings,
    BF16 rounding and rotary buffers consume 4224 bytes per received row.
    P1/P3 stream A and B through four L1 slots, with two scale slots.
    Exact divisors avoid padded query computation and incomplete C2V faces.
    Return zero when streamed M16 tiles provide the required parallelism.
    """
    if (
        mode == "proj"
        or rope_dim != 64
        or heads * HEAD_DIM // 256 < grid
        or (tokens + 15) // 16 >= 2 * grid
    ):
        return 0
    ub_m = 2 * max(0, ub_bytes - 32 * 1024) // 4224
    p1_m = max(0, l1_bytes - (4 * 128 * 512 + 2 * 80 * 128)) // (4 * 512 + 2 * 80)
    p3_m = max(0, l1_bytes - (4 * 256 * 256 + 2 * 40 * 256)) // (4 * 256 + 2 * 40)
    limit = min(tokens, ub_m, p1_m, p3_m)
    for rows in range(limit // 32 * 32, 31, -32):
        if tokens % rows == 0:
            return rows
    return 0


def select_split_kv_parts(
    heads,
    tokens,
    grid,
    k,
    *,
    win_len=128,
    indexed=True,
):
    """Partition a query's KV stream only when the launch has spare AICs.

    M64 uses N128 with complete window tiles; the logical M8/M16 and
    general-page adapter uses N64. Both publish the same FP32 partial ABI.
    """
    tile_n = (
        128
        if use_native_attention(heads, win_len, indexed, tokens=tokens, grid=grid, k=k)
        else 64
    )
    return max(1, min(grid // tokens, k // tile_n))


def use_native_attention(heads, win_len, indexed, *, tokens=1, grid=32, k=640):
    """M64 can split its heads across paired AIVs without padding."""
    index_rows = (tokens + grid - 1) // grid
    return (
        heads == 64
        and indexed
        and win_len % 128 == 0
        and index_rows * k * 4 <= NATIVE_INDEX_CACHE_BYTES
    )


COMPRESSED_PREDECODE_MIN_ROWS = 4096
COMPRESSED_DECODE_STRATEGIES = ("auto", "predecode", "indexed")


def choose_compressed_cache_decode_strategy(
    tokens,
    cache_rows,
    topk,
    strategy="auto",
    *,
    heads=None,
    grid=None,
    page_size=None,
    win_len=None,
    mode="attn",
    has_lengths=False,
):
    """Choose from public geometry without copying device lengths to the host.

    Compare the physical pool with the selected record work count. The
    4096-row floor amortizes the predecode setup for small pools uniformly.
    No device lengths or index values are copied back to the host.
    """
    if strategy not in COMPRESSED_DECODE_STRATEGIES:
        raise ValueError("cmp_decode_strategy must be auto, predecode or indexed")
    for name, value in (("tokens", tokens), ("cache_rows", cache_rows), ("topk", topk)):
        if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    if strategy != "auto":
        return strategy
    limit = max(COMPRESSED_PREDECODE_MIN_ROWS, int(tokens) * int(topk))
    return "indexed" if int(cache_rows) > limit else "predecode"


def select_merge_rows(tokens, heads, parts, workers, ub_bytes):
    """Batch adjacent heads without increasing the slowest AIV's row count."""
    max_load = (tokens * heads + workers - 1) // workers
    rows, candidate = 1, 2
    while candidate <= heads:
        load = (
            (tokens * heads + workers * candidate - 1)
            // (workers * candidate)
            * candidate
        )
        storage = candidate * (parts * (512 * 4 + 8 * 4 + 4) + 512 * 2)
        if (
            heads % candidate == 0
            and load <= max_load
            and storage <= ub_bytes - 16 * 1024
        ):
            rows = candidate
        candidate *= 2
    return rows
