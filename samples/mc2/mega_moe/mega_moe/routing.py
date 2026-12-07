# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


"""Routing metadata and routed task partitioning."""

from cannbotdsl import (
    Buffer,
    Constexpr,
    MemLoc,
    PIPE,
    dtypes,
    jit,
    mem_copy,
    scalar,
    vec_sync_pipe,
)
from cannbotdsl.lang import range_constexpr, vf
from cannbotdsl.ops import reg, simt
from cannbotdsl.tensor import from_tensor, make_layout

from .layout import (
    ACT_PROGRESS_BASE,
    ACT_PROGRESS_STRIDE,
    BASE_M,
    CACHE_LINE_WORDS,
    COUNTS,
    DISPATCHED,
    DOWN_TILES,
    EXPERT_COUNT,
    FRAGMENT_ROWS,
    FRAG_BEGIN,
    FRAG_BLOCK,
    FRAG_COUNT,
    FRAG_PART,
    G2_DONE,
    GATE_UP_TILES,
    GLOBAL_TOKENS,
    IDS_CACHE,
    IDS_READY,
    LOCAL_EXPERTS,
    LOCAL_ROUTES,
    META_READY,
    OFFSETS,
    POOL_BEGIN,
    POOL_COUNT,
    POOL_EXPERT,
    POOL_VALID,
    ROUTES,
    ROUTE_READY,
    SCALE_SCRATCH_STRIDE_WORDS,
    STATS_READY,
    TAIL_G1_ROTATION,
    TOKEN_COUNT,
    UINT32_BYTES,
    WORLD_SIZE,
    FlatWindow,
)
from .peer_sync import (
    control_address,
    dma_out_to_scalar,
    epoch_matches,
    gm_view,
    poll_pause,
    publish,
    read_word,
    scalar_to_dma,
    wait_word,
)
from .comm_contract import (
    SCAN_LOG2_LANES,
    BLOCK_ROW_SHIFT,
    FRAGMENT_ROW_SHIFT,
    METADATA_THREADS,
    FINAL_BLOCK_SLOT,
)


@jit
def routed_task_count(blocks, task_core, cube_cores: Constexpr[int]):
    gate_up_tasks = blocks * GATE_UP_TILES
    tail_worker = (task_core + TAIL_G1_ROTATION) % cube_cores
    return (
        gate_up_tasks // cube_cores
        + dtypes.int64(tail_worker < gate_up_tasks % cube_cores)
        + (blocks * DOWN_TILES + cube_cores - 1 - task_core) // cube_cores
    )


@jit
def scan_vector(values, lanes):
    full = reg.full_mask()
    zeros = reg.vdups(dtypes.uint32(0), dtype=dtypes.uint32)
    scan = values
    for logarithm in range_constexpr(SCAN_LOG2_LANES):
        step = 1 << logarithm
        indices = reg.vsub(
            reg.vmaxs(lanes, dtypes.uint32(step), mask=full),
            reg.vdups(dtypes.uint32(step), dtype=dtypes.uint32),
            mask=full,
        )
        shifted = reg.vgather_reg(scan, indices)
        scan = reg.vadd(
            scan,
            reg.vselect(
                shifted,
                zeros,
                cond_mask=reg.vges(lanes, dtypes.uint32(step), mask=full),
            ),
            mask=full,
        )
    return scan


@jit
def metadata_simt_routes(control, ids, rank, source):
    counts = Buffer(MemLoc.UB, dtypes.int32, make_layout((LOCAL_EXPERTS,)))
    target = dtypes.int32(rank * LOCAL_EXPERTS)
    vec_sync_pipe(PIPE.MTE2)
    with vf(mode="simt", thread=METADATA_THREADS):
        tid = simt.thread_idx()[0]
        if tid < LOCAL_EXPERTS:
            counts[tid] = dtypes.int32(0)
        simt.syncthreads()
        for index in range(tid, LOCAL_ROUTES, METADATA_THREADS):
            expert = ids[index] - target
            if expert >= 0 and expert < LOCAL_EXPERTS:
                slot = simt.atomic_add(counts.ptr(expert), dtypes.int32(1))
                simt.l2cache_store(
                    control.ptr(
                        ROUTES + expert * GLOBAL_TOKENS + source * TOKEN_COUNT + slot
                    ),
                    dtypes.int32(source * LOCAL_ROUTES + index),
                )
        simt.threadfence()
    vec_sync_pipe(PIPE.V)
    scalar.data_barrier(scope="gm")
    mem_copy(
        from_tensor(
            control,
            dtypes.int32,
            make_layout((LOCAL_EXPERTS,)),
            offset=(IDS_CACHE + source * LOCAL_ROUTES) * UINT32_BYTES,
        ),
        counts,
    )
    dma_out_to_scalar()


@jit
def metadata_simt_finalize(control, counts):
    scratch = Buffer(
        MemLoc.UB, dtypes.int32, make_layout((SCALE_SCRATCH_STRIDE_WORDS,))
    )
    totals = Buffer(MemLoc.UB, dtypes.int32, make_layout((LOCAL_EXPERTS,)))
    first_blocks = Buffer(MemLoc.UB, dtypes.uint32, make_layout((LOCAL_EXPERTS,)))
    first_fragments = Buffer(MemLoc.UB, dtypes.uint32, make_layout((LOCAL_EXPERTS,)))
    with vf(mode="simd"):
        mask = reg.full_mask()
        values = reg.vload(counts, 0)
        for source in range(1, WORLD_SIZE):
            values = reg.vadd(
                values, reg.vload(counts, source * LOCAL_EXPERTS), mask=mask
            )
        values = reg.vreinterpret(values, dtypes.uint32)
        blocks = reg.vshr(
            reg.vadds(values, dtypes.uint32(BASE_M - 1), mask=mask),
            BLOCK_ROW_SHIFT,
            mask=mask,
        )
        fragments = reg.vshr(
            reg.vadds(values, dtypes.uint32(FRAGMENT_ROWS - 1), mask=mask),
            FRAGMENT_ROW_SHIFT,
            mask=mask,
        )
        lanes = reg.varange(dtypes.uint32(0), dtypes.uint32)
        prefix_b = reg.vsub(scan_vector(blocks, lanes), blocks, mask=mask)
        prefix_f = reg.vsub(scan_vector(fragments, lanes), fragments, mask=mask)
        reg.vstore(totals, 0, reg.vreinterpret(values, dtypes.int32), mask)
        reg.vstore(first_blocks, 0, prefix_b, mask)
        reg.vstore(first_fragments, 0, prefix_f, mask)
    vec_sync_pipe(PIPE.V)
    with vf(mode="simt", thread=LOCAL_EXPERTS):
        expert = simt.thread_idx()[0]
        count = totals[expert]
        control[COUNTS + expert] = count
        blocks = (count + BASE_M - 1) // BASE_M
        fragments = (count + FRAGMENT_ROWS - 1) // FRAGMENT_ROWS
        first_b = dtypes.int32(first_blocks[expert])
        first_f = dtypes.int32(first_fragments[expert])
        prefix_b = first_b + blocks
        prefix_f = first_f + fragments
        control[OFFSETS + expert] = first_b * BASE_M
        for local in range(blocks):
            block = first_b + local
            begin = local * BASE_M
            valid = count - begin
            if valid > BASE_M:
                valid = dtypes.int32(BASE_M)
            control[POOL_EXPERT + block] = dtypes.int32(expert)
            control[POOL_BEGIN + block] = begin
            control[POOL_VALID + block] = valid
            control[G2_DONE + block * DOWN_TILES * CACHE_LINE_WORDS + 1] = dtypes.int32(
                0
            )
            control[DISPATCHED + block * CACHE_LINE_WORDS + 1] = dtypes.int32(0)
            control[ACT_PROGRESS_BASE + block * ACT_PROGRESS_STRIDE] = dtypes.int32(0)
            first = first_f + local * (BASE_M // FRAGMENT_ROWS)
            control[FRAG_BEGIN + block] = first
            for part in range((valid + FRAGMENT_ROWS - 1) // FRAGMENT_ROWS):
                control[FRAG_BLOCK + first + part] = block
                control[FRAG_PART + first + part] = part
        if expert == LOCAL_EXPERTS - 1:
            control[OFFSETS + LOCAL_EXPERTS] = prefix_b * BASE_M
            control[FRAG_BEGIN + prefix_b] = prefix_f
            control[FRAG_COUNT] = prefix_f
            scratch[FINAL_BLOCK_SLOT] = prefix_b
        simt.threadfence()
    vec_sync_pipe(PIPE.V)
    scalar.data_barrier(scope="ub")
    return dtypes.int64(scratch[FINAL_BLOCK_SLOT])


@jit
def metadata_simt_compact(control, counts, core, epoch, cube_cores: Constexpr[int]):
    vec_sync_pipe(PIPE.MTE2)
    with vf(mode="simt", thread=LOCAL_EXPERTS):
        expert = simt.thread_idx()[0]
        if expert % cube_cores == core:
            destination = dtypes.int32(0)
            for source in range(WORLD_SIZE):
                size = counts[source * LOCAL_EXPERTS + expert]
                for slot in range(size):
                    route = simt.l2cache_load(
                        control.ptr(
                            ROUTES
                            + expert * GLOBAL_TOKENS
                            + source * TOKEN_COUNT
                            + slot
                        )
                    )
                    simt.l2cache_store(
                        control.ptr(ROUTES + expert * GLOBAL_TOKENS + destination),
                        route,
                    )
                    destination += 1
            simt.threadfence()
            simt.l2cache_store(
                control.ptr(ROUTE_READY + expert * CACHE_LINE_WORDS),
                dtypes.int32(epoch),
            )
    vec_sync_pipe(PIPE.V)
    scalar.data_barrier(scope="gm")


@jit
def load_metadata_counts(control, counts):
    mem_copy(
        from_tensor(counts, dtypes.int32, make_layout((WORLD_SIZE, LOCAL_EXPERTS))),
        from_tensor(
            control,
            dtypes.int32,
            make_layout((WORLD_SIZE, LOCAL_EXPERTS), stride=(LOCAL_ROUTES, 1)),
            offset=IDS_CACHE * UINT32_BYTES,
        ),
    )


@jit
def build_metadata(control, peers, rank, core, epoch, cube_cores: Constexpr[int]):
    """Build per-core expert block metadata from the peer route table."""
    ws = FlatWindow()
    ids = Buffer(MemLoc.UB, dtypes.int32, make_layout((LOCAL_ROUTES,)))
    counts = Buffer(MemLoc.UB, dtypes.int32, make_layout((EXPERT_COUNT,)))
    if core < WORLD_SIZE:
        peer = dtypes.int64(peers[core])
        wait_word(peer + ws.get_ids_ready_offset(), epoch)
        mem_copy(
            ids, gm_view(peer + ws.get_expert_ids_offset(), LOCAL_ROUTES, dtypes.int32)
        )
        metadata_simt_routes(control, ids, rank, core)
        publish(control_address(control, IDS_READY + core * CACHE_LINE_WORDS), epoch)
    if core == 0:
        for source in range(WORLD_SIZE):
            seen = read_word(
                control_address(control, IDS_READY + source * CACHE_LINE_WORDS)
            )
            while not epoch_matches(seen, epoch):
                poll_pause()
                seen = read_word(
                    control_address(control, IDS_READY + source * CACHE_LINE_WORDS)
                )
        scalar_to_dma()
        publish(control_address(control, STATS_READY), epoch)
        load_metadata_counts(control, counts)
        block = metadata_simt_finalize(control, counts)
        publish(control_address(control, POOL_COUNT), block)
        scalar.data_barrier(scope="gm")
        publish(control_address(control, META_READY), epoch)
    else:
        wait_word(control_address(control, STATS_READY), epoch)
        scalar_to_dma()
        load_metadata_counts(control, counts)
    metadata_simt_compact(control, counts, core, epoch, cube_cores)
