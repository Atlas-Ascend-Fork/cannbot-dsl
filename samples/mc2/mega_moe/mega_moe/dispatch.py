# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


"""Token dispatch staging, route readiness and remote pulls."""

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
from cannbotdsl.lang import vf
from cannbotdsl.ops import reg
from cannbotdsl.tensor import from_tensor, make_layout

from .layout import (
    BASE_M,
    CACHE_LINE_WORDS,
    DISPATCHED,
    FP32_ELEMENT_BITS,
    FP32_VECTOR_LANES,
    GLOBAL_TOKENS,
    INPUT_SOURCE_READY,
    INPUTS_READY,
    LOCAL_ROUTES,
    POOL_BEGIN,
    POOL_EXPERT,
    POOL_VALID,
    PREFETCH_DONE,
    ROUTED_HIDDEN,
    ROUTED_SCALES,
    ROUTE_CAPACITY,
    ROUTE_FIELDS,
    ROUTES,
    ROUTE_READY,
    TASK_CORE_ROTATION,
    TOP_K,
    UINT32_BYTES,
    WORLD_SIZE,
    FlatWindow,
)
from .peer_sync import (
    control_address,
    dma_out_to_scalar,
    epoch_matches,
    epoch_sequence,
    gm_view,
    poll_pause,
    publish,
    read_word,
    tensor_address,
    wait_word,
)
from .comm_contract import (
    PULL_GROUP_SIZE,
    PULL_ROW_QUANTUM,
    PULL_MARKER_WORD,
    PULL_SUBMITTED,
    PULL_COMPLETE,
)


@jit
def stage_input(ids, q, sf, window, epoch):
    """Publish local activation rows into the communication window for all peers."""
    ws = FlatWindow()
    local = tensor_address(window)
    id_count = ws.get_expert_ids_bytes() // UINT32_BYTES
    q_bytes = ws.get_routed_q_bytes()
    sf_bytes = ws.get_routed_sf_bytes()
    idub = Buffer(MemLoc.UB, dtypes.int32, make_layout((id_count,)))
    qub = Buffer(MemLoc.UB, dtypes.uint8, make_layout((q_bytes,)))
    sub = Buffer(MemLoc.UB, dtypes.uint8, make_layout((sf_bytes,)))
    mem_copy(idub, from_tensor(ids, dtypes.int32, make_layout((id_count,))))
    mem_copy(gm_view(local + ws.get_expert_ids_offset(), id_count, dtypes.int32), idub)
    dma_out_to_scalar()
    publish(local + ws.get_ids_ready_offset(), epoch)
    mem_copy(qub, from_tensor(q, dtypes.uint8, make_layout((q_bytes,))))
    mem_copy(gm_view(local + ws.get_routed_q_offset(), q_bytes, dtypes.uint8), qub)
    mem_copy(sub, from_tensor(sf, dtypes.uint8, make_layout((sf_bytes,))))
    mem_copy(gm_view(local + ws.get_routed_sf_offset(), sf_bytes, dtypes.uint8), sub)
    dma_out_to_scalar()
    publish(local + ws.get_input_ready_offset(), epoch)


@jit
def stage_combine(weights, inverse, window):
    """Publish combine weights and inverse metadata into the owner window."""
    probabilities = Buffer(MemLoc.UB, dtypes.float32, make_layout((LOCAL_ROUTES,)))
    zeros = Buffer(MemLoc.UB, dtypes.int32, make_layout((ROUTE_CAPACITY,)))
    with vf(mode="simd"):
        mask = reg.full_mask()
        for col in range(0, ROUTE_CAPACITY, FP32_VECTOR_LANES):
            reg.vstore(zeros, col, reg.vdups(dtypes.int32(0), dtype=dtypes.int32), mask)
    mem_copy(inverse, zeros)
    mem_copy(
        probabilities,
        from_tensor(weights, dtypes.float32, make_layout((LOCAL_ROUTES,))),
    )
    mem_copy(
        gm_view(
            tensor_address(window) + FlatWindow().get_combine_weights_offset(),
            LOCAL_ROUTES,
            dtypes.float32,
        ),
        probabilities,
    )


@jit
def expert_routes_ready(control, block, epoch):
    expert = dtypes.int64(read_word(control_address(control, POOL_EXPERT + block)))
    ready = dtypes.int32(0)
    if epoch_matches(
        read_word(control_address(control, ROUTE_READY + expert * CACHE_LINE_WORDS)),
        epoch,
    ):
        ready = dtypes.int32(1)
    return ready


@jit
def pull_client_ring_rows(
    control, peers, block, recv_q, recv_sf, routes, first, end, packets, inverse
):
    ws = FlatWindow()
    expert = dtypes.int64(read_word(control_address(control, POOL_EXPERT + block)))
    begin = dtypes.int64(read_word(control_address(control, POOL_BEGIN + block)))
    for row in range(first, end, PULL_GROUP_SIZE):
        route = dtypes.int64(
            read_word(
                control_address(control, ROUTES + expert * GLOBAL_TOKENS + begin + row)
            )
        )
        peer = dtypes.int64(peers[route // LOCAL_ROUTES])
        token = (route % LOCAL_ROUTES) // TOP_K
        incoming = packets.next_write()
        mem_copy(
            from_tensor(incoming, dtypes.uint8, make_layout((ROUTED_HIDDEN,))),
            gm_view(
                peer
                + ws.get_routed_q_offset()
                + token * ws.get_routed_q_stride_bytes(),
                ROUTED_HIDDEN,
                dtypes.uint8,
            ),
        )
        mem_copy(
            from_tensor(
                incoming,
                dtypes.uint8,
                make_layout((ROUTED_SCALES,)),
                offset=ROUTED_HIDDEN,
            ),
            gm_view(
                peer
                + ws.get_routed_sf_offset()
                + token * ws.get_routed_sf_stride_bytes(),
                ROUTED_SCALES,
                dtypes.uint8,
            ),
        )
        outgoing = packets.next_read()
        mem_copy(
            from_tensor(
                recv_q,
                dtypes.uint8,
                make_layout((ROUTED_HIDDEN,)),
                offset=(block * BASE_M + row) * ROUTED_HIDDEN,
            ),
            from_tensor(outgoing, dtypes.uint8, make_layout((ROUTED_HIDDEN,))),
        )
        mem_copy(
            from_tensor(
                recv_sf,
                dtypes.uint8,
                make_layout((ROUTED_SCALES,)),
                offset=(block * BASE_M + row) * ROUTED_SCALES,
            ),
            from_tensor(
                outgoing,
                dtypes.uint8,
                make_layout((ROUTED_SCALES,)),
                offset=ROUTED_HIDDEN,
            ),
        )
        scalar.vec_store_bypass(
            routes.ptr((block * BASE_M + row) * ROUTE_FIELDS), dtypes.int32(route)
        )
        scalar.vec_store_bypass(
            inverse.ptr(route), dtypes.int32(block * BASE_M + row + 1)
        )


@jit
def pull_client_event_step(
    control,
    peers,
    recv_q,
    recv_sf,
    routes,
    core,
    batch,
    blocks,
    epoch,
    row,
    pending,
    packets,
    inverse,
    marker_source,
    cube_cores: Constexpr[int],
):
    worker = (core + TASK_CORE_ROTATION) % cube_cores
    block = batch * (cube_cores // PULL_GROUP_SIZE) + worker // PULL_GROUP_SIZE
    finished = dtypes.int32(0)
    if block >= blocks:
        finished = dtypes.int32(1)
    elif pending == PULL_SUBMITTED:
        ready = dtypes.int32(1)
        marker = from_tensor(
            control,
            dtypes.uint64,
            make_layout((1,)),
            offset=(PREFETCH_DONE + core * CACHE_LINE_WORDS + PULL_MARKER_WORD)
            * UINT32_BYTES,
        )
        expected = epoch_sequence(epoch, batch + 1)
        if scalar.load_bypass(marker.ptr(0)) != expected:
            ready = dtypes.int32(0)
        if ready != 0:
            scalar.data_barrier(scope="gm")
            scalar.vec_store_bypass(
                control.ptr(DISPATCHED + block * CACHE_LINE_WORDS + 1),
                dtypes.int32(1),
                atomic_add=True,
            )
            pending = dtypes.int32(PULL_COMPLETE)
            finished = dtypes.int32(1)
    elif expert_routes_ready(control, block, epoch) != 0:
        valid = dtypes.int64(read_word(control_address(control, POOL_VALID + block)))
        end = row + PULL_GROUP_SIZE * PULL_ROW_QUANTUM
        if end > valid:
            end = valid
        pull_client_ring_rows(
            control, peers, block, recv_q, recv_sf, routes, row, end, packets, inverse
        )
        row += PULL_GROUP_SIZE * PULL_ROW_QUANTUM
        if row >= valid:
            with vf(mode="simd"):
                full = reg.full_mask()
                reg.vstore(
                    marker_source,
                    0,
                    reg.vdups(dtypes.int32(epoch), dtype=dtypes.int32),
                    full,
                )
                first, _ = reg.update_mask(1, elem_bits=FP32_ELEMENT_BITS)
                reg.vstore(
                    marker_source,
                    0,
                    reg.vdups(dtypes.int32(batch + 1), dtype=dtypes.int32),
                    first,
                )
            vec_sync_pipe(PIPE.MTE3)
            marker = from_tensor(
                control,
                dtypes.uint64,
                make_layout((1,)),
                offset=(PREFETCH_DONE + core * CACHE_LINE_WORDS + PULL_MARKER_WORD)
                * UINT32_BYTES,
            )
            mem_copy(
                marker, from_tensor(marker_source, dtypes.uint64, make_layout((1,)))
            )
            pending = dtypes.int32(PULL_SUBMITTED)
    return row, pending, finished


@jit
def confirm_comm_inputs(control, peers, core, epoch):
    if core < WORLD_SIZE:
        wait_word(
            dtypes.int64(peers[core]) + FlatWindow().get_input_ready_offset(), epoch
        )
        publish(
            control_address(control, INPUT_SOURCE_READY + core * CACHE_LINE_WORDS),
            epoch,
        )
    if core == 0:
        for source in range(WORLD_SIZE):
            seen = read_word(
                control_address(control, INPUT_SOURCE_READY + source * CACHE_LINE_WORDS)
            )
            while not epoch_matches(seen, epoch):
                poll_pause()
                seen = read_word(
                    control_address(
                        control, INPUT_SOURCE_READY + source * CACHE_LINE_WORDS
                    )
                )
        scalar.data_barrier(scope="gm")
        publish(control_address(control, INPUTS_READY), epoch)
