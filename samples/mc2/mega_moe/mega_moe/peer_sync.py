# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Independent peer addressing, epoch certificates and hardware completion events."""

from cannbotdsl import (
    Buffer,
    Constexpr,
    MemLoc,
    PIPE,
    Tensor,
    comm,
    copy_options,
    dtypes,
    get_block_idx,
    get_subblock_id,
    get_system_cycle,
    host,
    is_aic,
    is_aiv,
    jit,
    kernel,
    mem_copy,
    scalar,
    vec_sync_pipe,
)
from cannbotdsl.lang import range_constexpr, vf
from cannbotdsl.ops import reg
from cannbotdsl.ops.sync import (
    cube_sync_intra_arrive,
    cube_sync_intra_wait,
    cube_sync_notify,
    cube_sync_wait,
    global_sync_all,
    vec_sync_intra_arrive,
    vec_sync_intra_wait,
    vec_sync_notify,
    vec_sync_wait,
)
from cannbotdsl.tensor import (
    from_tensor,
    make_layout,
    make_pointer,
    make_tensor,
    tile_slice,
)

from .layout import (
    CACHE_LINE_WORDS,
    CUBE_EVENT_LANE_OFFSET,
    DESCRIPTOR_EPOCH_STRIDE,
    DESCRIPTOR_LAYER_STRIDE,
    DESCRIPTOR_SEQUENCE_STRIDE,
    DMA_EVENT_ID,
    EPOCH_SEQUENCE_STRIDE,
    FP32_VECTOR_LANES,
    G2_FIX_EVEN_EVENT,
    G2_FIX_ODD_EVENT,
    OWNER_MEMORY_INDEX,
    POLL_PAUSE_CYCLES,
    UINT32_BYTES,
    WORLD_SIZE,
    FlatWindow,
)

CUBE_READY_EVENT = 6
CTRL_CLEAR_MASK = (1 << 60) | (1 << 48)
CUBE_ACQUIRE_EVENT = 7
RESET_TILE_WORDS = 256
CACHE_NOTALLOC_KEEP = 4


def tensor_address(tensor):
    """Return the tensor's actual byte origin through the existing DSL IR bridge."""
    from cannbotdsl._mlir.dialects import cannbotir
    from cannbotdsl.core.ir_transport import unwrap_operand
    from cannbotdsl.core.scalar_conversion import _int64_result

    pointer = cannbotir.extract_pointer(unwrap_operand(tensor))
    return dtypes.uint64(_int64_result(cannbotir.ExtractAddressOp(pointer).res))


@jit
def gm_view(address, element_count: Constexpr[int], element_type: Constexpr):
    return make_tensor(
        make_pointer(element_type, address, MemLoc.GM), make_layout((element_count,))
    )


@jit
def scalar_to_dma():
    scalar.data_barrier()
    vec_sync_notify(PIPE.S, PIPE.MTE2, DMA_EVENT_ID)
    vec_sync_wait(PIPE.S, PIPE.MTE2, DMA_EVENT_ID)


@jit
def dma_out_to_scalar():
    vec_sync_notify(PIPE.MTE3, PIPE.S, DMA_EVENT_ID)
    vec_sync_wait(PIPE.MTE3, PIPE.S, DMA_EVENT_ID)


@jit
def cache_peer_workspaces(peers, island, cross, rank, local):
    for index in range(island.get_peer_count()):
        peer = island.get_peer(index)
        peers[peer.get_rank_id()] = peer.get_mapped_addr(OWNER_MEMORY_INDEX)
    for index in range(cross.get_peer_count()):
        peer = cross.get_peer(index)
        peers[peer.get_rank_id()] = peer.get_mapped_addr(OWNER_MEMORY_INDEX)
    peers[rank] = local


@kernel
def initialize_peer_table_kernel(
    window: Tensor,
    island: comm.UbMemConnection,
    cross: comm.UbMemConnection,
    rank: dtypes.uint64,
):
    if is_aiv():
        if get_block_idx() == 0 and get_subblock_id() == 0:
            peers = Buffer(MemLoc.UB, dtypes.uint64, make_layout((WORLD_SIZE,)))
            cache_peer_workspaces(peers, island, cross, rank, tensor_address(window))
            scalar.data_barrier(scope="ub")
            vec_sync_notify(PIPE.S, PIPE.MTE3, DMA_EVENT_ID)
            vec_sync_wait(PIPE.S, PIPE.MTE3, DMA_EVENT_ID)
            mem_copy(
                from_tensor(
                    window,
                    dtypes.uint64,
                    make_layout((WORLD_SIZE,)),
                    offset=FlatWindow().get_peer_addresses_offset(),
                ),
                peers,
            )
            vec_sync_pipe(PIPE.MTE3)


@host
def initialize_peer_table(
    window: Tensor,
    island: comm.UbMemConnection,
    cross: comm.UbMemConnection,
    rank: dtypes.uint64,
):
    """Write the peer address table for every rank and synchronize before returning."""
    initialize_peer_table_kernel[1](window, island, cross, rank)


@jit
def load_peer_workspaces(peers, window):
    mem_copy(
        peers,
        from_tensor(
            window,
            dtypes.uint64,
            make_layout((WORLD_SIZE,)),
            offset=FlatWindow().get_peer_addresses_offset(),
        ),
    )
    vec_sync_notify(PIPE.MTE2, PIPE.S, DMA_EVENT_ID)
    vec_sync_wait(PIPE.MTE2, PIPE.S, DMA_EVENT_ID)
    scalar.data_barrier(scope="ub")


@jit
def epoch_matches(observed, epoch):
    return dtypes.uint32(observed) == dtypes.uint32(epoch)


@jit
def epoch_reached(observed, epoch):
    return (
        dtypes.uint32(observed) != 0
        and dtypes.int32(dtypes.uint32(observed) - dtypes.uint32(epoch)) >= 0
    )


@jit
def epoch_sequence(epoch, sequence, stride: Constexpr[int] = EPOCH_SEQUENCE_STRIDE):
    return dtypes.uint64(dtypes.uint32(epoch)) * stride + dtypes.uint64(sequence)


@jit
def sequence_reached(observed, epoch, sequence):
    return observed // EPOCH_SEQUENCE_STRIDE == dtypes.uint64(
        dtypes.uint32(epoch)
    ) and observed % EPOCH_SEQUENCE_STRIDE >= dtypes.uint64(sequence)


@jit
def read_word(address):
    return scalar.load_bypass(gm_view(address, 1, dtypes.int32).ptr(0))


@jit
def publish(address, value):
    """Publish one synchronization value to GM for peer visibility."""
    scalar.vec_store_bypass(
        gm_view(address, 1, dtypes.int32).ptr(0), dtypes.int32(value)
    )


@jit
def poll_pause():
    until = get_system_cycle() + POLL_PAUSE_CYCLES
    while get_system_cycle() < until:
        pass


@jit
def wait_word(address, epoch, peer: Constexpr[bool] = False):
    """Poll one synchronization word until the requested epoch/sequence is observed."""
    seen = read_word(address)
    while (peer and not epoch_reached(seen, epoch)) or (
        not peer and not epoch_matches(seen, epoch)
    ):
        poll_pause()
        seen = read_word(address)
    scalar_to_dma()


@jit
def control_address(control, index):
    return dtypes.int64(tensor_address(control)) + dtypes.int64(index) * UINT32_BYTES


@jit
def cube_ready(control, index, epoch):
    """Mark one cube task ready for the current epoch."""
    cube_sync_notify(PIPE.FIXPIPE, PIPE.S, CUBE_READY_EVENT)
    cube_sync_wait(PIPE.FIXPIPE, PIPE.S, CUBE_READY_EVENT)
    scalar.cube_store_bypass(control.ptr(index), dtypes.int32(epoch))


@jit
def cube_wait(control, index, epoch, counter: Constexpr[bool] = False):
    """Wait until the cube task for the current epoch is ready."""
    value = scalar.load_bypass(control.ptr(index))
    while (counter and value < epoch) or (
        not counter and not epoch_matches(value, epoch)
    ):
        poll_pause()
        value = scalar.load_bypass(control.ptr(index))
    cube_sync_notify(PIPE.S, PIPE.MTE2, CUBE_ACQUIRE_EVENT)
    cube_sync_wait(PIPE.S, PIPE.MTE2, CUBE_ACQUIRE_EVENT)


@jit
def advance_lane_epoch(
    comm_context, core, sub, cube_cores: Constexpr[int], vector_subcores: Constexpr[int]
):
    """Advance this lane's epoch counter and return the new value."""
    lane = dtypes.int64(cube_cores) + core * vector_subcores + dtypes.int64(sub)
    if is_aic():
        lane = core
    slot = from_tensor(
        comm_context,
        dtypes.uint64,
        make_layout((1,)),
        offset=FlatWindow().get_context_lane_epoch_offset(lane),
    )
    generation = scalar.load_bypass(slot.ptr(0)) + dtypes.uint64(1)
    if dtypes.uint32(generation) == 0:
        generation += dtypes.uint64(1)
    if is_aic():
        scalar.cube_store_bypass(slot.ptr(0), generation)
    else:
        scalar.vec_store_bypass(slot.ptr(0), generation)
    return dtypes.int64(dtypes.uint32(generation))


@jit
def reset_reused_epoch(control, window, core, sub, cube_cores: Constexpr[int]):
    """Clear sparse certificates on uint32 rollover, preserving peer tables and tail inboxes."""
    global_sync_all()
    if is_aiv():
        if sub == 0:
            zero = Buffer(MemLoc.UB, dtypes.int32, make_layout((RESET_TILE_WORDS,)))
            with vf(mode="simd"):
                mask = reg.full_mask()
                for offset in range(0, RESET_TILE_WORDS, FP32_VECTOR_LANES):
                    reg.vstore(
                        zero,
                        offset,
                        reg.vdups(dtypes.int32(0), dtype=dtypes.int32),
                        mask,
                    )
            ws = FlatWindow()
            before = from_tensor(
                control, dtypes.int32, make_layout((ws.get_lane_epoch_word_offset(),))
            )
            after_begin = (
                ws.get_lane_epoch_word_offset() + ws.get_lane_epochs_word_count()
            )
            after = from_tensor(
                control,
                dtypes.int32,
                make_layout((control.shape[0] - after_begin,)),
                offset=after_begin * UINT32_BYTES,
            )
            ready = from_tensor(
                window,
                dtypes.int32,
                make_layout((ws.get_partial_ready_bytes() // UINT32_BYTES,)),
                offset=ws.get_partial_ready_offset(),
            )
            for tile in range(
                core,
                (before.shape[0] + RESET_TILE_WORDS - 1) // RESET_TILE_WORDS,
            ):
                dst = tile_slice(before, (RESET_TILE_WORDS,), (tile,))
                mem_copy(dst, zero[: dst.shape[0]])
            for tile in range(
                core,
                (after.shape[0] + RESET_TILE_WORDS - 1) // RESET_TILE_WORDS,
            ):
                dst = tile_slice(after, (RESET_TILE_WORDS,), (tile,))
                mem_copy(dst, zero[: dst.shape[0]])
            for tile in range(
                core,
                (ready.shape[0] + RESET_TILE_WORDS - 1) // RESET_TILE_WORDS,
            ):
                dst = tile_slice(ready, (RESET_TILE_WORDS,), (tile,))
                mem_copy(dst, zero[: dst.shape[0]])
    global_sync_all()


@jit
def descriptor_row(control, core, sequence):
    return from_tensor(
        control,
        dtypes.uint64,
        make_layout((1,)),
        offset=FlatWindow().get_descriptor_word_offset(core, sequence) * UINT32_BYTES,
    )


@jit
def publish_descriptor(control, core, sequence, epoch, task, layer: Constexpr[int]):
    value = epoch_sequence(
        epoch,
        dtypes.uint64(sequence + 1) * DESCRIPTOR_SEQUENCE_STRIDE
        + dtypes.uint64(task)
        + dtypes.uint64((layer - 1) * DESCRIPTOR_LAYER_STRIDE),
    )
    scalar.vec_store_bypass(descriptor_row(control, core, sequence).ptr(0), value)


@jit
def wait_descriptor(control, core, sequence, epoch):
    row = descriptor_row(control, core, sequence)
    expected = epoch_sequence(epoch, sequence + 1, DESCRIPTOR_EPOCH_STRIDE)
    value = scalar.load_bypass(row.ptr(0))
    while value // DESCRIPTOR_SEQUENCE_STRIDE != expected:
        poll_pause()
        value = scalar.load_bypass(row.ptr(0))
    return dtypes.int64(value % DESCRIPTOR_SEQUENCE_STRIDE)


@jit
def issued_row(control, core):
    return from_tensor(
        control,
        dtypes.uint64,
        make_layout((1,)),
        offset=FlatWindow().get_epilogue_issued_word_offset(core) * UINT32_BYTES,
    )


@jit
def g2_fix_issued_row(control, core):
    return from_tensor(
        control,
        dtypes.uint64,
        make_layout((1,)),
        offset=FlatWindow().get_g2_fix_issued_word_offset(core) * UINT32_BYTES,
    )


@jit
def seed_g2_fix_credits():
    vec_sync_intra_arrive(PIPE.S, G2_FIX_EVEN_EVENT)
    vec_sync_intra_arrive(PIPE.S, G2_FIX_ODD_EVENT)


@jit
def acquire_g2_fix_credit(task, cube_cores: Constexpr[int]):
    if (task // cube_cores) % 2 == 0:
        cube_sync_intra_wait(PIPE.S, G2_FIX_EVEN_EVENT)
        cube_sync_intra_wait(PIPE.S, G2_FIX_EVEN_EVENT + CUBE_EVENT_LANE_OFFSET)
    else:
        cube_sync_intra_wait(PIPE.S, G2_FIX_ODD_EVENT)
        cube_sync_intra_wait(PIPE.S, G2_FIX_ODD_EVENT + CUBE_EVENT_LANE_OFFSET)


@jit
def issue_g2_fix_completion(control, core, task, epoch, cube_cores: Constexpr[int]):
    if (task // cube_cores) % 2 == 0:
        cube_sync_intra_arrive(PIPE.FIXPIPE, G2_FIX_EVEN_EVENT)
        cube_sync_intra_arrive(PIPE.FIXPIPE, G2_FIX_EVEN_EVENT + CUBE_EVENT_LANE_OFFSET)
    else:
        cube_sync_intra_arrive(PIPE.FIXPIPE, G2_FIX_ODD_EVENT)
        cube_sync_intra_arrive(PIPE.FIXPIPE, G2_FIX_ODD_EVENT + CUBE_EVENT_LANE_OFFSET)
    scalar.cube_store_bypass(
        g2_fix_issued_row(control, core).ptr(0),
        epoch_sequence(epoch, task // cube_cores + 1),
    )


@jit
def wait_g2_fix_completion(task, cube_cores: Constexpr[int]):
    if (task // cube_cores) % 2 == 0:
        vec_sync_intra_wait(PIPE.S, G2_FIX_EVEN_EVENT)
    else:
        vec_sync_intra_wait(PIPE.S, G2_FIX_ODD_EVENT)


@jit
def release_g2_fix_credit(task, cube_cores: Constexpr[int]):
    if (task // cube_cores) % 2 == 0:
        vec_sync_intra_arrive(PIPE.S, G2_FIX_EVEN_EVENT)
    else:
        vec_sync_intra_arrive(PIPE.S, G2_FIX_ODD_EVENT)


@jit
def drain_g2_fix_credits():
    cube_sync_intra_wait(PIPE.S, G2_FIX_EVEN_EVENT)
    cube_sync_intra_wait(PIPE.S, G2_FIX_EVEN_EVENT + CUBE_EVENT_LANE_OFFSET)
    cube_sync_intra_wait(PIPE.S, G2_FIX_ODD_EVENT)
    cube_sync_intra_wait(PIPE.S, G2_FIX_ODD_EVENT + CUBE_EVENT_LANE_OFFSET)


@jit
def advance_weight_g2_completion(
    control, core, task, epoch, cube_cores: Constexpr[int]
):
    if sequence_reached(
        scalar.load_bypass(g2_fix_issued_row(control, core).ptr(0)),
        epoch,
        task // cube_cores + 1,
    ):
        wait_g2_fix_completion(task, cube_cores)
        release_g2_fix_credit(task, cube_cores)
        task += cube_cores
    return task


@jit
def publish_and_wait_peer_done_local(peers, window, rank, epoch):
    ws = FlatWindow()
    for peer in range_constexpr(WORLD_SIZE):
        destination = (
            dtypes.int64(peers[peer])
            + ws.get_combine_ready_offset()
            + rank * ws.get_sync_slot_stride_bytes()
        )
        scalar.vec_store_bypass(
            gm_view(destination, 1, dtypes.int32).ptr(0), dtypes.int32(epoch)
        )
    scalar.data_barrier(scope="gm")
    flags = Buffer(MemLoc.UB, dtypes.int32, make_layout((WORLD_SIZE, CACHE_LINE_WORDS)))
    ready = dtypes.int32(0)
    while ready == 0:
        scalar_to_dma()
        mem_copy(
            from_tensor(
                flags, dtypes.int32, make_layout((WORLD_SIZE * CACHE_LINE_WORDS,))
            ),
            gm_view(
                dtypes.int64(tensor_address(window)) + ws.get_combine_ready_offset(),
                ws.get_combine_ready_bytes() // UINT32_BYTES,
                dtypes.int32,
            ),
            options=copy_options(l2_cache_ctl=CACHE_NOTALLOC_KEEP),
        )
        vec_sync_notify(PIPE.MTE2, PIPE.S, DMA_EVENT_ID)
        vec_sync_wait(PIPE.MTE2, PIPE.S, DMA_EVENT_ID)
        ready = dtypes.int32(1)
        for peer in range_constexpr(WORLD_SIZE):
            if not epoch_reached(flags[peer, 0], epoch):
                ready = dtypes.int32(0)
    scalar_to_dma()
