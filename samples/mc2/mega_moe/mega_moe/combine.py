# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


"""Partial send/receive and owner-row combine."""

from cannbotdsl import (
    Buffer,
    Constexpr,
    MemLoc,
    PIPE,
    dtypes,
    get_ctrl,
    jit,
    mem_copy,
    scalar,
    set_ctrl,
    vec_sync_pipe,
)
from cannbotdsl.tensor import from_tensor, make_layout

from .layout import (
    G2_DONE,
    DOWN_TILES,
    BASE_M,
    BF16_BYTES,
    CACHE_LINE_WORDS,
    GLOBAL_TOKENS,
    LOCAL_EXPERTS,
    RANKS_PER_ISLAND,
    ROUTED_HIDDEN,
    ROUTED_SCALES,
    TOKEN_COUNT,
    TOKEN_TRAILER_HEADER_BYTES,
    TOP_K,
    WORLD_SIZE,
    FlatWindow,
)
from .config import QuantConfig
from .peer_sync import (
    CTRL_CLEAR_MASK,
    control_address,
    dma_out_to_scalar,
    epoch_matches,
    gm_view,
    poll_pause,
    read_word,
    scalar_to_dma,
    tensor_address,
)
from .vector_math import combine_owner_row, compact_partial, quantize_row
from .comm_contract import (
    OWNER_PACKET_WORDS,
    SEND_WINDOW_SLOTS,
    SEND_SLOT_WORDS,
    SEND_SLOT_BYTES,
    SEND_WEIGHTS_OFFSET,
    SEND_INDICES_OFFSET,
    SEND_JOB_WORD,
    SEND_SEEN_WORD,
    SEND_LOADED_WORD,
    OWNER_SCALE_WORDS,
    TAIL_RESULT_OFFSET,
    TAIL_PACKET_OFFSET,
    TAIL_SCALE_OFFSET,
    TAIL_SCRATCH_WORDS,
    SOURCE_ORDER_COLUMNS,
    SOURCE_ORDER_ROWS,
    GROUPED_ORDER_COLUMNS,
    GROUPED_ORDER_ROWS,
)


@jit
def block_ready(control, block):
    ready = dtypes.int32(1)
    if (
        read_word(
            control_address(
                control, G2_DONE + block * DOWN_TILES * CACHE_LINE_WORDS + 1
            )
        )
        < DOWN_TILES
    ):
        ready = dtypes.int32(0)
    return ready


@jit
def prepare_partial(peers, source_token, eid, probabilities):
    peer = dtypes.int64(peers[source_token // TOKEN_COUNT])
    token = source_token % TOKEN_COUNT
    scalar_to_dma()
    ws = FlatWindow()
    mem_copy(
        eid[:TOP_K],
        gm_view(
            peer
            + ws.get_expert_ids_offset()
            + token * ws.get_expert_ids_stride_bytes(),
            TOP_K,
            dtypes.int32,
        ),
    )
    mem_copy(
        probabilities[:TOP_K],
        gm_view(
            peer
            + ws.get_combine_weights_offset()
            + token * ws.get_combine_weights_stride_bytes(),
            TOP_K,
            dtypes.float32,
        ),
    )


@jit
def partial_ready(control, inverse, source_token, rank, eid, indices, seen):
    checking = dtypes.int32(1)
    while seen < TOP_K and checking != 0:
        expert = dtypes.int64(eid[seen])
        if expert // LOCAL_EXPERTS == rank:
            encoded = dtypes.int64(
                scalar.load_bypass(inverse.ptr(source_token * TOP_K + seen))
            )
            if encoded == 0:
                checking = dtypes.int32(0)
            elif block_ready(control, (encoded - 1) // BASE_M) == 0:
                checking = dtypes.int32(0)
            else:
                indices[seen] = dtypes.int32(encoded - 1)
        if checking != 0:
            seen += 1
    return seen


@jit
def send_partial(
    peers,
    expert_output,
    source_token,
    rank,
    eid,
    probabilities,
    indices,
    rows,
    result,
    epoch_buffer,
):
    scalar_to_dma()
    count = dtypes.int64(0)
    for slot in range(TOP_K):
        if dtypes.int64(eid[slot]) // LOCAL_EXPERTS == rank:
            index = dtypes.int64(indices[slot])
            mem_copy(
                from_tensor(
                    rows,
                    dtypes.bfloat16,
                    make_layout((ROUTED_HIDDEN,)),
                    offset=count * ROUTED_HIDDEN * BF16_BYTES,
                ),
                from_tensor(
                    expert_output,
                    dtypes.bfloat16,
                    make_layout((ROUTED_HIDDEN,)),
                    offset=index * ROUTED_HIDDEN * BF16_BYTES,
                ),
            )
            indices[count] = dtypes.int32(slot)
            count += 1
    compact_partial(rows, probabilities, indices, result, count)
    peer = dtypes.int64(peers[source_token // TOKEN_COUNT])
    target = (source_token % TOKEN_COUNT) * TOP_K + rank
    ws = FlatWindow()
    mem_copy(
        gm_view(
            peer
            + ws.get_partial_output_offset()
            + target * ws.get_partial_slot_stride_bytes(),
            ROUTED_HIDDEN,
            dtypes.bfloat16,
        ),
        result,
    )
    vec_sync_pipe(PIPE.MTE3)
    mem_copy(
        gm_view(
            peer
            + ws.get_partial_ready_offset()
            + target * ws.get_sync_slot_stride_bytes(),
            CACHE_LINE_WORDS,
            dtypes.int32,
        ),
        epoch_buffer[:CACHE_LINE_WORDS],
    )


@jit
def initialize_send_window(metadata, core, cube_cores: Constexpr[int]):
    for slot in range(SEND_WINDOW_SLOTS):
        metadata[slot * SEND_SLOT_WORDS + SEND_JOB_WORD] = dtypes.int32(
            core + slot * cube_cores
        )
        metadata[slot * SEND_SLOT_WORDS + SEND_SEEN_WORD] = dtypes.int32(0)
        metadata[slot * SEND_SLOT_WORDS + SEND_LOADED_WORD] = dtypes.int32(0)
    return (
        core + SEND_WINDOW_SLOTS * cube_cores,
        dtypes.int64(SEND_WINDOW_SLOTS),
        dtypes.int64(0),
    )


@jit
def send_window_step(
    control,
    peers,
    inverse,
    expert_output,
    metadata,
    rows,
    result,
    epoch_buffer,
    rank,
    group4_order,
    next_job,
    pending,
    cursor,
    cube_cores: Constexpr[int],
):
    """Advance one send-window job and publish its partial results."""
    action = dtypes.int32(0)
    start = cursor
    for attempt in range(SEND_WINDOW_SLOTS):
        slot = (start + attempt) % SEND_WINDOW_SLOTS
        job = dtypes.int64(metadata[slot * SEND_SLOT_WORDS + SEND_JOB_WORD])
        if action == 0 and job < GLOBAL_TOKENS:
            source_token = (
                job % SOURCE_ORDER_COLUMNS
            ) * SOURCE_ORDER_ROWS + job // SOURCE_ORDER_COLUMNS
            if group4_order != 0:
                source_token = (
                    (job % GROUPED_ORDER_COLUMNS) * GROUPED_ORDER_ROWS
                    + RANKS_PER_ISLAND * (job // SOURCE_ORDER_COLUMNS)
                    + (job % SOURCE_ORDER_COLUMNS) // GROUPED_ORDER_COLUMNS
                )
            ids = from_tensor(
                metadata,
                dtypes.int32,
                make_layout((TOP_K,)),
                offset=slot * SEND_SLOT_BYTES,
            )
            weights = from_tensor(
                metadata,
                dtypes.float32,
                make_layout((TOP_K,)),
                offset=slot * SEND_SLOT_BYTES + SEND_WEIGHTS_OFFSET,
            )
            indices = from_tensor(
                metadata,
                dtypes.int32,
                make_layout((TOP_K,)),
                offset=slot * SEND_SLOT_BYTES + SEND_INDICES_OFFSET,
            )
            if metadata[slot * SEND_SLOT_WORDS + SEND_LOADED_WORD] == 0:
                prepare_partial(peers, source_token, ids, weights)
                metadata[slot * SEND_SLOT_WORDS + SEND_LOADED_WORD] = dtypes.int32(1)
                action = dtypes.int32(1)
            else:
                seen = dtypes.int64(metadata[slot * SEND_SLOT_WORDS + SEND_SEEN_WORD])
                seen = partial_ready(
                    control, inverse, source_token, rank, ids, indices, seen
                )
                metadata[slot * SEND_SLOT_WORDS + SEND_SEEN_WORD] = dtypes.int32(seen)
                if seen == TOP_K:
                    send_partial(
                        peers,
                        expert_output,
                        source_token,
                        rank,
                        ids,
                        weights,
                        indices,
                        rows,
                        result,
                        epoch_buffer,
                    )
                    metadata[slot * SEND_SLOT_WORDS + SEND_JOB_WORD] = dtypes.int32(
                        next_job
                    )
                    metadata[slot * SEND_SLOT_WORDS + SEND_SEEN_WORD] = dtypes.int32(0)
                    metadata[slot * SEND_SLOT_WORDS + SEND_LOADED_WORD] = dtypes.int32(
                        0
                    )
                    if next_job >= GLOBAL_TOKENS:
                        pending -= 1
                    next_job += cube_cores
                    cursor = (slot + 1) % SEND_WINDOW_SLOTS
                    action = dtypes.int32(1)
    return next_job, pending, cursor, action


@jit
def partials_ready(window, token, epoch, seen):
    ws = FlatWindow()
    base = (
        dtypes.int64(tensor_address(window))
        + ws.get_partial_ready_offset()
        + token * TOP_K * ws.get_sync_slot_stride_bytes()
    )
    checking = dtypes.int32(1)
    while seen < WORLD_SIZE and checking != 0:
        if epoch_matches(
            read_word(base + seen * ws.get_sync_slot_stride_bytes()), epoch
        ):
            seen += 1
        else:
            checking = dtypes.int32(0)
    return seen


@jit
def receive_partials(
    window,
    token,
    rank,
    out_q,
    out_sf,
    rows,
    result,
    packet,
    scales,
    quant: Constexpr[QuantConfig],
):
    """Pull and accumulate owner partial results for one token."""
    scalar_to_dma()
    mem_copy(
        rows[: WORLD_SIZE * ROUTED_HIDDEN],
        gm_view(
            dtypes.int64(tensor_address(window))
            + FlatWindow().get_partial_output_offset()
            + token * TOP_K * FlatWindow().get_partial_slot_stride_bytes(),
            WORLD_SIZE * ROUTED_HIDDEN,
            dtypes.bfloat16,
        ),
    )
    combine_owner_row(rows, result, rank, ROUTED_HIDDEN)
    quantize_row(packet, result, scales, quant)
    mem_copy(
        from_tensor(
            out_q,
            dtypes.uint8,
            make_layout((ROUTED_HIDDEN,)),
            offset=token * ROUTED_HIDDEN,
        ),
        from_tensor(packet, dtypes.uint8, make_layout((ROUTED_HIDDEN,))),
    )
    mem_copy(
        from_tensor(
            out_sf,
            dtypes.uint8,
            make_layout((ROUTED_SCALES,)),
            offset=token * ROUTED_SCALES,
        ),
        from_tensor(
            packet,
            dtypes.uint8,
            make_layout((ROUTED_SCALES,)),
            offset=ROUTED_HIDDEN + TOKEN_TRAILER_HEADER_BYTES,
        ),
    )


@jit
def partial_owner_tail(
    window, core, rank, epoch, out_q, out_sf, quant: Constexpr[QuantConfig], cube_cores
):
    saved = get_ctrl()
    set_ctrl(saved & ~CTRL_CLEAR_MASK)
    scratch = Buffer(MemLoc.UB, dtypes.uint32, make_layout((TAIL_SCRATCH_WORDS,)))
    rows = from_tensor(
        scratch, dtypes.bfloat16, make_layout((WORLD_SIZE * ROUTED_HIDDEN,))
    )
    result = from_tensor(
        scratch,
        dtypes.bfloat16,
        make_layout((ROUTED_HIDDEN,)),
        offset=TAIL_RESULT_OFFSET,
    )
    packet = from_tensor(
        scratch,
        dtypes.uint32,
        make_layout((OWNER_PACKET_WORDS,)),
        offset=TAIL_PACKET_OFFSET,
    )
    scales = from_tensor(
        scratch,
        dtypes.uint32,
        make_layout((OWNER_SCALE_WORDS,)),
        offset=TAIL_SCALE_OFFSET,
    )
    token = core + cube_cores
    seen = dtypes.int64(0)
    while token < TOKEN_COUNT:
        seen = partials_ready(window, token, epoch, seen)
        if seen == WORLD_SIZE:
            receive_partials(
                window, token, rank, out_q, out_sf, rows, result, packet, scales, quant
            )
            token += cube_cores
            seen = dtypes.int64(0)
        else:
            poll_pause()
    dma_out_to_scalar()
    set_ctrl(saved)
