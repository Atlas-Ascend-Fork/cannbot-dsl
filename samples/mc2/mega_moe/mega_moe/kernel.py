# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


"""MegaMoE kernel entry and AIC/AIV semantic scheduling."""

import cannbotdsl as dsl
from cannbotdsl import (
    Buffer,
    Constexpr,
    MemLoc,
    PIPE,
    Tensor,
    copy_options,
    cube_sync_pipe,
    dtypes,
    get_block_idx,
    get_ctrl,
    get_subblock_id,
    host,
    is_aic,
    is_aiv,
    jit,
    kernel,
    mem_copy,
    scalar,
    set_ctrl,
)
from cannbotdsl.lang import vf
from cannbotdsl.ops import reg
from cannbotdsl.ops.cube import set_mmad_direction
from cannbotdsl.ops.sync import (
    global_sync_all,
    onchip_rewind,
    vec_sync_notify,
    vec_sync_wait,
)
from cannbotdsl.ring_buffer import RingBuffer
from cannbotdsl.tensor import (
    from_tensor,
    make_layout,
    make_pointer,
    make_tensor,
)

from .layout import (
    INTERMEDIATE,
    RANKS_PER_ISLAND,
    FP32_VECTOR_LANES,
    INPUTS_READY,
    GLOBAL_TOKENS,
    FRAG_COUNT,
    ACT_PROGRESS_BASE,
    ACT_PROGRESS_STRIDE,
    CACHE_LINE_WORDS,
    COMPUTE_ROWS,
    COMPUTE_WORKSPACE_LAYOUT,
    CONTEXT_RANK,
    CONTEXT_WINDOW,
    DEVICE_CONTEXT_WORDS,
    DESCRIPTOR_LAYER_STRIDE,
    DMA_EVENT_ID,
    EPILOGUE_STAGES,
    FRAGMENT_ROWS,
    GATE_UP_TILES,
    INPUT_LAYOUTS,
    META_READY,
    OUTPUT_LAYOUTS,
    MX_GROUP_ELEMENTS,
    POOL_COUNT,
    ROUTED_HIDDEN,
    ROUTED_SCALES,
    SHARED_ACT,
    SHARED_G1,
    SHARED_HIDDEN,
    SHARED_SCALES,
    SHARED_RELEASE,
    SHARED_TILES,
    SMOOTH_LAYOUT,
    STREAM_B_STAGES,
    TASK_CORE_ROTATION,
    TILE_K,
    WEIGHT_LAYOUTS,
    TILE_N,
    TOKEN_COUNT,
    TOP_K,
    WORLD_SIZE,
    SCALE_PAIR,
    MegaMoeCommWsLayout,
    MegaMoeWorkspaceLayout,
)
from .config import MegaMoEConfig, QuantConfig
from .peer_sync import (
    CTRL_CLEAR_MASK,
    epoch_matches,
    advance_lane_epoch,
    control_address,
    cube_ready,
    cube_wait,
    dma_out_to_scalar,
    drain_g2_fix_credits,
    epoch_sequence,
    issued_row,
    load_peer_workspaces,
    publish_and_wait_peer_done_local,
    read_word,
    reset_reused_epoch,
    seed_g2_fix_credits,
    tensor_address,
    wait_descriptor,
    wait_word,
)
from .combine import (
    initialize_send_window,
    partial_owner_tail,
    partials_ready,
    receive_partials,
    send_window_step,
)
from .dispatch import (
    confirm_comm_inputs,
    pull_client_event_step,
    stage_combine,
    stage_input,
)
from .comm_contract import (
    TAIL_RESULT_OFFSET,
    OWNER_RESULT_OFFSET,
    OWNER_PACKET_OFFSET,
    OWNER_METADATA_WORDS,
    OWNER_PACKET_WORDS,
    OWNER_SCALE_WORDS,
    PULL_GROUP_SIZE,
    PULL_PACKET_BYTES,
    SEND_WINDOW_OFFSET,
    SEND_WINDOW_WORDS,
)
from .routing import build_metadata, routed_task_count
from .shared_expert import SharedExpert, activation_bulk_rows, publish_activation_dma
from .routed_expert import RoutedExpert, advance_mixed_epilogue

DISPATCH_PREFETCH_GROUPS = 4
SHARED_JOBS = TOKEN_COUNT // FRAGMENT_ROWS

SHARED_K = 2 * TILE_K
MAD_K = TILE_K // 2
K_PARTS = TILE_K // MAD_K
K_CHUNKS = ROUTED_HIDDEN // TILE_K
INPUT_SCALE_CACHE_SHAPE = (ROUTED_SCALES, COMPUTE_ROWS)
INPUT_SCALE_CACHE_STAGES = 1
PACKED_WEIGHT_CHUNK = TILE_N * TILE_K // 2
EXPANDED_WEIGHT_CHUNK = TILE_N * TILE_K
PACKED_WEIGHT_TILE = TILE_N * ROUTED_HIDDEN // 2
CACHE_READ = 1
CACHE_NOTALLOC_KEEP = 4
CACHE_WRITE = 0
UNIT_ACCUMULATE = 2
UNIT_FINAL = 3
COMM_SUBBLOCK = 1
FP4_CTRL_CLEAR_MASK = (1 << 60) | (1 << 48)
FP4_PAYLOAD_MASK = -100
BYTE_BITS = 8
DECODE_LANES = 256
DECODE_UNROLL = 8


@jit
def activation_comm_service(
    ids,
    control,
    peers,
    window,
    core,
    rank,
    epoch,
    recv_q,
    recv_sf,
    routes,
    expert_output,
    out_q,
    out_sf,
    shared_gu,
    shared_mid_q,
    shared_mid_sf,
    expert_gu,
    expert_mid_q,
    expert_mid_sf,
    smooth,
    clamp: Constexpr[float],
    has_smooth: Constexpr[bool],
    quant: Constexpr[QuantConfig],
    epilogue,
    inverse,
    cube_cores: Constexpr[int],
):
    saved = get_ctrl()
    set_ctrl(saved & ~CTRL_CLEAR_MASK)
    confirm_comm_inputs(control, peers, core, epoch)
    wait_word(control_address(control, META_READY), epoch)
    wait_word(control_address(control, INPUTS_READY), epoch)
    total = dtypes.int64(read_word(control_address(control, FRAG_COUNT)))
    blocks = dtypes.int64(read_word(control_address(control, POOL_COUNT)))
    batch = dtypes.int64(0)
    pull_row = dtypes.int64(
        ((core + TASK_CORE_ROTATION) % cube_cores) % PULL_GROUP_SIZE
    )
    pull_pending = dtypes.int32(0)
    pull = dtypes.int64(0)
    token = core
    activation = (core + TASK_CORE_ROTATION) % cube_cores
    ep_task = (core + TASK_CORE_ROTATION) % cube_cores
    retire_sequence = dtypes.int64(0)
    retire_total = routed_task_count(blocks, ep_task, cube_cores)
    shared_part = core
    token_seen = dtypes.int64(0)
    epoch_buffer = Buffer(MemLoc.UB, dtypes.int32, make_layout((FP32_VECTOR_LANES,)))
    with vf(mode="simd"):
        mask = reg.full_mask()
        reg.vstore(
            epoch_buffer, 0, reg.vdups(dtypes.int32(epoch), dtype=dtypes.int32), mask
        )
    pull_tokens = RingBuffer(
        MemLoc.UB, dtypes.uint8, make_layout((PULL_PACKET_BYTES,)), depth=2
    )
    pull_marker = Buffer(MemLoc.UB, dtypes.int32, make_layout((FP32_VECTOR_LANES,)))
    owner_rows = Buffer(
        MemLoc.UB, dtypes.bfloat16, make_layout((TOP_K * ROUTED_HIDDEN,))
    )
    owner_metadata = Buffer(
        MemLoc.UB, dtypes.uint32, make_layout((OWNER_METADATA_WORDS,))
    )
    owner_ids = from_tensor(
        owner_metadata, dtypes.int32, make_layout((FP32_VECTOR_LANES,))
    )
    owner_result = from_tensor(
        owner_metadata,
        dtypes.bfloat16,
        make_layout((ROUTED_HIDDEN,)),
        offset=OWNER_RESULT_OFFSET,
    )
    owner_packet = from_tensor(
        owner_metadata,
        dtypes.uint32,
        make_layout((OWNER_PACKET_WORDS,)),
        offset=OWNER_PACKET_OFFSET,
    )
    window_metadata = from_tensor(
        owner_metadata,
        dtypes.int32,
        make_layout((SEND_WINDOW_WORDS,)),
        offset=SEND_WINDOW_OFFSET,
    )
    combine_scales = from_tensor(
        owner_rows,
        dtypes.uint32,
        make_layout((OWNER_SCALE_WORDS,)),
        offset=TAIL_RESULT_OFFSET,
    )
    mem_copy(
        owner_ids, from_tensor(ids, dtypes.int32, make_layout((FP32_VECTOR_LANES,)))
    )
    group4_order = dtypes.int32(1)
    for row in range(1, RANKS_PER_ISLAND):
        for slot in range(TOP_K):
            if owner_ids[slot] != owner_ids[row * TOP_K + slot]:
                group4_order = dtypes.int32(0)
    send_token, pending_jobs, window_cursor = initialize_send_window(
        window_metadata, core, cube_cores
    )
    while (
        pull < total
        or send_token < GLOBAL_TOKENS
        or pending_jobs > 0
        or token < TOKEN_COUNT
        or activation < blocks
        or shared_part < SHARED_JOBS
        or retire_sequence < retire_total
    ):
        # The DSL orders loop-carried registers by first assignment, including identity assignments.
        token_seen, token = token_seen, token
        comm_yield = dtypes.int32(0)
        if retire_sequence < retire_total:
            retire_sequence = advance_mixed_epilogue(
                control,
                core,
                retire_sequence,
                epoch,
                epilogue,
                expert_gu,
                expert_mid_q,
                expert_mid_sf,
                smooth,
                quant,
                clamp,
                has_smooth,
                cube_cores,
            )
        if activation < blocks:
            act_ready = dtypes.int32(0)
            if (
                read_word(
                    control_address(
                        control, ACT_PROGRESS_BASE + activation * ACT_PROGRESS_STRIDE
                    )
                )
                >= GATE_UP_TILES
            ):
                act_ready = dtypes.int32(1)
            if act_ready != 0:
                activation += cube_cores
        if pull < total:
            pull_row, pull_pending, finished = pull_client_event_step(
                control,
                peers,
                recv_q,
                recv_sf,
                routes,
                core,
                batch,
                blocks,
                epoch,
                pull_row,
                pull_pending,
                pull_tokens,
                inverse,
                pull_marker,
                cube_cores,
            )
            if finished != 0:
                batch += 1
                pull_row = dtypes.int64(
                    ((core + TASK_CORE_ROTATION) % cube_cores) % PULL_GROUP_SIZE
                )
                pull_pending = dtypes.int32(0)
                if batch * (cube_cores // PULL_GROUP_SIZE) >= blocks:
                    pull = total
        if comm_yield == 0 and pending_jobs > 0:
            send_token, pending_jobs, window_cursor, window_action = send_window_step(
                control,
                peers,
                inverse,
                expert_output,
                window_metadata,
                owner_rows,
                owner_result,
                epoch_buffer,
                rank,
                group4_order,
                send_token,
                pending_jobs,
                window_cursor,
                cube_cores,
            )
            if window_action != 0:
                comm_yield = dtypes.int32(1)
        if (
            comm_yield == 0
            and token < TOKEN_COUNT
            and send_token >= GLOBAL_TOKENS
            and pending_jobs == 0
            and retire_sequence >= retire_total
        ):
            token_seen = partials_ready(window, token, epoch, token_seen)
            if token_seen == WORLD_SIZE:
                receive_partials(
                    window,
                    token,
                    rank,
                    out_q,
                    out_sf,
                    owner_rows,
                    owner_result,
                    owner_packet,
                    combine_scales,
                    quant,
                )
                token += TOKEN_COUNT
                token_seen = dtypes.int64(0)
        if comm_yield == 0 and shared_part < SHARED_JOBS and activation >= blocks:
            ready = dtypes.int32(1)
            n = dtypes.int64(0)
            while n < SHARED_TILES and ready != 0:
                if not epoch_matches(
                    read_word(
                        control_address(control, SHARED_G1 + n * CACHE_LINE_WORDS)
                    ),
                    epoch,
                ):
                    ready = dtypes.int32(0)
                n += 1
            if ready != 0:
                dummy = from_tensor(
                    smooth, dtypes.float32, make_layout((INTERMEDIATE,))
                )
                activation_bulk_rows(
                    shared_gu,
                    dummy,
                    shared_mid_q,
                    shared_mid_sf,
                    shared_part * FRAGMENT_ROWS,
                    dtypes.int64(FRAGMENT_ROWS),
                    quant,
                    clamp,
                )
                publish_activation_dma(
                    control, SHARED_ACT + shared_part * CACHE_LINE_WORDS, epoch_buffer
                )
                shared_part += cube_cores
    dma_out_to_scalar()
    set_ctrl(saved)


class MegaMoE(SharedExpert, RoutedExpert):
    def __init__(
        self,
        *,
        num_tokens=TOKEN_COUNT,
        top_k=TOP_K,
        scale_alg=0,
        clamp=10.0,
        has_smooth=False,
        cube_cores=None,
        vector_cores=None,
    ):
        self.config = MegaMoEConfig(
            num_tokens=num_tokens, top_k=top_k, scale_alg=scale_alg, clamp=clamp
        )
        if type(has_smooth) is not bool:
            raise TypeError("has_smooth must be bool")
        self.has_smooth = has_smooth
        if (cube_cores is None) != (vector_cores is None):
            raise ValueError("cube_cores and vector_cores must be provided together")
        info = dsl.get_platform_info()
        self.cube_cores = info.cube_core_num if cube_cores is None else cube_cores
        self.vector_cores = (
            info.vector_core_num if vector_cores is None else vector_cores
        )
        if type(self.cube_cores) is not int or type(self.vector_cores) is not int:
            raise TypeError("core counts must be integers")
        if self.cube_cores <= 0 or self.vector_cores <= 0:
            raise ValueError("core counts must be positive")
        if self.vector_cores % self.cube_cores:
            raise ValueError("vector core count must be a multiple of cube core count")
        self.vector_subcores = self.vector_cores // self.cube_cores
        self.mix_lanes = self.cube_cores + self.vector_cores
        self._layout = MegaMoeCommWsLayout(self.cube_cores, self.vector_cores)
        self._workspace_layout = MegaMoeWorkspaceLayout()
        self._quant = QuantConfig(ROUTED_HIDDEN, self.config.scale_alg)

    @property
    def tensor_layouts(self):
        return (
            INPUT_LAYOUTS
            + WEIGHT_LAYOUTS
            + (SMOOTH_LAYOUT, COMPUTE_WORKSPACE_LAYOUT)
            + OUTPUT_LAYOUTS
            + (((self._layout.device_context_bytes,), "uint8"),)
        )

    @property
    def workspace_layout(self):
        return self._workspace_layout

    @property
    def layout(self):
        return self._layout

    def _validate_abi(self, tensors):
        layouts = self.tensor_layouts
        if len(tensors) != len(layouts):
            raise ValueError("native Tensor argument count mismatch")
        for index, (tensor, (shape, dtype)) in enumerate(zip(tensors, layouts)):
            actual = tuple(tensor.shape)
            valid_shape = (
                len(actual) == 1 and actual[0] >= shape[0]
                if (shape, dtype) == COMPUTE_WORKSPACE_LAYOUT
                else actual == shape
            )
            if not valid_shape or tensor.dtype != getattr(dtypes, dtype):
                raise ValueError(f"tensor argument {index} must be {dtype} {shape}")

    def _workspace_tensor(self, workspace, name):
        shape, dtype = self._workspace_layout.get_region_layout(name)
        return from_tensor(
            workspace,
            getattr(dtypes, dtype),
            make_layout(shape),
            offset=self._workspace_layout.get_region_offset(name),
        )

    def _check_scale_cache_capacity(self, rows, k):
        capacity = INPUT_SCALE_CACHE_SHAPE[0] * INPUT_SCALE_CACHE_SHAPE[1]
        if (
            rows <= 0
            or k <= 0
            or k % MX_GROUP_ELEMENTS
            or rows * (k // MX_GROUP_ELEMENTS) > capacity
        ):
            raise ValueError("input scale view exceeds its L1 cache capacity")

    @jit
    def _load_weight_scales(
        self,
        source,
        target,
        n_tile,
        k: Constexpr[int],
        first_pair,
        pair_count: Constexpr[int],
    ):
        byte_offset = (
            (n_tile * (k // (MX_GROUP_ELEMENTS * SCALE_PAIR)) + first_pair)
            * TILE_N
            * SCALE_PAIR
        )
        gm = (
            from_tensor(
                source,
                dtypes.float8_e8m0,
                make_layout((pair_count, TILE_N, SCALE_PAIR)),
                offset=byte_offset,
                data_format="nd",
            )
            .permute(0, 2, 1)
            .flatten(0, 1)
        )
        l1 = from_tensor(
            target,
            dtypes.float8_e8m0,
            make_layout((pair_count * SCALE_PAIR, TILE_N)),
            data_format="nz",
        )
        mem_copy(l1, gm, options=copy_options(l2_cache_ctl=CACHE_NOTALLOC_KEEP))

    @jit
    def _compute_ready_service(
        self,
        sw2,
        ss2,
        ew1,
        es1,
        ew2,
        es2,
        recv_q,
        recv_sf,
        shared_mid_q,
        shared_mid_sf,
        expert_gu,
        expert_mid_q,
        expert_mid_sf,
        shared_out,
        expert_out,
        control,
        core,
        epoch,
        stream_b,
        epilogue,
    ):
        set_mmad_direction("n")
        la = RingBuffer(
            MemLoc.L1,
            dtypes.float8_e4m3fn,
            make_layout((FRAGMENT_ROWS, ROUTED_HIDDEN)),
            depth=2,
        )
        lsa = RingBuffer(
            MemLoc.L1,
            dtypes.float8_e8m0,
            make_layout(INPUT_SCALE_CACHE_SHAPE),
            depth=INPUT_SCALE_CACHE_STAGES,
            data_format="nz",
        )
        lsb = RingBuffer(
            MemLoc.L1, dtypes.float8_e8m0, make_layout((ROUTED_SCALES, TILE_N)), depth=1
        )
        l0a = RingBuffer(
            MemLoc.L0A,
            dtypes.float8_e4m3fn,
            make_layout((FRAGMENT_ROWS, ROUTED_HIDDEN)),
            depth=2,
        )
        l0b = RingBuffer(
            MemLoc.L0B, dtypes.float8_e4m3fn, make_layout((TILE_N, MAD_K)), depth=2
        )
        l0c = RingBuffer(
            MemLoc.L0C, dtypes.float32, make_layout((COMPUTE_ROWS, TILE_N)), depth=2
        )
        cube_wait(control, META_READY, epoch)
        blocks = dtypes.int64(scalar.load_bypass(control.ptr(POOL_COUNT)))
        task_core = (core + TASK_CORE_ROTATION) % self.cube_cores
        total = routed_task_count(blocks, task_core, self.cube_cores)
        for sequence in range(total):
            code = wait_descriptor(control, core, sequence, epoch)
            if code < DESCRIPTOR_LAYER_STRIDE:
                self._routed_streamed_tile(
                    recv_q,
                    recv_sf,
                    ew1,
                    es1,
                    expert_gu,
                    control,
                    code,
                    1,
                    epoch,
                    la,
                    stream_b,
                    lsa,
                    lsb,
                    l0a,
                    l0b,
                    l0c,
                    epilogue,
                )
            else:
                self._routed_streamed_tile(
                    expert_mid_q,
                    expert_mid_sf,
                    ew2,
                    es2,
                    expert_out,
                    control,
                    code - DESCRIPTOR_LAYER_STRIDE,
                    2,
                    epoch,
                    la,
                    stream_b,
                    lsa,
                    lsb,
                    l0a,
                    l0b,
                    l0c,
                    epilogue,
                )
            scalar.cube_store_bypass(
                issued_row(control, core).ptr(0), epoch_sequence(epoch, sequence + 1)
            )
        drain_g2_fix_credits()
        cube_sync_pipe(PIPE.ALL)
        onchip_rewind()
        for task in range(core, SHARED_TILES, self.cube_cores):
            for part in range(TOKEN_COUNT // FRAGMENT_ROWS):
                cube_wait(control, SHARED_ACT + part * CACHE_LINE_WORDS, epoch)
            self._shared_dense_tile(
                shared_mid_q, shared_mid_sf, sw2, ss2, shared_out, task, ROUTED_HIDDEN
            )

    @kernel
    def mega_moe_kernel(
        self,
        shared_input_q: Tensor,
        shared_input_sf: Tensor,
        routed_input_q: Tensor,
        routed_input_sf: Tensor,
        topk_ids: Tensor,
        topk_weights: Tensor,
        shared_gate_up: Tensor,
        shared_gate_up_sf: Tensor,
        shared_down: Tensor,
        shared_down_sf: Tensor,
        expert_gate_up: Tensor,
        expert_gate_up_sf: Tensor,
        expert_down: Tensor,
        expert_down_sf: Tensor,
        smooth: Tensor,
        workspace: Tensor,
        shared_output: Tensor,
        routed_q: Tensor,
        routed_sf: Tensor,
        comm_context: Tensor,
    ):
        fields = from_tensor(
            comm_context, dtypes.uint64, make_layout((DEVICE_CONTEXT_WORDS,))
        )
        rank = fields[CONTEXT_RANK]
        shared_sf = from_tensor(
            shared_input_sf, dtypes.uint8, make_layout((TOKEN_COUNT, SHARED_SCALES))
        )
        input_sf = from_tensor(
            routed_input_sf, dtypes.uint8, make_layout((TOKEN_COUNT, ROUTED_SCALES))
        )
        out_sf = from_tensor(
            routed_sf, dtypes.uint8, make_layout((TOKEN_COUNT, ROUTED_SCALES))
        )
        recv_q = self._workspace_tensor(workspace, "received_q")
        recv_sf = self._workspace_tensor(workspace, "received_sf")
        routes = self._workspace_tensor(workspace, "route_info")
        inverse = self._workspace_tensor(workspace, "inverse_routes")
        shared_gu = self._workspace_tensor(workspace, "shared_gate_up_output")
        shared_mid_q = self._workspace_tensor(workspace, "shared_intermediate_q")
        shared_mid_sf = self._workspace_tensor(workspace, "shared_intermediate_sf")
        expert_gu = self._workspace_tensor(workspace, "expert_gate_up_output")
        expert_mid_q = self._workspace_tensor(workspace, "expert_intermediate_q")
        expert_mid_sf = self._workspace_tensor(workspace, "expert_intermediate_sf")
        expert_out = self._workspace_tensor(workspace, "expert_output")
        window = make_tensor(
            make_pointer(dtypes.uint8, fields[CONTEXT_WINDOW], MemLoc.GM),
            make_layout((self._layout.get_owner_region_bytes(),)),
        )
        control = make_tensor(
            make_pointer(
                dtypes.int32,
                tensor_address(comm_context)
                + self._layout.get_context_control_offset(),
                MemLoc.GM,
            ),
            make_layout((self._layout.get_control_word_count(),)),
        )
        core = dtypes.int64(get_block_idx())
        sub = get_subblock_id()
        epoch = advance_lane_epoch(
            comm_context, core, sub, self.cube_cores, self.vector_subcores
        )
        if epoch == 1:
            reset_reused_epoch(control, window, core, sub, self.cube_cores)
        if is_aiv():
            seed_g2_fix_credits()
            if core == 0 and sub == COMM_SUBBLOCK:
                stage_combine(topk_weights, inverse, window)
                stage_input(topk_ids, routed_input_q, input_sf, window, epoch)
                dma_out_to_scalar()
        onchip_rewind()
        if is_aic():
            if core < SHARED_TILES:
                self._shared_dense_tile(
                    shared_input_q,
                    shared_sf,
                    shared_gate_up,
                    shared_gate_up_sf,
                    shared_gu,
                    core,
                    SHARED_HIDDEN,
                )
                cube_ready(control, SHARED_G1 + core * CACHE_LINE_WORDS, epoch)
            scalar.cube_store_bypass(
                control.ptr(SHARED_RELEASE + core * CACHE_LINE_WORDS),
                dtypes.int32(epoch),
            )
        onchip_rewind()
        stream_b = RingBuffer(
            MemLoc.L1,
            dtypes.uint8,
            make_layout((TILE_K, TILE_N)),
            depth=STREAM_B_STAGES,
            data_format="nz",
        )
        epilogue = RingBuffer(
            MemLoc.UB,
            dtypes.bfloat16,
            make_layout((FRAGMENT_ROWS, TILE_N)),
            depth=EPILOGUE_STAGES,
        )
        if is_aic():
            self._compute_ready_service(
                shared_down,
                shared_down_sf,
                expert_gate_up,
                expert_gate_up_sf,
                expert_down,
                expert_down_sf,
                recv_q,
                recv_sf,
                shared_mid_q,
                shared_mid_sf,
                expert_gu,
                expert_mid_q,
                expert_mid_sf,
                shared_output,
                expert_out,
                control,
                core,
                epoch,
                stream_b,
                epilogue,
            )
        if is_aiv():
            peers = Buffer(MemLoc.UB, dtypes.uint64, make_layout((WORLD_SIZE,)))
            load_peer_workspaces(peers, window)
            if sub == 0:
                build_metadata(
                    control, peers, dtypes.int64(rank), core, epoch, self.cube_cores
                )
                vec_sync_notify(PIPE.V, PIPE.S, DMA_EVENT_ID)
                vec_sync_wait(PIPE.V, PIPE.S, DMA_EVENT_ID)
                onchip_rewind()
                wait_word(
                    control_address(control, SHARED_RELEASE + core * CACHE_LINE_WORDS),
                    epoch,
                )
                self._ready_weight_activation_service(
                    expert_gate_up, expert_down, control, core, epoch, stream_b
                )
                onchip_rewind(False)
                partial_owner_tail(
                    window,
                    core,
                    dtypes.int64(rank),
                    epoch,
                    routed_q,
                    out_sf,
                    self._quant,
                    self.cube_cores,
                )
            else:
                activation_comm_service(
                    topk_ids,
                    control,
                    peers,
                    window,
                    core,
                    dtypes.int64(rank),
                    epoch,
                    recv_q,
                    recv_sf,
                    routes,
                    expert_out,
                    routed_q,
                    out_sf,
                    shared_gu,
                    shared_mid_q,
                    shared_mid_sf,
                    expert_gu,
                    expert_mid_q,
                    expert_mid_sf,
                    smooth,
                    self.config.clamp,
                    self.has_smooth,
                    self._quant,
                    epilogue,
                    inverse,
                    self.cube_cores,
                )
        global_sync_all()
        onchip_rewind()
        if is_aiv():
            if core == 0 and sub == 1:
                peers = Buffer(MemLoc.UB, dtypes.uint64, make_layout((WORLD_SIZE,)))
                load_peer_workspaces(peers, window)
                publish_and_wait_peer_done_local(
                    peers, window, dtypes.int64(rank), epoch
                )
        global_sync_all()

    @host
    def __call__(
        self,
        shared_input_q: Tensor,
        shared_input_sf: Tensor,
        routed_input_q: Tensor,
        routed_input_sf: Tensor,
        topk_ids: Tensor,
        topk_weights: Tensor,
        shared_gate_up: Tensor,
        shared_gate_up_sf: Tensor,
        shared_down: Tensor,
        shared_down_sf: Tensor,
        expert_gate_up: Tensor,
        expert_gate_up_sf: Tensor,
        expert_down: Tensor,
        expert_down_sf: Tensor,
        smooth: Tensor,
        workspace: Tensor,
        shared_output: Tensor,
        routed_q: Tensor,
        routed_sf: Tensor,
        comm_context: Tensor,
    ):
        self._validate_abi(
            (
                shared_input_q,
                shared_input_sf,
                routed_input_q,
                routed_input_sf,
                topk_ids,
                topk_weights,
                shared_gate_up,
                shared_gate_up_sf,
                shared_down,
                shared_down_sf,
                expert_gate_up,
                expert_gate_up_sf,
                expert_down,
                expert_down_sf,
                smooth,
                workspace,
                shared_output,
                routed_q,
                routed_sf,
                comm_context,
            )
        )
        self.mega_moe_kernel[self.cube_cores](
            shared_input_q,
            shared_input_sf,
            routed_input_q,
            routed_input_sf,
            topk_ids,
            topk_weights,
            shared_gate_up,
            shared_gate_up_sf,
            shared_down,
            shared_down_sf,
            expert_gate_up,
            expert_gate_up_sf,
            expert_down,
            expert_down_sf,
            smooth,
            workspace,
            shared_output,
            routed_q,
            routed_sf,
            comm_context,
        )
