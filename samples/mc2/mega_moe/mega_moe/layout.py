# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# ruff: noqa: F405

"""Fixed tensor layouts and wire-format constants for HY4 MegaMoE."""

from dataclasses import dataclass
import math

import cannbotdsl as dsl

from .tensor_contract import *  # noqa: F403


_PLATFORM_INFO = dsl.get_platform_info()
CUBE_CORES = _PLATFORM_INFO.cube_core_num
VECTOR_CORES = _PLATFORM_INFO.vector_core_num
if VECTOR_CORES % CUBE_CORES:
    raise ValueError("vector core count must be a multiple of cube core count")
VECTOR_SUBCORES = VECTOR_CORES // CUBE_CORES
MIX_LANES = CUBE_CORES + VECTOR_CORES


META_READY = BUILD_DONE + CUBE_CORES * CACHE_LINE_WORDS
POOL_COUNT = META_READY + CUBE_CORES * CACHE_LINE_WORDS
SHARED_G1 = POOL_COUNT + TOKEN_COUNT
SHARED_ACT = (
    SHARED_G1 + (TOKEN_COUNT // FRAGMENT_ROWS) * SHARED_TILES * CACHE_LINE_WORDS
)
DISPATCHED = SHARED_ACT + FP32_VECTOR_LANES
G1_DONE = DISPATCHED + POOL_BLOCKS * CACHE_LINE_WORDS
ACT_READY = G1_DONE + POOL_BLOCKS * GATE_UP_TILES * CACHE_LINE_WORDS
G2_DONE = ACT_READY + POOL_BLOCKS * CACHE_LINE_WORDS
IDS_CACHE = G2_DONE + POOL_BLOCKS * DOWN_TILES * CACHE_LINE_WORDS
IDS_READY = IDS_CACHE + ROUTE_CAPACITY
ROUTE_READY = IDS_READY + WORLD_SIZE * CACHE_LINE_WORDS
SHARED_RELEASE = ROUTE_READY + LOCAL_EXPERTS * CACHE_LINE_WORDS
COMBINE_SEND_DONE = SHARED_RELEASE + CUBE_CORES * CACHE_LINE_WORDS
LANE_EPOCHS = COMBINE_SEND_DONE + CUBE_CORES * CACHE_LINE_WORDS

# Reserved ABI storage must retain the offsets used by the admitted binary.
RESERVED_TRACE_SLOTS = 40
RESERVED_TRACE_BLOCKS = 5
TRACE_BASE = LANE_EPOCHS + MIX_LANES * CACHE_LINE_WORDS
FRAG_META = (
    TRACE_BASE + (POOL_BLOCKS + RESERVED_TRACE_BLOCKS) * RESERVED_TRACE_SLOTS * 2
)
MAX_FRAGMENTS = POOL_BLOCKS
FRAG_BLOCK = FRAG_META
FRAG_PART = FRAG_BLOCK + MAX_FRAGMENTS
FRAG_BEGIN = FRAG_PART + MAX_FRAGMENTS
FRAG_COUNT = FRAG_BEGIN + POOL_BLOCKS + 1
FRAG_META_WORDS = ROUTES
DISPATCH_FRAGMENT = FRAG_META + FRAG_META_WORDS
FRAGMENT_WORDS = MAX_FRAGMENTS * CACHE_LINE_WORDS
ACT_FRAGMENT = DISPATCH_FRAGMENT + FRAGMENT_WORDS
PUSH_FRAGMENT = ACT_FRAGMENT + FRAGMENT_WORDS
PREFETCH_BANKS = 3
PREFETCH_GROUPS = 4
PREFETCH_DONE = PUSH_FRAGMENT + FRAGMENT_WORDS
PREFETCH_CREDIT = PREFETCH_DONE + PREFETCH_BANKS * CUBE_CORES * CACHE_LINE_WORDS
PREFETCH_PRIMED = PREFETCH_CREDIT + 2 * PREFETCH_GROUPS * CACHE_LINE_WORDS
PREFETCH_GMM1_STARTED = PREFETCH_PRIMED + CACHE_LINE_WORDS
FRAGMENT_CONTROL_WORDS = PREFETCH_GMM1_STARTED + CACHE_LINE_WORDS
QUEUE_BASE = align_up(FRAGMENT_CONTROL_WORDS, CACHE_LINE_WORDS)
EPILOGUE_ISSUED = QUEUE_BASE + CUBE_CORES * QUEUE_SLOTS * CACHE_LINE_WORDS
EPILOGUE_TILES = EPILOGUE_ISSUED + CUBE_CORES * CACHE_LINE_WORDS
EPILOGUE_CONTROL_WORDS = EPILOGUE_TILES + POOL_BLOCKS * GATE_UP_TILES * CACHE_LINE_WORDS
G2_FIX_ISSUED = EPILOGUE_CONTROL_WORDS
CONTROL_WORDS = G2_FIX_ISSUED + CUBE_CORES * CACHE_LINE_WORDS
ACT_PROGRESS_BASE = EPILOGUE_TILES + CACHE_LINE_WORDS // 2
ACT_PROGRESS_STRIDE = GATE_UP_TILES * CACHE_LINE_WORDS
CONTEXT_RANK = 0
CONTEXT_WINDOW = 1
DEVICE_CONTEXT_WORDS = 2
DEVICE_CONTEXT_HEADER_BYTES = DEVICE_CONTEXT_WORDS * UINT64_BYTES
CONTEXT_CONTROL_OFFSET = align_up(
    DEVICE_CONTEXT_HEADER_BYTES, WORKSPACE_ALIGNMENT_BYTES
)
DEVICE_CONTEXT_BYTES = align_up(
    CONTEXT_CONTROL_OFFSET + CONTROL_WORDS * UINT32_BYTES, WORKSPACE_ALIGNMENT_BYTES
)

# Two registered regions are part of the experiment70 launch ABI, including the unused first region.
RESERVED_WINDOW_BYTES = 25_660_928
OWNER_WINDOW_BYTES = 5_517_312
OWNER_MEMORY_INDEX = 1
INPUT_GUARD_BYTES = 128


def _core_layout_values(cube_cores, vector_cores):
    """Derive the core-dependent synchronization layout from explicit core counts."""
    clw = CACHE_LINE_WORDS
    mix_lanes = cube_cores + vector_cores
    meta_ready = BUILD_DONE + cube_cores * clw
    pool_count = meta_ready + cube_cores * clw
    shared_g1 = pool_count + TOKEN_COUNT
    shared_act = shared_g1 + (TOKEN_COUNT // FRAGMENT_ROWS) * SHARED_TILES * clw
    dispatched = shared_act + FP32_VECTOR_LANES
    g1_done = dispatched + POOL_BLOCKS * clw
    act_ready = g1_done + POOL_BLOCKS * GATE_UP_TILES * clw
    g2_done = act_ready + POOL_BLOCKS * clw
    ids_cache = g2_done + POOL_BLOCKS * DOWN_TILES * clw
    ids_ready = ids_cache + ROUTE_CAPACITY
    route_ready = ids_ready + WORLD_SIZE * clw
    shared_release = route_ready + LOCAL_EXPERTS * clw
    combine_send_done = shared_release + cube_cores * clw
    lane_epochs = combine_send_done + cube_cores * clw
    trace_base = lane_epochs + mix_lanes * clw
    frag_meta = (
        trace_base + (POOL_BLOCKS + RESERVED_TRACE_BLOCKS) * RESERVED_TRACE_SLOTS * 2
    )
    frag_part = frag_meta + POOL_BLOCKS
    frag_begin = frag_part + POOL_BLOCKS
    frag_begin + POOL_BLOCKS + 1
    dispatch_fragment = frag_meta + ROUTES
    fragment_words = POOL_BLOCKS * clw
    act_fragment = dispatch_fragment + fragment_words
    push_fragment = act_fragment + fragment_words
    prefetch_done = push_fragment + fragment_words
    prefetch_credit = prefetch_done + PREFETCH_BANKS * cube_cores * clw
    prefetch_primed = prefetch_credit + 2 * PREFETCH_GROUPS * clw
    prefetch_gmm1_started = prefetch_primed + clw
    fragment_control_words = prefetch_gmm1_started + clw
    queue_base = align_up(fragment_control_words, clw)
    epilogue_issued = queue_base + cube_cores * QUEUE_SLOTS * clw
    epilogue_tiles = epilogue_issued + cube_cores * clw
    epilogue_control_words = epilogue_tiles + POOL_BLOCKS * GATE_UP_TILES * clw
    g2_fix_issued = epilogue_control_words
    control_words = g2_fix_issued + cube_cores * clw
    act_progress_base = epilogue_tiles + clw // 2
    device_context_bytes = align_up(
        CONTEXT_CONTROL_OFFSET + control_words * UINT32_BYTES, WORKSPACE_ALIGNMENT_BYTES
    )
    return dict(
        mix_lanes=mix_lanes,
        lane_epochs=lane_epochs,
        queue_base=queue_base,
        epilogue_issued=epilogue_issued,
        control_words=control_words,
        act_progress_base=act_progress_base,
        device_context_bytes=device_context_bytes,
    )


class MegaMoeCommWsLayout:
    """Pure address arithmetic shared by host setup and device code.

    Communication offsets are bytes relative to the registered owner window.
    ``get_owner_region_offset`` is relative to the combined host allocation;
    ``*_word_offset`` methods index the int32 synchronization region in this window.
    Epochs and completion certificates live with the communication context, never
    in the recyclable compute workspace. Partial outputs are internal BF16 data.
    """

    def __init__(self, cube_cores=CUBE_CORES, vector_cores=VECTOR_CORES):
        values = _core_layout_values(cube_cores, vector_cores)
        self.cube_cores = cube_cores
        self.vector_cores = vector_cores
        self.mix_lanes = values["mix_lanes"]
        self.lane_epochs = values["lane_epochs"]
        self.queue_base = values["queue_base"]
        self.epilogue_issued = values["epilogue_issued"]
        self._control_words = values["control_words"]
        self.act_progress_base = values["act_progress_base"]
        self.device_context_bytes = values["device_context_bytes"]
        self.input_ready = 0
        self.done = CACHE_LINE_BYTES
        self.epoch = 2 * CACHE_LINE_BYTES
        self.ids_ready = self.epoch
        self.peer_addresses = 3 * CACHE_LINE_BYTES
        self.ids = 4 * CACHE_LINE_BYTES
        self.q = self.ids + LOCAL_ROUTES * UINT32_BYTES
        self.sf = self.q + TOKEN_COUNT * ROUTED_HIDDEN
        self.output = self.sf + TOKEN_COUNT * ROUTED_SCALES + INPUT_GUARD_BYTES
        self.output_ready = self.output + LOCAL_ROUTES * ROUTED_HIDDEN * BF16_BYTES
        self.combine_ready = self.output_ready + LOCAL_ROUTES * CACHE_LINE_BYTES
        self.combine_weights = self.combine_ready + WORLD_SIZE * CACHE_LINE_BYTES
        self.context = align_up(
            self.combine_weights + LOCAL_ROUTES * UINT32_BYTES,
            WORKSPACE_ALIGNMENT_BYTES,
        )
        self.control = self.context + CONTEXT_CONTROL_OFFSET
        self.bytes = self.context + self.device_context_bytes

    @property
    def owner_region_offset(self):
        return self.get_owner_region_offset()

    @property
    def registered_sizes(self):
        return self.get_registered_sizes()

    @property
    def control_words(self):
        return self._control_words

    @property
    def scratch_layouts(self):
        return self.get_scratch_layouts()

    def get_total_size(self):
        return self.get_owner_region_offset() + self.get_owner_region_bytes()

    def get_owner_region_offset(self):
        return align_up(RESERVED_WINDOW_BYTES, WORKSPACE_ALIGNMENT_BYTES)

    def get_registered_sizes(self):
        return (RESERVED_WINDOW_BYTES, OWNER_WINDOW_BYTES)

    def get_owner_region_bytes(self):
        return OWNER_WINDOW_BYTES

    def get_owner_used_bytes(self):
        return self.bytes

    def get_context_offset(self):
        return self.context

    def get_context_bytes(self):
        return self.device_context_bytes

    def get_context_control_offset(self):
        return CONTEXT_CONTROL_OFFSET

    def get_control_offset(self):
        return self.control

    def get_control_bytes(self):
        return self._control_words * UINT32_BYTES

    def get_control_word_count(self):
        return self._control_words

    def get_scratch_layouts(self):
        return SCRATCH_LAYOUTS

    def get_input_ready_offset(self):
        return self.input_ready

    def get_epoch_offset(self):
        return self.epoch

    def get_ids_ready_offset(self):
        return self.ids_ready

    def get_peer_addresses_offset(self):
        return self.peer_addresses

    def get_peer_addresses_bytes(self):
        return WORLD_SIZE * UINT64_BYTES

    def get_expert_ids_offset(self):
        return self.ids

    def get_expert_ids_bytes(self):
        return LOCAL_ROUTES * UINT32_BYTES

    def get_expert_ids_stride_bytes(self):
        return TOP_K * UINT32_BYTES

    def get_routed_q_offset(self):
        return self.q

    def get_routed_q_bytes(self):
        return TOKEN_COUNT * ROUTED_HIDDEN

    def get_routed_q_stride_bytes(self):
        return ROUTED_HIDDEN

    def get_routed_sf_offset(self):
        return self.sf

    def get_routed_sf_bytes(self):
        return TOKEN_COUNT * ROUTED_SCALES

    def get_routed_sf_stride_bytes(self):
        return ROUTED_SCALES

    def get_partial_output_offset(self):
        return self.output

    def get_partial_slot_count(self):
        return LOCAL_ROUTES

    def get_partial_slot_stride_bytes(self):
        return ROUTED_HIDDEN * BF16_BYTES

    def get_partial_output_bytes(self):
        return self.get_partial_slot_count() * self.get_partial_slot_stride_bytes()

    def get_partial_ready_offset(self):
        return self.output_ready

    def get_partial_ready_bytes(self):
        return self.get_partial_slot_count() * self.get_sync_slot_stride_bytes()

    def get_sync_slot_stride_bytes(self):
        return CACHE_LINE_BYTES

    def get_combine_ready_offset(self):
        return self.combine_ready

    def get_combine_ready_bytes(self):
        return WORLD_SIZE * self.get_sync_slot_stride_bytes()

    def get_combine_weights_offset(self):
        return self.combine_weights

    def get_combine_weights_bytes(self):
        return LOCAL_ROUTES * UINT32_BYTES

    def get_combine_weights_stride_bytes(self):
        return TOP_K * UINT32_BYTES

    def get_lane_epoch_word_offset(self, lane=0):
        return self.lane_epochs + lane * CACHE_LINE_WORDS

    def get_lane_epochs_word_count(self):
        return self.mix_lanes * CACHE_LINE_WORDS

    def get_lane_epoch_offset(self, lane=0):
        return (
            self.get_control_offset()
            + self.get_lane_epoch_word_offset(lane) * UINT32_BYTES
        )

    def get_context_lane_epoch_offset(self, lane=0):
        return (
            self.get_context_control_offset()
            + self.get_lane_epoch_word_offset(lane) * UINT32_BYTES
        )

    def get_lane_epochs_bytes(self):
        return self.get_lane_epochs_word_count() * UINT32_BYTES

    def get_descriptor_word_offset(self, core, sequence):
        return self.queue_base + (core * QUEUE_SLOTS + sequence) * CACHE_LINE_WORDS

    def get_epilogue_issued_word_offset(self, core):
        return self.epilogue_issued + core * CACHE_LINE_WORDS

    def get_g2_fix_issued_word_offset(self, core):
        return G2_FIX_ISSUED + core * CACHE_LINE_WORDS


FlatWindow = MegaMoeCommWsLayout


DEVICE_CONTEXT_LAYOUT = ((DEVICE_CONTEXT_BYTES,), "uint8")


@dataclass(frozen=True)
class MegaMoeWorkspaceLayout:
    """Local compute workspace, separate from every registered communication window."""

    def get_region_layout(self, name):
        return WORKSPACE_REGIONS[WORKSPACE_FIELDS.index(name)]

    def get_region_bytes(self, name):
        shape, dtype = self.get_region_layout(name)
        return math.prod(shape) * DTYPE_BYTES[dtype]

    def get_region_offset(self, name):
        offset = 0
        for field in WORKSPACE_FIELDS:
            offset = align_up(offset, WORKSPACE_ALIGNMENT_BYTES)
            if field == name:
                return offset
            offset += self.get_region_bytes(field)
        raise ValueError(f"unknown workspace region: {name}")

    def get_total_size(self):
        last = WORKSPACE_FIELDS[-1]
        return align_up(
            self.get_region_offset(last) + self.get_region_bytes(last),
            WORKSPACE_ALIGNMENT_BYTES,
        )


COMPUTE_WORKSPACE_BYTES = MegaMoeWorkspaceLayout().get_total_size()
COMPUTE_WORKSPACE_LAYOUT = ((COMPUTE_WORKSPACE_BYTES,), "int8")
TENSOR_LAYOUTS = (
    INPUT_LAYOUTS
    + WEIGHT_LAYOUTS
    + (SMOOTH_LAYOUT, COMPUTE_WORKSPACE_LAYOUT)
    + OUTPUT_LAYOUTS
    + (DEVICE_CONTEXT_LAYOUT,)
)
