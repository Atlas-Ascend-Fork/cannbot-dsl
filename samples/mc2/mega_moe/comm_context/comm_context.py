# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Own only registered communication windows, peer links and the device rank descriptor."""

from weakref import WeakKeyDictionary

import torch
import torch.distributed as dist
import cannbotdsl as dsl
from cannbotdsl import comm, dtypes

from ..mega_moe.layout import (
    DEVICE_CONTEXT_WORDS,
    RANKS_PER_ISLAND,
    TOKEN_COUNT,
    TOP_K,
    WORLD_SIZE,
    MegaMoeCommWsLayout,
)
from ..mega_moe.peer_sync import initialize_peer_table

# HCOMM can retain registrations after disconnect. Keep the backing storage and
# connection handles alive until process exit so Python does not free memory that
# the runtime may still reference.
_REGISTERED_WORKSPACES = WeakKeyDictionary()


def release_registered_workspaces(group):
    """Test/debug helper: drop retained storage and connections for a finished group."""
    _REGISTERED_WORKSPACES.pop(group, None)


class MegaMoeCommContext:
    """Own communication windows and peer links, never model or compute tensors.

    The process group is borrowed. Construct collectively in the same order.
    Finish all ranks and release graphs before local close; calls remain serialized.
    """

    def __init__(self, group, group_name, *, max_bs=TOKEN_COUNT, top_k=TOP_K):
        import torch_npu  # noqa: F401

        if not isinstance(group_name, str) or not group_name:
            raise ValueError("group_name must be a non-empty HCCL communicator name")
        if (
            not dist.is_initialized()
            or str(dist.get_backend(group)) != "hccl"
            or dist.get_world_size(group) != WORLD_SIZE
        ):
            raise ValueError("MegaMoE requires an initialized EP8 HCCL group")
        if (
            type(max_bs) is not int
            or max_bs != TOKEN_COUNT
            or type(top_k) is not int
            or top_k != TOP_K
        ):
            raise ValueError(
                f"communication layout requires max_bs={TOKEN_COUNT}, top_k={TOP_K}"
            )
        info = dsl.get_platform_info()
        cube_cores = info.cube_core_num
        vector_cores = info.vector_core_num
        if vector_cores % cube_cores:
            raise ValueError("vector core count must be a multiple of cube core count")
        self.cube_cores = cube_cores
        self.vector_cores = vector_cores
        self.layout = MegaMoeCommWsLayout(cube_cores, vector_cores)
        if self.layout.get_owner_used_bytes() > self.layout.get_owner_region_bytes():
            raise ValueError(
                "communication synchronization state exceeds the registered window"
            )
        self._device = torch.device("npu", torch.npu.current_device())
        self._storage = torch.zeros(
            self.layout.get_total_size(), dtype=torch.uint8, device=self._device
        )
        reserved_bytes, _ = self.layout.get_registered_sizes()
        owner_offset = self.layout.get_owner_region_offset()
        self._tensors = (
            self._storage[:reserved_bytes],
            self._storage[owner_offset:],
        )
        self._group = group
        self._rank = dist.get_rank(group)
        self._connections = []
        self._closed = False
        domain = comm.get_comm_by_name(group_name)
        if (domain.get_rank_id(), domain.get_rank_size()) != (self._rank, WORLD_SIZE):
            raise ValueError("HCCL communicator rank/size mismatch")
        memories = [
            comm.MemoryDesc(tensor.data_ptr(), tensor.numel())
            for tensor in self._tensors
        ]
        peers = [rank for rank in range(WORLD_SIZE) if rank != self._rank]
        local = [
            rank
            for rank in peers
            if rank // RANKS_PER_ISLAND == self._rank // RANKS_PER_ISLAND
        ]
        remote = [rank for rank in peers if rank not in local]
        registrations = _REGISTERED_WORKSPACES.setdefault(group, [])
        tag = f"mega_moe_{len(registrations)}"
        # HCOMM can keep registrations after disconnect; retain storage and unfinished handles.
        registrations.append((self._storage, self._connections))
        torch.npu.synchronize(self._device)
        try:
            self._island = self._connect_island(domain, local, memories, tag)
            self._connections.append(self._island)
            layer, transport = self._cross_transport(domain, remote)
            self._cross = domain.connect(
                peers=remote,
                layer=layer,
                transport=comm.UbMem(protocol=transport),
                memories=memories,
                tag=tag + "_cross",
            )
            self._connections.append(self._cross)
            self._initialize_peers()
            self._kernel_arg = self._make_kernel_arg()
        except Exception as error:
            if (
                isinstance(error, comm.CommError)
                and error.cleanup_connection is not None
            ):
                self._connections.append(error.cleanup_connection)
            try:
                self.close()
            except Exception as cleanup_error:
                raise error from cleanup_error
            raise

    def _make_kernel_arg(self):
        addresses = (self._rank, self._tensors[1].data_ptr())
        if len(addresses) != DEVICE_CONTEXT_WORDS:
            raise RuntimeError("device context layout mismatch")
        begin = self.layout.get_context_offset()
        end = begin + self.layout.get_context_bytes()
        argument = self._tensors[1][begin:end]
        header = torch.tensor(addresses, dtype=torch.int64, device=self._device).view(
            torch.uint8
        )
        argument[: header.numel()].copy_(header)
        return argument

    def _initialize_peers(self):
        window = self._tensors[1]
        setup = dsl.compile(
            initialize_peer_table,
            dsl.TensorSpec(tuple(window.shape), dtypes.uint8),
            self._island,
            self._cross,
            dtypes.uint64,
        )
        try:
            setup(window, self._island, self._cross, self._rank)
            torch.npu.synchronize(self._device)
        finally:
            setup.close()

    @staticmethod
    def _connect_island(domain, peers, memories, tag):
        layer = next(
            (
                candidate
                for candidate in sorted(domain.get_layers())
                if all(
                    comm.Protocol.UB_MEM in domain.get_peer_protocols(candidate, peer)
                    for peer in peers
                )
            ),
            None,
        )
        if layer is None:
            raise ValueError("no island UB_MEM layer")
        return domain.connect(
            peers=peers,
            layer=layer,
            transport=comm.UbMem(protocol=comm.UbMemProtocol.UB_MEM),
            memories=memories,
            tag=tag + "_island",
        )

    @staticmethod
    def _cross_transport(domain, peers):
        for protocol, transport in (
            (comm.Protocol.PCIE, comm.UbMemProtocol.PCIE),
            (comm.Protocol.UB_MEM, comm.UbMemProtocol.UB_MEM),
        ):
            for layer in sorted(domain.get_layers()):
                if all(
                    protocol in domain.get_peer_protocols(layer, peer) for peer in peers
                ):
                    return layer, transport
        raise ValueError(f"no PCIE or UB_MEM layer reaches cross-group peers {peers}")

    def _require_open(self):
        if self._closed:
            raise RuntimeError("MegaMoE communication context is closed")

    @property
    def island_connection(self):
        self._require_open()
        return self._island

    @property
    def cross_island_connection(self):
        self._require_open()
        return self._cross

    @property
    def rank_id(self):
        self._require_open()
        return self._rank

    @property
    def workspaces(self):
        self._require_open()
        return self._tensors

    @property
    def comm_ws(self):
        return self.workspaces[1]

    @property
    def kernel_arg(self):
        self._require_open()
        return self._kernel_arg

    def close(self):
        """Local teardown; callers must finish all ranks before disconnecting."""
        if self._closed:
            return
        torch.npu.synchronize(self._device)
        while self._connections:
            self._connections[-1].disconnect()
            self._connections.pop()
        self._closed = True

    def __enter__(self):
        self._require_open()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
