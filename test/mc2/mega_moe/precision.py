# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""EP8 eager precision: compare MegaMoE outputs against the CPU golden."""

import argparse
from datetime import timedelta
import os
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

try:
    from .cpu_golden import (
        CPU_THREADS,
        PUBLIC_OUTPUT_LAYOUTS,
        PROCESS_TIMEOUT_SECONDS,
        Golden,
        ROUTES,
    )
except ImportError:
    from cpu_golden import (
        CPU_THREADS,
        PUBLIC_OUTPUT_LAYOUTS,
        PROCESS_TIMEOUT_SECONDS,
        Golden,
        ROUTES,
    )
from samples.mc2.mega_moe.mega_moe.config import MegaMoEConfig
from samples.mc2.mega_moe.mega_moe.layout import (
    COMPUTE_WORKSPACE_BYTES,
    INTERMEDIATE,
    LOCAL_EXPERTS,
    SMOOTH_LAYOUT,
    UINT32_BYTES,
    WORKSPACE_ALIGNMENT_BYTES,
    WORLD_SIZE,
)


class Runner:
    """Own the communication context, packed weights and a temporary workspace."""

    def __init__(
        self,
        group,
        group_name,
        *,
        program_artifact=None,
        scale_alg=0,
        clamp=10.0,
        smooth=None,
        **model,
    ):
        import cannbotdsl as dsl
        from samples.mc2.mega_moe.comm_context import MegaMoeCommContext
        from samples.mc2.mega_moe.mega_moe.kernel import MegaMoE

        try:
            from .program_artifact import compile_or_load
        except ImportError:
            from program_artifact import compile_or_load

        self._config = MegaMoEConfig(scale_alg=scale_alg, clamp=clamp)
        self._device = torch.device("npu", torch.npu.current_device())
        self._weights = [
            value.to(self._device)
            for value in (
                model["shared_gate_up"],
                model["shared_gate_up_sf"],
                model["shared_down"],
                model["shared_down_sf"],
                model["expert_gate_up"],
                model["expert_gate_up_sf"],
                model["expert_down"],
                model["expert_down_sf"],
            )
        ]
        self._has_smooth = smooth is not None
        if self._has_smooth:
            expected_shape = (LOCAL_EXPERTS, INTERMEDIATE)
            if smooth.dtype != torch.float32 or smooth.shape != expected_shape:
                raise ValueError("smooth must be FP32 [64,1536]")
            self._smooth = (
                smooth.to(self._device).bfloat16().float().contiguous().clone()
            )
        else:
            self._smooth = None
        self._context = MegaMoeCommContext(group, group_name)
        raw = torch.empty(
            COMPUTE_WORKSPACE_BYTES + WORKSPACE_ALIGNMENT_BYTES,
            dtype=torch.int8,
            device=self._device,
        )
        offset = (-raw.data_ptr()) % WORKSPACE_ALIGNMENT_BYTES
        end = offset + COMPUTE_WORKSPACE_BYTES
        self._workspace = raw[offset:end]
        self._program = None
        if program_artifact is not None:
            operator = MegaMoE(
                scale_alg=scale_alg,
                clamp=self._config.clamp,
                has_smooth=self._has_smooth,
                cube_cores=self._context.cube_cores,
                vector_cores=self._context.vector_cores,
            )
            self._program = compile_or_load(
                program_artifact,
                operator.__call__,
                *[
                    dsl.TensorSpec(shape, getattr(dsl.dtypes, dtype))
                    for shape, dtype in operator.tensor_layouts
                ],
                specialization=dict(
                    scale_alg=scale_alg,
                    clamp=self._config.clamp,
                    has_smooth=self._has_smooth,
                    cores=(operator.cube_cores, operator.vector_cores),
                ),
            )
        self._scale_alg, self._clamp = scale_alg, self._config.clamp

    @property
    def context(self):
        return self._context

    @property
    def model_arguments(self):
        return (*self._weights, self._smooth, self._workspace)

    def __call__(self, inputs):
        from samples.mc2.mega_moe.mega_moe.api import mega_moe

        arguments = (
            *Golden.reference_inputs(inputs),
            *self._weights,
            self._smooth,
            self._workspace,
        )
        if self._program is None:
            return mega_moe(
                *arguments, self._context, scale_alg=self._scale_alg, clamp=self._clamp
            )
        if self._smooth is None:
            shape = SMOOTH_LAYOUT[0]
            native_smooth = (
                self._workspace[: shape[0] * shape[1] * UINT32_BYTES]
                .view(torch.float32)
                .reshape(shape)
            )
        else:
            native_smooth = self._smooth
        outputs = tuple(
            torch.empty(shape, dtype=getattr(torch, dtype), device=self._device)
            for shape, dtype in PUBLIC_OUTPUT_LAYOUTS
        )
        self._program(
            *Golden.reference_inputs(inputs),
            *self._weights,
            native_smooth,
            self._workspace,
            *outputs,
            self._context.kernel_arg,
        )
        return outputs

    def close(self):
        if self._program is not None:
            self._program.close()
            self._program = None
        self._context.close()


def make_runner(rank, args, golden):
    artifact = Path(args.program_dir) / "mega_moe.so" if args.program_dir else None
    group = dist.group.WORLD
    group_name = group._get_backend(torch.device("npu", rank)).get_hccl_comm_name(rank)
    return Runner(
        group,
        group_name,
        program_artifact=artifact,
        scale_alg=args.scale_alg,
        clamp=args.clamp,
        **golden.get_packed_model(rank),
    )


def worker(rank, args):
    import torch_npu  # noqa: F401

    golden = Golden(
        WORLD_SIZE,
        scale_alg=args.scale_alg,
        smooth=args.smooth,
        structured=args.structured_weights,
        clamp=args.clamp,
        cases=args.cases,
    ).build_golden()
    torch.set_num_threads(CPU_THREADS)
    torch.npu.set_device(rank)
    dist.init_process_group(
        "hccl",
        rank=rank,
        world_size=WORLD_SIZE,
        timeout=timedelta(seconds=PROCESS_TIMEOUT_SECONDS),
    )
    runner = None
    try:
        runner = make_runner(rank, args, golden)
        for index, name in enumerate(args.cases):
            inputs = tuple(
                value.to(f"npu:{rank}").contiguous()
                for value in golden.get_inputs(rank, index)
            )
            outputs = runner(inputs)
            torch.npu.synchronize()
            golden.compare_outputs(outputs, rank, index)
            print(f"rank={rank} case={name} PASS", flush=True)
        dist.barrier()
        if rank == 0:
            print(
                f"PASS mega_moe precision ranks={WORLD_SIZE} cases={len(args.cases)}",
                flush=True,
            )
    finally:
        if runner is not None:
            runner.close()
        if dist.is_initialized():
            dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--devices",
        default=os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "0,1,2,3,4,5,6,7"),
    )
    parser.add_argument("--scale-alg", type=int, choices=(0, 1), default=0)
    parser.add_argument(
        "--smooth", action=argparse.BooleanOptionalAction, default=False
    )
    parser.add_argument("--clamp", type=float, default=10.0)
    parser.add_argument(
        "--structured-weights", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--cases", nargs="+", choices=ROUTES, default=list(ROUTES))
    parser.add_argument("--program-dir", type=Path)
    args = parser.parse_args()
    try:
        devices = [int(value) for value in args.devices.split(",")]
    except ValueError:
        parser.error("--devices must be comma-separated NPU IDs")
    if (
        len(devices) != WORLD_SIZE
        or len(set(devices)) != len(devices)
        or any(device < 0 for device in devices)
    ):
        parser.error(f"--devices must list {WORLD_SIZE} distinct nonnegative NPU IDs")
    os.environ["ASCEND_RT_VISIBLE_DEVICES"] = args.devices
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29500")
    os.environ.setdefault("HCCL_NPU_SOCKET_PORT_RANGE", "30000-31000")
    args.program_dir = str(args.program_dir) if args.program_dir else None
    try:
        mp.set_start_method("spawn")
    except RuntimeError:
        pass
    processes = []
    for rank in range(WORLD_SIZE):
        processes.append(mp.Process(target=worker, args=(rank, args)))
    for process in processes:
        process.start()
    for process in processes:
        process.join()
    failures = [process.exitcode for process in processes if process.exitcode != 0]
    if failures:
        raise SystemExit(failures[0] or 1)


if __name__ == "__main__":
    main()
