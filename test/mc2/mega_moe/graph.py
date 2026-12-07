# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Check torch.compile MegaMoE against the CPU golden."""

import argparse
from datetime import timedelta
import gc
import os
from types import SimpleNamespace

import torch
import torch.multiprocessing as mp

from samples.mc2.mega_moe.mega_moe.api import mega_moe
from samples.mc2.mega_moe.mega_moe.layout import (
    TOKEN_COUNT,
    WORLD_SIZE,
)

try:
    from .cpu_golden import Golden
    from .precision import CPU_THREADS, PROCESS_TIMEOUT_SECONDS, make_runner
except ImportError:
    from cpu_golden import Golden
    from precision import CPU_THREADS, PROCESS_TIMEOUT_SECONDS, make_runner

DEFAULT_DEVICES = ",".join(map(str, range(WORLD_SIZE)))
TEST_ROUTE = "customer-uniform"


class MegaMoeGraph(torch.nn.Module):
    def __init__(self, context):
        super().__init__()
        self.context = context

    def forward(
        self,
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
    ):
        return mega_moe(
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
            self.context,
        )


def worker(rank, world_size, local_tokens, clamp):
    import torch.distributed as dist
    import torch_npu  # noqa: F401

    torch.set_num_threads(CPU_THREADS)
    torch.npu.set_device(rank)
    runner = model = compiled_model = None
    try:
        dist.init_process_group(
            "hccl",
            rank=rank,
            world_size=world_size,
            timeout=timedelta(seconds=PROCESS_TIMEOUT_SECONDS),
        )
        golden = Golden(
            world_size,
            scale_alg=0,
            smooth=False,
            structured=True,
            clamp=clamp,
            cases=(TEST_ROUTE,),
        ).build_golden()
        config = SimpleNamespace(program_dir=None, scale_alg=0, clamp=clamp)
        runner = make_runner(rank, config, golden)
        inputs = tuple(
            value.to(f"npu:{rank}").contiguous() for value in golden.get_inputs(rank, 0)
        )
        graph_inputs = (*Golden.reference_inputs(inputs), *runner.model_arguments)
        model = MegaMoeGraph(runner.context).npu()
        compiled_model = torch.compile(model, backend="npugraph_ex", dynamic=False)

        compiled_model(*graph_inputs)
        torch.npu.synchronize()
        dist.barrier()
        print(f"GRAPH_COMPILED rank={rank}", flush=True)

        outputs = compiled_model(*graph_inputs)
        torch.npu.synchronize()
        golden.compare_outputs(outputs, rank, 0)
        dist.barrier()
        if rank == 0:
            print(
                f"PASS torch.compile mega_moe ranks={world_size} local_tokens={local_tokens}",
                flush=True,
            )
    finally:
        compiled_model = model = None
        torch._dynamo.reset()
        gc.collect()
        if runner is not None:
            runner.close()
        if dist.is_initialized():
            dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--devices",
        default=os.environ.get("ASCEND_RT_VISIBLE_DEVICES", DEFAULT_DEVICES),
    )
    parser.add_argument(
        "--local-tokens", type=int, choices=(TOKEN_COUNT,), default=TOKEN_COUNT
    )
    parser.add_argument("--clamp", type=float, default=10.0)
    args = parser.parse_args()
    try:
        devices = [int(value) for value in args.devices.split(",")]
    except ValueError:
        parser.error("--devices must be comma-separated NPU IDs")
    if devices != list(range(WORLD_SIZE)):
        parser.error("MegaMoE requires eight devices in rank order: " + DEFAULT_DEVICES)
    os.environ["ASCEND_RT_VISIBLE_DEVICES"] = args.devices
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29500")
    os.environ.setdefault("HCCL_NPU_SOCKET_PORT_RANGE", "30000-31000")

    try:
        mp.set_start_method("spawn")
    except RuntimeError:
        pass
    processes = [
        mp.Process(
            target=worker, args=(rank, len(devices), args.local_tokens, args.clamp)
        )
        for rank in range(len(devices))
    ]
    for process in processes:
        process.start()
    for process in processes:
        process.join()
    failures = [process.exitcode for process in processes if process.exitcode != 0]
    if failures:
        raise SystemExit(failures[0] or 1)


if __name__ == "__main__":
    main()
