# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Cold-L2 EP8 performance: graph replay, profiler audit and optional program comparison."""

import argparse
import configparser
import csv
from datetime import timedelta
from decimal import Decimal
import functools
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import re
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from cannbotdsl import (
    Buffer,
    MemLoc,
    Tensor,
    dtypes,
    get_block_idx,
    host,
    kernel,
    mem_copy,
)
from cannbotdsl.lang import vf
from cannbotdsl.ops import reg
from cannbotdsl.tensor import make_layout, tile_slice

from samples.mc2.mega_moe.mega_moe.config import MegaMoEConfig
from samples.mc2.mega_moe.mega_moe.layout import (
    CACHE_LINE_WORDS,
    INTERMEDIATE,
    LOCAL_EXPERTS,
    TOKEN_COUNT,
    UINT32_BYTES,
    WORLD_SIZE,
    FlatWindow,
)

try:
    from .cpu_golden import (
        Golden,
        PROCESS_TIMEOUT_SECONDS,
        PUBLIC_INPUT_LAYOUTS,
        PUBLIC_OUTPUT_LAYOUTS,
    )
except ImportError:
    from cpu_golden import (
        Golden,
        PROCESS_TIMEOUT_SECONDS,
        PUBLIC_INPUT_LAYOUTS,
        PUBLIC_OUTPUT_LAYOUTS,
    )


GRAPH_BATCH_SIZE = 10
MIN_FLUSH_BYTES = 512 * 1024 * 1024
L2_FLUSH_MULTIPLIER = 4
RESET_TILE_WORDS = 1024
RESET_VECTOR_LANES = 64
RESET_CORES = 8
PERCENTILES = (50, 95, 99)
DEVICE_ELF_SECTION = "__aicore_rel_binary"
ELF_EXECUTABLE = 0x4


@kernel
def reset_kernel(before: Tensor, after: Tensor):
    core = get_block_idx()
    zero = Buffer(MemLoc.UB, dtypes.int32, make_layout((RESET_TILE_WORDS,)))
    with vf(mode="simd"):
        mask = reg.full_mask()
        for index in range(RESET_TILE_WORDS // RESET_VECTOR_LANES):
            reg.vstore(
                zero,
                index * RESET_VECTOR_LANES,
                reg.vdups(dtypes.int32(0), dtype=dtypes.int32),
                mask,
            )
    for index in range(
        core, (before.shape[0] + RESET_TILE_WORDS - 1) // RESET_TILE_WORDS, RESET_CORES
    ):
        target = tile_slice(before, (RESET_TILE_WORDS,), (index,))
        mem_copy(target, zero[: target.shape[0]])
    for index in range(
        core, (after.shape[0] + RESET_TILE_WORDS - 1) // RESET_TILE_WORDS, RESET_CORES
    ):
        target = tile_slice(after, (RESET_TILE_WORDS,), (index,))
        mem_copy(target, zero[: target.shape[0]])


@host
def reset_control(before: Tensor, after: Tensor):
    reset_kernel[RESET_CORES](before, after)


@functools.lru_cache(maxsize=16)
def device_soc(device):
    text = subprocess.check_output(
        ["npu-smi", "info", "-t", "board", "-i", str(device)], text=True, timeout=10
    )
    chip, name = (
        re.search(r"Chip Name\s*:\s*(\S+)", text),
        re.search(r"NPU Name\s*:\s*(\S+)", text),
    )
    if chip is None or name is None:
        raise ValueError(f"cannot identify device {device}")
    return chip.group(1) + "_" + name.group(1)


def _platform_config(soc):
    roots = []
    ascend_home = os.environ.get("ASCEND_HOME_PATH")
    if ascend_home:
        roots.append(Path(ascend_home))
    roots.append(Path("/usr/local/Ascend/ascend-toolkit/latest"))
    for root in roots:
        for candidate in sorted(root.glob(f"*/data/platform_config/{soc}.ini")):
            return candidate
    raise ValueError(f"cannot locate {soc}.ini under {[str(root) for root in roots]}")


def cache_spec(device):
    soc = device_soc(device)
    if not soc.replace("_", "").isalnum():
        raise ValueError("invalid SoC name")
    path = _platform_config(soc)
    config = configparser.ConfigParser()
    config.read(path)
    sizes = [
        int(config[section]["l2_size"])
        for section in config.sections()
        if "l2_size" in config[section]
    ]
    if len(sizes) != 1:
        raise ValueError(f"cannot establish L2 size: {path}")
    return dict(
        cache_mode="cold_l2_fp32_reduce_reset",
        cache_flush_bytes=max(MIN_FLUSH_BYTES, L2_FLUSH_MULTIPLIER * sizes[0]),
        cache_reset="external_comm_control_preserve_lane_epochs",
        benchmark_soc=soc,
        l2_bytes=sizes[0],
        l2_size_source=str(path),
    )


class ColdL2Preamble:
    def __init__(self, buffer, inputs):
        import cannbotdsl as dsl

        device = inputs[0].device
        self.metadata = cache_spec(device.index)
        self.metadata.update(
            entry_sync="hccl-all-reduce",
            entry_collective_init="before_workspace",
            preamble_order=[
                "cold_l2",
                "transient_reset",
                "device_all_reduce",
                "target_kernel",
            ],
        )
        self.flush = torch.ones(
            self.metadata["cache_flush_bytes"] // 4, dtype=torch.float32, device=device
        )
        self.sink = torch.empty((), dtype=torch.float32, device=device)
        layout = buffer._context.layout
        self.before = buffer._pipeline_control[: layout.lane_epochs]
        after_begin = layout.lane_epochs + layout.mix_lanes * CACHE_LINE_WORDS
        self.after = buffer._pipeline_control[after_begin:]
        self.reset = dsl.compile(
            reset_control,
            *[
                dsl.TensorSpec(value.shape, dtypes.int32)
                for value in (self.before, self.after)
            ],
        )
        self.entry_token = torch.zeros(1, dtype=torch.float32, device=device)
        self.entry_group = buffer._group
        dist.all_reduce(self.entry_token, group=self.entry_group)
        torch.npu.synchronize()

    def __call__(self):
        torch.sum(self.flush, dim=0, out=self.sink)
        self.reset(self.before, self.after)
        dist.all_reduce(self.entry_token, group=self.entry_group)

    def close(self):
        self.reset.close()


def executable_sections(path):
    from elftools.elf.elffile import ELFFile

    outer = ELFFile(BytesIO(Path(path).read_bytes()))
    section = outer.get_section_by_name(DEVICE_ELF_SECTION)
    if section is None:
        raise ValueError(f"{path}: missing Ascend device ELF")
    device = ELFFile(BytesIO(section.data()))
    sections = {
        item.name: item.data()
        for item in device.iter_sections()
        if item["sh_flags"] & ELF_EXECUTABLE
    }
    if not sections or any(not value for value in sections.values()):
        raise ValueError(f"{path}: missing executable sections")
    return sections


def compare_device_code(before, after):
    original, current = executable_sections(before), executable_sections(after)
    if original != current:
        raise ValueError(f"device executable bytes changed: {before} vs {after}")
    return {name: hashlib.sha256(data).hexdigest() for name, data in original.items()}


def read_profile(folder, device, samples):
    rows = []
    for path in Path(folder).rglob("kernel_details*.csv"):
        with path.open() as stream:
            for row in csv.DictReader(stream):
                name = row["Name"]
                if int(float(row["Device_id"])) == device and (
                    name == "mega_moe_kernel" or "kernel_mega_moe_kernel_" in name
                ):
                    duration = float(row["Duration(us)"])
                    if not np.isfinite(duration) or duration <= 0:
                        raise ValueError("invalid kernel duration")
                    rows.append((Decimal(row["Start Time(us)"]), duration))
    rows.sort()
    if len(rows) != samples:
        raise RuntimeError(
            f"device{device}: expected {samples} kernel records, got {len(rows)}"
        )
    return [
        dict(start_time_us=str(start), duration_us=duration) for start, duration in rows
    ]


def entry_skew_report(reports):
    starts = [
        [Decimal(row["start_time_us"]) for row in report["target_records"]]
        for report in reports
    ]
    spread, end_spread, envelopes = [], [], []
    offsets = [[] for _ in reports]
    if any(len(values) != len(starts[0]) for values in starts):
        raise ValueError("rank sample counts differ")
    for index in range(len(starts[0])):
        origin = min(values[index] for values in starts)
        ends = [
            values[index] + Decimal(str(report["target_records"][index]["duration_us"]))
            for values, report in zip(starts, reports)
        ]
        spread.append(float(max(values[index] for values in starts) - origin))
        end_spread.append(float(max(ends) - min(ends)))
        envelopes.append(float(max(ends) - origin))
        for rank, values in enumerate(starts):
            offsets[rank].append(float(values[index] - origin))
    return dict(
        timestamp_source="profiler Start Time(us); ordinal pairing; calibrated, not cycle exact",
        start_spread_p50_us=float(np.percentile(spread, 50)),
        start_spread_p95_us=float(np.percentile(spread, 95)),
        end_spread_p50_us=float(np.percentile(end_spread, 50)),
        target_envelope_p50_us=float(np.percentile(envelopes, 50)),
        rank_start_offset_p50_us=[
            float(np.percentile(values, 50)) for values in offsets
        ],
        rank_duration_p50_us=[
            float(np.percentile(report["samples_us"], 50)) for report in reports
        ],
    )


def verify_replays(buffer, inputs, rank, args, golden):
    if not args.stress_replays:
        return
    preamble, graph = ColdL2Preamble(buffer, inputs), torch.npu.NPUGraph()
    outputs = buffer.allocate_outputs()
    try:
        with torch.npu.graph(graph, stream=torch.npu.current_stream()):
            preamble()
            buffer.mega_moe(*inputs, out=outputs)
        for iteration in range(args.stress_replays):
            buffer._rendezvous.barrier()
            for target, value in zip(inputs, golden.get_inputs(rank, iteration)):
                target.copy_(value)
            ws = FlatWindow()
            output_begin, output_end = ws.output, ws.output_ready
            buffer._owner_window[output_begin:output_end].fill_(165)
            for output in outputs:
                output.fill_(-999 if output.dtype == torch.bfloat16 else 171)
            torch.npu.synchronize()
            buffer._rendezvous.barrier()
            graph.replay()
            torch.npu.synchronize()
            buffer._rendezvous.barrier()

            def check():
                golden.compare_outputs(outputs, rank, iteration)

            collective_check(buffer, f"graph/{iteration}", rank, check)
        for target, value in zip(inputs, golden.get_inputs(rank, args.rounds - 1)):
            target.copy_(value)
        torch.npu.synchronize()
        buffer._rendezvous.barrier()
        print(
            f"rank={rank} changing graph {args.stress_replays} "
            "poisoned payload/three outputs/epochs PASS",
            flush=True,
        )
    finally:
        torch.npu.synchronize()
        graph = None
        preamble.close()


def measure(buffer, inputs, rank, args, golden, output_dir, profile_dir):
    import torch_npu

    rank_output = Path(output_dir) / f"rank{rank}"
    rank_output.mkdir(parents=True, exist_ok=True)
    rank_profile = Path(profile_dir) / f"rank{rank}"
    rank_profile.mkdir(parents=True, exist_ok=True)
    preamble, graph = ColdL2Preamble(buffer, inputs), None
    try:

        def invoke():
            preamble()
            return buffer.mega_moe(*inputs)

        for _ in range(GRAPH_BATCH_SIZE):
            invoke()
        torch.npu.synchronize()
        buffer._rendezvous.barrier()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=torch.npu.current_stream()):
            for _ in range(GRAPH_BATCH_SIZE):
                outputs = invoke()
        graph.replay()
        torch.npu.synchronize()
        buffer._rendezvous.barrier()
        options = dict(
            profiler_level=torch_npu.profiler.ProfilerLevel.Level0,
            export_type=torch_npu.profiler.ExportType.Text,
            data_simplification=False,
        )
        if args.profile:
            options.update(
                profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
                aic_metrics=torch_npu.profiler.AiCMetrics.PipeUtilization,
            )
        experimental = torch_npu.profiler._ExperimentalConfig(**options)
        with torch_npu.profiler.profile(
            activities=[
                torch_npu.profiler.ProfilerActivity.CPU,
                torch_npu.profiler.ProfilerActivity.NPU,
            ],
            schedule=lambda _: torch_npu.profiler.ProfilerAction.RECORD_AND_SAVE,
            on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(
                str(rank_profile)
            ),
            profile_memory=False,
            with_stack=False,
            experimental_config=experimental,
        ):
            for _ in range(args.samples // GRAPH_BATCH_SIZE):
                graph.replay()
            torch.npu.synchronize()
        buffer._rendezvous.barrier()
        golden.compare_outputs(outputs, rank, args.rounds - 1)
        records = read_profile(rank_profile, rank, args.samples)
        report = dict(
            rank=rank,
            device=rank,
            route=args.route,
            warmup=GRAPH_BATCH_SIZE,
            **preamble.metadata,
            target_records=records,
            samples_us=[record["duration_us"] for record in records],
            scale_alg=args.scale_alg,
            smooth=args.smooth,
            clamp=args.clamp,
            nz_weights=True,
            structured_weights=args.structured_weights,
            final_outputs_checked=True,
            launch_mode="graph_batch",
            trace_dir=str(rank_profile),
        )
        (rank_output / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
        print(
            f"rank={rank} profile final three outputs and lane epochs PASS", flush=True
        )
    finally:
        torch.npu.synchronize()
        graph = None
        preamble.close()


def worker(rank, args, output_dir, profile_dir, golden):
    import torch_npu

    torch.set_num_threads(2)
    torch.npu.set_device(rank)
    torch.npu.set_stream(torch.npu.Stream())
    torch_npu._C._npu_set_op_timeout_ms(60000)
    dist.init_process_group(
        "hccl",
        rank=rank,
        world_size=WORLD_SIZE,
        timeout=timedelta(seconds=PROCESS_TIMEOUT_SECONDS),
    )
    buffer = None
    try:
        token = torch.ones(1, dtype=torch.float32, device=f"npu:{rank}")
        dist.all_reduce(token)
        torch.npu.synchronize()
        if token.cpu().item() != WORLD_SIZE:
            raise AssertionError("HCCL warmup failed")
        group_rendezvous(dist.group.WORLD, "runner-start").barrier()
        buffer = make_buffer(rank, args, golden)
        reusable = buffer.allocate_outputs()
        for iteration in range(args.rounds):
            inputs = tuple(value.npu() for value in golden.get_inputs(rank, iteration))
            actual = buffer.mega_moe(*inputs, out=reusable if iteration % 2 else None)
            torch.npu.synchronize()

            def check():
                golden.compare_outputs(actual, rank, iteration)

            collective_check(buffer, f"check/{iteration}", rank, check)
            print(f"rank={rank} round={iteration} route={args.route} PASS", flush=True)
        verify_replays(buffer, inputs, rank, args, golden)
        measure(buffer, inputs, rank, args, golden, output_dir, profile_dir)
    finally:
        if buffer is not None:
            buffer.close()
        if dist.is_initialized():
            dist.destroy_process_group()


def summarize(output_dir, args):
    folder = Path(output_dir)
    reports = [
        json.loads((folder / f"rank{rank}/manifest.json").read_text())
        for rank in range(WORLD_SIZE)
    ]
    for rank, report in enumerate(reports):
        if (
            report["rank"] != rank
            or report["route"] != args.route
            or len(report["samples_us"]) != args.samples
        ):
            raise ValueError("rank sampling contract mismatch")
        if (
            not report["final_outputs_checked"]
            or report["cache_mode"] != "cold_l2_fp32_reduce_reset"
            or report["entry_sync"] != "hccl-all-reduce"
            or report["preamble_order"]
            != ["cold_l2", "transient_reset", "device_all_reduce", "target_kernel"]
        ):
            raise ValueError("inconsistent precision/cache protocol")
        if report["cache_flush_bytes"] < max(
            MIN_FLUSH_BYTES, L2_FLUSH_MULTIPLIER * report["l2_bytes"]
        ):
            raise ValueError("insufficient cold-L2 flush")
        if (
            read_profile(report["trace_dir"], rank, args.samples)
            != report["target_records"]
        ):
            raise ValueError("raw profiler CSV differs from samples report")
        if report["samples_us"] != [
            row["duration_us"] for row in report["target_records"]
        ]:
            raise ValueError("sample durations differ from original records")
    values = np.asarray([report["samples_us"] for report in reports]).max(axis=0)
    result = dict(
        route=args.route,
        samples=args.samples,
        aggregation="per-invocation maximum across eight ranks",
        **{
            f"p{percentile}_us": float(np.percentile(values, percentile))
            for percentile in PERCENTILES
        },
        max_us=float(values.max()),
        max_rank_samples_us=values.tolist(),
        all_samples_retained=True,
        entry_skew=entry_skew_report(reports),
        final_outputs_checked=True,
        cache_mode="cold_l2_fp32_reduce_reset",
        entry_sync="hccl-all-reduce",
        cache_flush_bytes=max(report["cache_flush_bytes"] for report in reports),
        rank_platforms={
            str(rank): report["benchmark_soc"] for rank, report in enumerate(reports)
        },
        scale_alg=args.scale_alg,
        smooth=args.smooth,
        clamp=args.clamp,
        nz_weights=True,
        structured_weights=args.structured_weights,
        launch_mode="graph_batch",
    )
    if args.max_p50_us is not None:
        result.update(
            p50_target_us=args.max_p50_us,
            p50_target_met=result["p50_us"] <= args.max_p50_us,
        )
    (folder / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", help="must match ASCEND_RT_VISIBLE_DEVICES")
    parser.add_argument("--local-tokens", type=int, default=TOKEN_COUNT)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--profile-dir", type=Path)
    parser.add_argument(
        "--profile",
        action="store_true",
        help="export pipe metrics with the detailed profiler",
    )
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--rounds", type=int, default=3, help="precision warmup rounds")
    parser.add_argument("--stress-replays", type=int, default=6)
    parser.add_argument("--scale-alg", type=int, choices=(0, 1), default=0)
    parser.add_argument("--smooth", action="store_true")
    parser.add_argument("--structured-weights", action="store_true")
    parser.add_argument("--clamp", type=float, default=10.0)
    parser.add_argument(
        "--route",
        choices=("customer-uniform", "customer-group4"),
        default="customer-uniform",
    )
    parser.add_argument("--program-dir", type=Path)
    parser.add_argument("--compare-program-dir", type=Path)
    parser.add_argument("--max-p50-us", type=float)
    args = parser.parse_args()
    if args.local_tokens != TOKEN_COUNT:
        parser.error(f"MegaMoE requires --local-tokens {TOKEN_COUNT}")
    if (
        args.samples < GRAPH_BATCH_SIZE
        or args.samples % GRAPH_BATCH_SIZE
        or args.rounds < 1
    ):
        parser.error(
            "samples must be divisible by graph batch size and rounds must be positive"
        )
    if args.stress_replays < 0:
        parser.error("--stress-replays must be nonnegative")
    if args.max_p50_us is not None and (
        not np.isfinite(args.max_p50_us) or args.max_p50_us <= 0
    ):
        parser.error("--max-p50-us must be finite and positive")
    allocated = os.environ.get("ASCEND_RT_VISIBLE_DEVICES")
    if not allocated:
        parser.error("device allocation is required")
    if args.devices is not None and args.devices != allocated:
        parser.error("--devices must match ASCEND_RT_VISIBLE_DEVICES")
    try:
        devices = [int(value) for value in allocated.split(",")]
    except ValueError:
        parser.error("ASCEND_RT_VISIBLE_DEVICES must be comma-separated NPU IDs")
    if len(devices) != WORLD_SIZE or len(set(devices)) != WORLD_SIZE:
        parser.error(f"this benchmark requires {WORLD_SIZE} visible devices")

    output_dir = (args.output_dir or Path("/tmp/mega_moe_graph")).resolve()
    profile_dir = (args.profile_dir or Path("/tmp/mega_moe_graph_profile")).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    profile_dir.mkdir(parents=True, exist_ok=True)
    program_dir = (
        args.program_dir.resolve() if args.program_dir else output_dir / "programs"
    )
    program_dir.mkdir(parents=True, exist_ok=True)
    args.program_dir = str(program_dir)
    args.compare_program_dir = (
        args.compare_program_dir.resolve() if args.compare_program_dir else None
    )
    args.clamp = MegaMoEConfig(scale_alg=args.scale_alg, clamp=args.clamp).clamp
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29500")
    os.environ.setdefault("HCCL_NPU_SOCKET_PORT_RANGE", "30000-31000")

    cases = (args.route,) * max(args.rounds, args.stress_replays, 1)
    golden = Golden(
        WORLD_SIZE,
        scale_alg=args.scale_alg,
        smooth=bool(args.smooth),
        structured=args.structured_weights,
        clamp=args.clamp,
        cases=cases,
    ).build_golden()

    mp.set_start_method("spawn")
    processes = [
        mp.Process(target=worker, args=(rank, args, output_dir, profile_dir, golden))
        for rank in range(WORLD_SIZE)
    ]
    for process in processes:
        process.start()
    for process in processes:
        process.join()
    failures = [process.exitcode for process in processes if process.exitcode != 0]
    if failures:
        raise SystemExit(failures[0] or 1)

    result = summarize(output_dir, args)
    if args.compare_program_dir is not None:
        result["binary_checks"] = compare_device_code(
            args.compare_program_dir / "mega_moe.so", program_dir / "mega_moe.so"
        )
        (output_dir / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            {
                key: result[key]
                for key in ("route", "p50_us", "p95_us", "p99_us", "max_us")
            },
            indent=2,
        ),
        flush=True,
    )
    if not result.get("p50_target_met", True):
        raise SystemExit(1)


class HostRendezvous:
    """Test-only CPU barrier and error exchange, outside the operator context."""

    def __init__(self, store, rank, size, *, timeout=PROCESS_TIMEOUT_SECONDS):
        self.store, self.rank, self.size = store, rank, size
        self.timeout = timedelta(seconds=timeout)
        self.epoch = 0

    def barrier(self):
        keys = [f"{self.epoch}/{rank}" for rank in range(self.size)]
        self.epoch += 1
        self.store.set(keys[self.rank], b"ready")
        self.store.wait(keys, self.timeout)


def group_rendezvous(group, tag):
    from torch.distributed.distributed_c10d import _get_process_group_store

    store = dist.PrefixStore(f"mega_moe-test/{tag}/", _get_process_group_store(group))
    rank = dist.get_rank(group)
    generation = store.add(f"generation/{rank}", 1)
    return HostRendezvous(
        dist.PrefixStore(f"{generation}/", store), rank, dist.get_world_size(group)
    )


def collective_check(buffer, key, rank, check):
    failure = ""
    try:
        check()
    except Exception as error:
        failure = f"{type(error).__name__}: {error}"
    store = buffer._rendezvous.store
    store.set(f"{key}/{rank}", failure.encode())
    errors = [store.get(f"{key}/{peer}").decode() for peer in range(WORLD_SIZE)]
    if any(errors):
        raise AssertionError(
            "EP8 validation failed: " + next(error for error in errors if error)
        )


class PreparedCase:
    """Test-only AOT driver retaining access to intermediate storage and output redzones."""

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
        from samples.mc2.mega_moe.mega_moe.layout import (
            MegaMoeWorkspaceLayout,
        )

        try:
            from .program_artifact import compile_or_load
        except ImportError:
            from program_artifact import compile_or_load

        self._group = group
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
            if smooth.dtype != torch.float32 or smooth.shape != (
                LOCAL_EXPERTS,
                INTERMEDIATE,
            ):
                raise ValueError("smooth must be FP32 [64,1536]")
            self._smooth = (
                smooth.to(self._device).bfloat16().float().contiguous().clone()
            )
        else:
            self._smooth = None
        self._rendezvous = group_rendezvous(group, "prepared-case")
        self._context = MegaMoeCommContext(group, group_name)
        self._owner_window = self._context.workspaces[1]
        self._closed, self._stream, self._program = False, None, None
        try:
            comm_layout = self._context.layout
            begin = comm_layout.get_peer_addresses_offset()
            end = begin + comm_layout.get_peer_addresses_bytes()
            peer_table = self._owner_window[begin:end].cpu().view(torch.int64)
            if not bool((peer_table != 0).all()):
                raise RuntimeError("peer address table contains an uninitialized entry")
            if int(peer_table[self._context.rank_id]) != self._owner_window.data_ptr():
                raise RuntimeError(
                    "peer address table does not contain the local workspace"
                )
            begin = comm_layout.get_control_offset()
            end = begin + comm_layout.get_control_bytes()
            self._pipeline_control = self._owner_window[begin:end].view(torch.int32)
            self._bind_workspace(
                torch.empty(
                    MegaMoeWorkspaceLayout().get_total_size(),
                    dtype=torch.int8,
                    device=self._device,
                )
            )
            self._operator = MegaMoE(
                scale_alg=scale_alg,
                clamp=self._config.clamp,
                has_smooth=self._has_smooth,
                cube_cores=self._context.cube_cores,
                vector_cores=self._context.vector_cores,
            )
            self._program = compile_or_load(
                program_artifact,
                self._operator.__call__,
                *[
                    dsl.TensorSpec(shape, getattr(dsl.dtypes, dtype))
                    for shape, dtype in self._operator.tensor_layouts
                ],
                specialization=dict(
                    scale_alg=scale_alg,
                    clamp=self._config.clamp,
                    has_smooth=self._has_smooth,
                    cores=(self._operator.cube_cores, self._operator.vector_cores),
                ),
            )
        except Exception:
            self._context.close()
            raise

    def _bind_workspace(self, workspace):
        from samples.mc2.mega_moe.mega_moe.layout import (
            SMOOTH_LAYOUT,
            MegaMoeWorkspaceLayout,
        )

        layout = MegaMoeWorkspaceLayout()
        if (
            workspace.dtype != torch.int8
            or workspace.numel() != layout.get_total_size()
        ):
            raise ValueError("invalid test compute workspace")
        self._workspace = workspace
        shape = SMOOTH_LAYOUT[0]
        self._native_smooth = (
            self._smooth
            if self._has_smooth
            else workspace[: shape[0] * shape[1] * UINT32_BYTES]
            .view(torch.float32)
            .reshape(shape)
        )

    def allocate_outputs(self):
        return tuple(
            torch.empty(shape, dtype=getattr(torch, dtype), device=self._device)
            for shape, dtype in PUBLIC_OUTPUT_LAYOUTS
        )

    def mega_moe(self, *inputs, out=None):
        import torch_npu

        if self._closed or self._program is None:
            raise RuntimeError("prepared case is closed")
        self._context._require_open()
        if len(inputs) != len(PUBLIC_INPUT_LAYOUTS):
            raise ValueError("expected six inputs")
        stream = torch.npu.current_stream(self._device)
        if self._stream is not None and stream != self._stream:
            raise ValueError("use the same NPU stream")
        outputs = self.allocate_outputs() if out is None else tuple(out)
        if len(outputs) != len(PUBLIC_OUTPUT_LAYOUTS):
            raise ValueError("expected three outputs")
        for tensor, (shape, dtype) in zip(
            (*inputs, *outputs), PUBLIC_INPUT_LAYOUTS + PUBLIC_OUTPUT_LAYOUTS
        ):
            if (
                tensor.shape != shape
                or tensor.dtype != getattr(torch, dtype)
                or tensor.device != self._device
                or not tensor.is_contiguous()
                or torch_npu.get_npu_format(tensor) not in (0, 2)
            ):
                raise ValueError("input/output must match the contiguous ND ABI")
        spans = [
            (value.data_ptr(), value.data_ptr() + value.numel() * value.element_size())
            for value in inputs
        ]
        for value in outputs:
            begin, end = (
                value.data_ptr(),
                value.data_ptr() + value.numel() * value.element_size(),
            )
            if any(begin < right and left < end for left, right in spans):
                raise ValueError(
                    "output storage must not overlap inputs or other outputs"
                )
            spans.append((begin, end))
        self._stream = stream
        self._program(
            *Golden.reference_inputs(inputs),
            *self._weights,
            self._native_smooth,
            self._workspace,
            *outputs,
            self._context.kernel_arg,
        )
        return outputs

    def close(self):
        if self._closed:
            return
        torch.npu.synchronize(self._device)
        if self._program is not None:
            self._program.close()
            self._program = None
        self._rendezvous.barrier()
        self._context.close()
        self._closed = True


def make_buffer(rank, args, golden):
    artifact = Path(args.program_dir) / "mega_moe.so" if args.program_dir else None
    group = dist.group.WORLD
    group_name = group._get_backend(torch.device("npu", rank)).get_hccl_comm_name(rank)
    return PreparedCase(
        group,
        group_name,
        program_artifact=artifact,
        scale_alg=args.scale_alg,
        clamp=args.clamp,
        **golden.get_packed_model(rank),
    )


if __name__ == "__main__":
    main()
