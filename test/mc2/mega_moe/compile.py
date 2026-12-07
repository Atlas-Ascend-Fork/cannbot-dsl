# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Precompile the MegaMoE program into the DSL disk cache or a reusable artifact."""

import argparse
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--program-dir", type=Path, help="write one reusable mega_moe.so artifact here"
    )
    parser.add_argument(
        "--cache-only",
        action="store_true",
        help="only warm the DSL cache; write no artifact",
    )
    parser.add_argument("--scale-alg", type=int, choices=(0, 1), default=0)
    parser.add_argument(
        "--smooth", action=argparse.BooleanOptionalAction, default=False
    )
    parser.add_argument("--clamp", type=float, default=10.0)
    parser.add_argument("--arch", default="dav-3510")
    parser.add_argument("--aic-count", type=int, help="override the platform AIC count")
    parser.add_argument("--aiv-count", type=int, help="override the platform AIV count")
    parser.add_argument(
        "--cache-dir", type=Path, default=os.environ.get("CANNBOTDSL_CACHE_DIR")
    )
    args = parser.parse_args()
    if args.cache_only and args.program_dir is not None:
        parser.error("use either --program-dir or --cache-only")
    if args.cache_dir is None:
        parser.error("set CANNBOTDSL_CACHE_DIR or pass --cache-dir")
    for name in ("aic_count", "aiv_count"):
        value = getattr(args, name)
        if value is not None and value < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive")

    cache_dir = args.cache_dir.expanduser().resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ["CANNBOTDSL_CACHE_DIR"] = str(cache_dir)
    os.environ["CANNBOTDSL_NPU_ARCH"] = args.arch
    os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"

    toolkit = os.environ.get("ASCEND_HOME_PATH")
    if toolkit:
        include = Path(toolkit) / "python/site-packages/cannbotdsl/include"
        if (include / "comm/aiv_comm_device.h").is_file():
            cpath = os.environ.get("CPATH")
            os.environ["CPATH"] = os.pathsep.join(filter(None, (cpath, str(include))))

    import cannbotdsl as dsl
    from cannbotdsl import get_platform_info
    from samples.mc2.mega_moe.mega_moe.kernel import MegaMoE
    from samples.mc2.mega_moe.mega_moe.config import MegaMoEConfig

    try:
        platform = get_platform_info()
        platform_aic = platform.cube_core_num if platform.available else None
        platform_aiv = platform.vector_core_num if platform.available else None
    except Exception:
        platform_aic = platform_aiv = None
    aic = args.aic_count if args.aic_count is not None else platform_aic
    aiv = args.aiv_count if args.aiv_count is not None else platform_aiv
    if aic is None or aiv is None:
        parser.error("platform core counts unavailable; pass --aic-count/--aiv-count")
    if platform_aic is not None and (aic, aiv) != (platform_aic, platform_aiv):
        parser.error(
            f"--aic-count/--aiv-count ({aic}/{aiv}) must match the platform ({platform_aic}/{platform_aiv}) "
            "until kernel compilation is fully core-parameterized"
        )

    config = MegaMoEConfig(scale_alg=args.scale_alg, clamp=args.clamp)
    operator = MegaMoE(
        scale_alg=args.scale_alg,
        clamp=config.clamp,
        has_smooth=args.smooth,
        cube_cores=aic,
        vector_cores=aiv,
    )
    specialization = dict(
        scale_alg=args.scale_alg,
        clamp=config.clamp,
        has_smooth=args.smooth,
        cores=(operator.cube_cores, operator.vector_cores),
    )
    specs = [
        dsl.TensorSpec(shape, getattr(dsl.dtypes, dtype))
        for shape, dtype in operator.tensor_layouts
    ]

    if args.program_dir is None:
        program = dsl.compile(operator.__call__, *specs)
        program.close()
        mode = "cache only"
    else:
        try:
            from .program_artifact import compile_or_load
        except ImportError:
            from program_artifact import compile_or_load

        program_dir = args.program_dir.expanduser().resolve()
        artifact = program_dir / "mega_moe.so"
        program = compile_or_load(
            artifact, operator.__call__, *specs, specialization=specialization
        )
        program.close()
        mode = f"artifact={artifact}"

    print(
        f"Compiled MegaMoE for {args.arch}, {aic} AIC / {aiv} AIV, scale_alg={args.scale_alg}, "
        f"smooth={args.smooth}, clamp={config.clamp} ({mode})."
    )
    print(f"Set CANNBOTDSL_CACHE_DIR={cache_dir} when running the NPU tests.")


if __name__ == "__main__":
    main()
