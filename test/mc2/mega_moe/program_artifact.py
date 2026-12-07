# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Verified native program reuse; existing binary and metadata files are read-only."""

import hashlib
import json
from pathlib import Path
import tempfile

SRC = Path(__file__).resolve().parents[3] / "samples" / "mc2" / "mega_moe"
SIGNATURE_VERSION = 8
CONTRACT_VERSION = 1


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _source_digest():
    sources = hashlib.sha256()
    for source in sorted(SRC.rglob("*.py")):
        sources.update(str(source.relative_to(SRC)).encode())
        sources.update(source.read_bytes())
    return sources.hexdigest()


def _contract(args):
    import cannbotdsl as dsl

    contract = []
    for arg in args:
        if isinstance(arg, dsl.TensorSpec):
            contract.append(dict(shape=list(arg.shape), dtype=str(arg.dtype)))
        elif isinstance(arg, dsl.comm.UbMemConnection):
            contract.append(dict(handle=arg.handle_kind))
        elif isinstance(arg, (bool, int, float, str)) or arg is None:
            contract.append(arg)
        else:
            contract.append(str(arg))
    return contract


def _load(path, signature, metadata, expected):
    import cannbotdsl as dsl

    if not signature.is_file():
        raise ValueError(f"native artifact signature missing: {path}")
    recorded = json.loads(signature.read_text())
    if recorded.get("version") != SIGNATURE_VERSION:
        raise ValueError(
            f"legacy artifact has a different device ABI; preserve it and use a fresh directory: {path}"
        )
    expected["binary_sha256"] = _sha256(path)
    expected["metadata_sha256"] = _sha256(metadata)
    if recorded != expected:
        raise ValueError(
            f"native artifact source/config/checksum mismatch; use a fresh directory: {path}"
        )
    print(f"Loading fixed UBMEM program: {path}", flush=True)
    return dsl.load(str(path))


def compile_or_load(path, function, *args, specialization):
    import cannbotdsl as dsl
    import fcntl

    if path is None:
        return dsl.compile(function, *args)
    path = Path(path).resolve()
    signature = path.with_suffix(".signature.json")
    metadata = path.with_suffix(".so.meta.json")
    expected = json.loads(
        json.dumps(
            dict(
                version=SIGNATURE_VERSION,
                contract_version=CONTRACT_VERSION,
                source_sha256=_source_digest(),
                contract=_contract(args),
                specialization=specialization,
            )
        )
    )
    if path.exists():
        return _load(path, signature, metadata, expected)
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_key = hashlib.sha256(str(path).encode()).hexdigest()
    lock = Path(tempfile.gettempdir()) / f"cannbot-mega-moe-{lock_key}.lock"
    with lock.open("w") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        if path.exists():
            return _load(path, signature, metadata, expected)
        if signature.exists() or metadata.exists():
            raise ValueError(
                f"incomplete native artifact; use a fresh directory: {path}"
            )
        program = dsl.compile(function, *args)
        try:
            program.save(str(path))
            expected["binary_sha256"] = _sha256(path)
            expected["metadata_sha256"] = _sha256(metadata)
            with signature.open("x") as stream:
                json.dump(expected, stream, indent=2)
                stream.write("\n")
        except Exception:
            program.close()
            raise
        print(f"Saved fixed UBMEM program: {path}", flush=True)
        return program
