# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Shared CPU golden models, inputs and references for MegaMoE cases."""

import torch

from samples.mc2.mega_moe.mega_moe.tensor_contract import (
    EXPERT_COUNT,
    FP32_VECTOR_LANES,
    FP4_SCALE_BIAS,
    FP4_SCALE_MAX,
    FP4_SCALE_MIN,
    FRAGMENT_ROWS,
    INPUT_LAYOUTS,
    INTERMEDIATE,
    LOCAL_EXPERTS,
    MX_GROUP_ELEMENTS,
    OUTPUT_LAYOUTS,
    RANKS_PER_ISLAND,
    ROUTED_HIDDEN,
    ROUTED_SCALES,
    SCALE_PAIR,
    SHARED_HIDDEN,
    SHARED_SCALES,
    TILE_N,
    TOKEN_COUNT,
    TOP_K,
    UINT64_BYTES,
    WORLD_SIZE,
)

ROUTES = (
    "uniform",
    "balanced-skew",
    "random",
    "concentrated",
    "customer-uniform",
    "customer-group4",
)

RANDOM_CASES = (
    "independent_random",
    "route_boundaries",
    "channel_outliers",
    "scale_variation",
    "layout_impulses",
    "empty_owners",
    "self_only",
    "cross_island",
    "zero_payload",
    "one_hot_gates",
    "small_gates",
    "signed_cancellation",
)

ROUTE_BOUNDARIES = (
    0,
    1,
    15,
    16,
    17,
    31,
    32,
    33,
    63,
    64,
    65,
    127,
    128,
    129,
    255,
    256,
    257,
    383,
    384,
)

PINNED_EXPERTS = (
    0,
    1,
    15,
    16,
    31,
    32,
    63,
    64,
    65,
    127,
    128,
    255,
    256,
    383,
    384,
    447,
    448,
    510,
    511,
)

CHANNEL_BOUNDARIES = (0, 15, 16, 31, 32, 127, 128, 255, 256, 511, 512, 1023, 1024, 1535)

ROUTE_ROTATION = 37

SKEW_ROTATION = 7

RANDOM_SEED = 110012

RANK_SEED_STRIDE = 4096

BASE_SEED = 20261118

CASE_SEED_STRIDE = 7919

WEIGHT_SCALE = 117

INPUT_SCALE = 127

WEIGHT_EXPONENT = -10

FP4_ONES = 0x22

WEIGHT_PATTERN = (0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 0.0)

E8M0_BIAS = 127

MX_PAIR_ELEMENTS = MX_GROUP_ELEMENTS * SCALE_PAIR

BF16_MAGNITUDE_MASK = 0x7FFF

BF16_MANTISSA_BITS = 7

BF16_MANTISSA_MASK = (1 << BF16_MANTISSA_BITS) - 1

MX_FP8_EXPONENT_OFFSET = 8

MX_CEIL_MANTISSA_BOUNDARY = 0x60

SPECIAL_EXPONENT = 255

MASK32 = (1 << 32) - 1

MASK64 = (1 << (UINT64_BYTES * 8)) - 1

SERIAL_HALF_RANGE = 1 << 31

POISON_BYTE = 165

WORKSPACE_REUSE_PATTERNS = (None, None, POISON_BYTE, 255, 0, 1)

WORKSPACE_GRAPH_REPLAYS = 4

WORKSPACE_EPOCH_SEEDS = (SERIAL_HALF_RANGE - 2, MASK32 - 1, MASK64 - 1)

WORKSPACE_WRAP_CALLS = 3

WORKSPACE_REUSE_CHECKS = (
    len(WORKSPACE_REUSE_PATTERNS)
    + 2 * WORKSPACE_GRAPH_REPLAYS
    + len(WORKSPACE_EPOCH_SEEDS) * WORKSPACE_WRAP_CALLS
)

GUARD_BYTES = 512

OP_TIMEOUT_MILLISECONDS = 60000

PROCESS_TIMEOUT_SECONDS = 180

DEFAULT_CASE_TIMEOUT = 1800

CPU_THREADS = 2

FIXTURE_TO_REFERENCE = (4, 5, 2, 3, 0, 1)

PUBLIC_INPUT_LAYOUTS = [INPUT_LAYOUTS[index] for index in FIXTURE_TO_REFERENCE]

PUBLIC_OUTPUT_LAYOUTS = list(OUTPUT_LAYOUTS)

NZ_ROWS = FRAGMENT_ROWS
NZ_COLUMNS = MX_GROUP_ELEMENTS
GATE_PAIR_ROWS = TILE_N // 2
PACKED_NZ_COLUMNS = NZ_COLUMNS // 2


def _cpu_storage(tensor):
    if not isinstance(tensor, torch.Tensor):
        raise TypeError("weights and scales must be tensors")
    if tensor.device.type in ("npu", "privateuseone"):
        import torch_npu

        if torch_npu.get_npu_format(tensor) not in (0, 2):
            tensor = torch_npu.npu_format_cast(tensor, 2)
    return tensor.detach().cpu().contiguous()


def _compact_scales(scales, prefix, n, k):
    expected = prefix + (n, k // (MX_GROUP_ELEMENTS * SCALE_PAIR), SCALE_PAIR)
    if (
        not isinstance(scales, torch.Tensor)
        or scales.dtype != torch.uint8
        or tuple(scales.shape) != expected
    ):
        raise ValueError(f"expected E8M0 uint8 scales {expected}")
    return _cpu_storage(scales).reshape(*prefix, n, k // MX_GROUP_ELEMENTS).clone()


def _pack_shared_weight(weight, scales, *, n, k):
    """N256-major FP8 NZ and full-K paired E8M0; permutations only."""
    weight = _cpu_storage(weight)
    compact = _compact_scales(scales, (), n, k)
    if tuple(weight.shape) == (n, k) and weight.dtype == torch.float8_e4m3fn:
        dense = weight
    elif tuple(weight.shape) == (k // NZ_COLUMNS, n // NZ_ROWS, NZ_ROWS, NZ_COLUMNS):
        if weight.dtype not in (torch.float8_e4m3fn, torch.uint8):
            raise ValueError("FP8 NZ carrier must be E4M3 or uint8")
        dense = (
            weight.view(torch.uint8)
            .transpose(-4, -3)
            .transpose(-3, -2)
            .contiguous()
            .reshape(n, k)
        )
    else:
        raise ValueError(
            f"unsupported FP8 weight shape/dtype: {tuple(weight.shape)}, {weight.dtype}"
        )
    encoded = dense.view(torch.uint8).reshape(
        n // TILE_N, TILE_N, k // NZ_COLUMNS, NZ_COLUMNS
    )
    encoded = (
        encoded.transpose(-3, -2)
        .contiguous()
        .reshape(n // TILE_N, TILE_N, k)
        .view(torch.float8_e4m3fn)
    )
    paired = compact.reshape(
        n // TILE_N, TILE_N, k // (MX_GROUP_ELEMENTS * SCALE_PAIR), SCALE_PAIR
    )
    paired = paired.transpose(-3, -2).contiguous()
    return encoded.clone(), paired.clone()


def _pair_gate_up_rows(packed, scales):
    """Interleave gate128/up128 rows; preserve packed FP4 bytes and their scales."""
    n = packed.shape[-2]
    if n % TILE_N or scales.shape[-2] != n:
        raise ValueError(
            "paired gate/up requires N divisible by 256 and matching scale rows"
        )
    order = torch.arange(n, device=packed.device).reshape(
        2, n // TILE_N, GATE_PAIR_ROWS
    )
    order = order.transpose(0, 1).reshape(n)
    return (
        packed.index_select(-2, order).contiguous(),
        scales.index_select(-2, order.to(scales.device)).contiguous(),
    )


def _pack_expert_weight(weight, scales, *, n, k, gate_up=False):
    """Pack native FP4 B and compensate the decoder's exact power-of-two scale."""
    weight = _cpu_storage(weight)
    native_fp4 = getattr(torch, "float4_e2m1fn_x2", None)
    if native_fp4 is not None and weight.dtype == native_fp4:
        weight = weight.view(torch.uint8)
    if weight.dtype != torch.uint8:
        raise ValueError("routed weights require packed E2M1 uint8 carriers")
    prefix = (LOCAL_EXPERTS,)
    dense_shape = prefix + (n, k // 2)
    nz_shape = prefix + (k // NZ_COLUMNS, n // NZ_ROWS, NZ_ROWS, PACKED_NZ_COLUMNS)
    if tuple(weight.shape) == dense_shape:
        packed = weight
    elif tuple(weight.shape) == nz_shape:
        packed = (
            weight.transpose(-4, -3).transpose(-3, -2).contiguous().reshape(dense_shape)
        )
    else:
        raise ValueError(f"unsupported FP4 carrier shape {tuple(weight.shape)}")
    compact = _compact_scales(scales, prefix, n, k)
    if bool(((compact < FP4_SCALE_MIN) | (compact > FP4_SCALE_MAX)).any()):
        raise ValueError(
            f"experiment70 requires routed weight scales in [{FP4_SCALE_MIN}, {FP4_SCALE_MAX}]"
        )
    if gate_up:
        packed, compact = _pair_gate_up_rows(packed, compact)
    encoded = packed.reshape(
        *prefix, n // TILE_N, TILE_N, k // NZ_COLUMNS, PACKED_NZ_COLUMNS
    )
    encoded = (
        encoded.transpose(-3, -2)
        .contiguous()
        .reshape(*prefix, n // TILE_N, TILE_N, k // 2)
    )
    compensated = (compact.to(torch.int16) + FP4_SCALE_BIAS).to(torch.uint8)
    paired = compensated.reshape(
        *prefix, n // TILE_N, TILE_N, k // (MX_GROUP_ELEMENTS * SCALE_PAIR), SCALE_PAIR
    )
    paired = paired.transpose(-3, -2).contiguous()
    return encoded.clone(), paired.clone()


class Golden:
    """Own MegaMoE golden models, inputs, references and comparisons."""

    def __init__(
        self,
        world_size=WORLD_SIZE,
        *,
        scale_alg=0,
        smooth=False,
        structured=False,
        clamp=10.0,
        cases=ROUTES,
    ):
        self.world_size = world_size
        self.scale_alg = scale_alg
        self.smooth = smooth
        self.structured = structured
        self.clamp = clamp
        self.cases = tuple(cases)
        self.__built = False
        self.__models = {}
        self.__packed = {}
        self.__inputs = {}
        self.__references = {}

    def build_golden(self):
        """Mark the golden ready; model weights and case tensors are built on demand."""
        self.__built = True
        return self

    def _require_built(self):
        if not self.__built:
            raise RuntimeError(
                "call build_golden() before requesting inputs or comparing results"
            )

    def _build_model(self, rank):
        shared_w1 = torch.ones((SHARED_HIDDEN, SHARED_HIDDEN)).to(torch.float8_e4m3fn)
        shared_w2 = torch.ones((SHARED_HIDDEN, INTERMEDIATE)).to(torch.float8_e4m3fn)
        expert_w1 = torch.full(
            (LOCAL_EXPERTS, 2 * INTERMEDIATE, INTERMEDIATE // 2),
            FP4_ONES,
            dtype=torch.uint8,
        )
        expert_w2 = torch.full(
            (LOCAL_EXPERTS, ROUTED_HIDDEN, INTERMEDIATE // 2),
            FP4_ONES,
            dtype=torch.uint8,
        )
        if self.structured:
            shared_w1 = self.structured_weight(SHARED_HIDDEN, SHARED_HIDDEN)
            shared_w2 = self.structured_weight(SHARED_HIDDEN, INTERMEDIATE)
            expert_w1 = self.structured_weight(
                2 * INTERMEDIATE, INTERMEDIATE, LOCAL_EXPERTS
            )
            expert_w2 = self.structured_weight(
                ROUTED_HIDDEN, INTERMEDIATE, LOCAL_EXPERTS
            )
        expert_s2 = (
            WEIGHT_SCALE + rank + torch.arange(LOCAL_EXPERTS) % RANKS_PER_ISLAND
        ).to(torch.uint8)
        expert_s2 = (
            expert_s2[:, None, None, None]
            .expand(-1, ROUTED_HIDDEN, ROUTED_SCALES // SCALE_PAIR, SCALE_PAIR)
            .contiguous()
        )
        model = dict(
            shared_gate_up=shared_w1,
            shared_gate_up_sf=torch.full(
                (SHARED_HIDDEN, SHARED_SCALES // SCALE_PAIR, SCALE_PAIR),
                WEIGHT_SCALE,
                dtype=torch.uint8,
            ),
            shared_down=shared_w2,
            shared_down_sf=torch.full(
                (SHARED_HIDDEN, ROUTED_SCALES // SCALE_PAIR, SCALE_PAIR),
                WEIGHT_SCALE,
                dtype=torch.uint8,
            ),
            expert_gate_up=expert_w1,
            expert_gate_up_sf=torch.full(
                (
                    LOCAL_EXPERTS,
                    2 * INTERMEDIATE,
                    ROUTED_SCALES // SCALE_PAIR,
                    SCALE_PAIR,
                ),
                WEIGHT_SCALE,
                dtype=torch.uint8,
            ),
            expert_down=expert_w2,
            expert_down_sf=expert_s2,
        )
        if self.smooth:
            model["smooth"] = self.smooth_values(
                torch.arange(LOCAL_EXPERTS), INTERMEDIATE
            )
        return model

    def get_model(self, rank):
        self._require_built()
        if rank not in self.__models:
            self.__models[rank] = self._build_model(rank)
        return dict(self.__models[rank])

    def get_packed_model(self, rank):
        self._require_built()
        if rank not in self.__packed:
            model = self.get_model(rank)
            packed = {}
            for name, k in (
                ("shared_gate_up", SHARED_HIDDEN),
                ("shared_down", INTERMEDIATE),
            ):
                weight, scales = _pack_shared_weight(
                    model[name], model[name + "_sf"], n=SHARED_HIDDEN, k=k
                )
                packed[name], packed[name + "_sf"] = weight, scales
            for name, n, gate_up in (
                ("expert_gate_up", 2 * INTERMEDIATE, True),
                ("expert_down", ROUTED_HIDDEN, False),
            ):
                weight, scales = _pack_expert_weight(
                    model[name],
                    model[name + "_sf"],
                    n=n,
                    k=INTERMEDIATE,
                    gate_up=gate_up,
                )
                packed[name], packed[name + "_sf"] = weight, scales
            if "smooth" in model:
                packed["smooth"] = model["smooth"]
            self.__packed[rank] = packed
        return dict(self.__packed[rank])

    def get_inputs(self, rank, index):
        self._require_built()
        key = (rank, index)
        if key not in self.__inputs:
            self.__inputs[key] = self.fixture(
                rank, index, self.cases[index % len(self.cases)]
            )
        return self.__inputs[key]

    def get_reference(self, rank, index):
        self._require_built()
        key = (rank, index)
        if key not in self.__references:
            self.__references[key] = self.expected(
                rank,
                index,
                self.cases[index % len(self.cases)],
                self.scale_alg,
                self.smooth,
                self.clamp,
                self.structured,
            )
        return self.__references[key]

    def compare_outputs(self, outputs, rank, index):
        self.check_outputs(outputs, self.get_reference(rank, index))

    @staticmethod
    def reference_inputs(inputs):
        return tuple(inputs[index] for index in FIXTURE_TO_REFERENCE)

    @staticmethod
    def owner_order(rank):
        return (rank,) + tuple(peer for peer in range(WORLD_SIZE) if peer != rank)

    def mx_quantize(self, value, scale_alg=1):
        if (
            value.device.type != "cpu"
            or value.dtype != torch.bfloat16
            or value.shape[-1] % MX_PAIR_ELEMENTS
        ):
            raise ValueError(
                "CPU MX oracle requires BF16 with paired 32-element groups"
            )
        if scale_alg not in (0, 1):
            raise ValueError("scale_alg must be 0 or 1")
        groups = value.float().reshape(*value.shape[:-1], -1, MX_GROUP_ELEMENTS)
        bits = value.view(torch.int16).int().bitwise_and(BF16_MAGNITUDE_MASK)
        maximum = bits.reshape(groups.shape).amax(-1)
        exponent = maximum >> BF16_MANTISSA_BITS
        scale = exponent - MX_FP8_EXPONENT_OFFSET
        if scale_alg == 1:
            scale += (maximum & BF16_MANTISSA_MASK) > MX_CEIL_MANTISSA_BOUNDARY
        special = exponent == SPECIAL_EXPONENT
        scale = torch.where(
            special, SPECIAL_EXPONENT, torch.where(maximum == 0, 0, scale.clamp_min(0))
        ).to(torch.uint8)
        inverse = torch.ldexp(
            torch.ones_like(scale, dtype=torch.float64), E8M0_BIAS - scale.int()
        ).float()
        inverse = torch.where(
            special | (maximum == 0) | ((scale == 0) & (scale_alg == 0)), 0.0, inverse
        )
        normalized = (groups * inverse[..., None]).bfloat16().float()
        limit = torch.finfo(torch.float8_e4m3fn).max
        normalized = torch.where(special[..., None], 0.0, normalized).clamp(
            -limit, limit
        )
        return (
            normalized.to(torch.float8_e4m3fn).view(torch.uint8).reshape(value.shape),
            scale.reshape(
                *value.shape[:-1], value.shape[-1] // MX_PAIR_ELEMENTS, SCALE_PAIR
            ),
        )

    def mx_dequantize(self, q, sf):
        groups = q.view(torch.float8_e4m3fn).float().reshape(-1, MX_GROUP_ELEMENTS)
        code = sf.reshape(-1).int()
        factor = torch.ldexp(
            torch.ones_like(code, dtype=torch.float64), code - E8M0_BIAS
        ).float()
        return (
            groups
            * torch.where(code == SPECIAL_EXPONENT, float("nan"), factor)[:, None]
        ).reshape(q.shape)

    def swiglu(self, gate_up, *, clamp=None, smooth=None):
        gate, up = gate_up.float().chunk(2, -1)
        if clamp is not None:
            gate, up = gate.clamp(max=clamp), up.clamp(-clamp, clamp)
        value = (gate / (1.0 + torch.exp(-gate)) * up).bfloat16()
        if smooth is not None:
            value = (value.float() * smooth.bfloat16().float()).bfloat16()
        return value

    def owner_partials(self, rows, ids, weights):
        parts = []
        for owner in range(WORLD_SIZE):
            partial = torch.zeros((ids.shape[0], rows.shape[-1]), dtype=torch.float32)
            for slot in range(TOP_K):
                contribution = rows[:, slot].float() * weights[:, slot, None]
                partial = partial + torch.where(
                    (ids[:, slot] // LOCAL_EXPERTS == owner)[:, None], contribution, 0.0
                )
            parts.append(partial.bfloat16())
        return torch.stack(parts)

    def combine_partials(self, parts, rank):
        result = torch.zeros_like(parts[0], dtype=torch.bfloat16)
        for owner in self.owner_order(rank):
            result = (result.float() + parts[owner].float()).bfloat16()
        return result

    @staticmethod
    def mx_decode_fp64(value, scales, *, fp4=False):
        if (
            value.device.type != "cpu"
            or scales.device.type != "cpu"
            or scales.dtype != torch.uint8
        ):
            raise ValueError(
                "FP64 reference requires CPU logical carriers and uint8 scales"
            )
        if fp4:
            table = torch.tensor(
                [
                    0.0,
                    0.5,
                    1.0,
                    1.5,
                    2.0,
                    3.0,
                    4.0,
                    6.0,
                    -0.0,
                    -0.5,
                    -1.0,
                    -1.5,
                    -2.0,
                    -3.0,
                    -4.0,
                    -6.0,
                ]
            )
            codes = torch.stack((value & 15, value >> 4), -1).long()
            decoded = table[codes].flatten(-2).double()
        else:
            decoded = value.view(torch.float8_e4m3fn).double()
        if scales.numel() * MX_GROUP_ELEMENTS != decoded.numel():
            raise ValueError("MX scale count mismatch")
        groups = decoded.reshape(*decoded.shape[:-1], -1, MX_GROUP_ELEMENTS)
        codes = scales.reshape(groups.shape[:-1]).int()
        powers = torch.ldexp(
            torch.ones_like(codes, dtype=torch.float64), codes - E8M0_BIAS
        )
        return (
            groups
            * torch.where(codes == SPECIAL_EXPONENT, float("nan"), powers)[..., None]
        ).reshape(decoded.shape)

    @staticmethod
    def validate_inputs(inputs):
        if len(inputs) != len(INPUT_LAYOUTS):
            raise ValueError("expected six inputs")
        ids, weights, x, xs, shared, ss = [value.detach().cpu() for value in inputs]
        if ids.dtype != torch.int32 or ids.ndim != 2 or ids.shape[1] != TOP_K:
            raise ValueError("invalid IDs shape/dtype")
        if bool(((ids < 0) | (ids >= EXPERT_COUNT)).any()) or bool(
            (ids.sort(-1).values.diff(dim=-1) == 0).any()
        ):
            raise ValueError("expert IDs must be distinct and in range")
        if (
            weights.dtype != torch.float32
            or weights.shape != ids.shape
            or not torch.isfinite(weights).all()
        ):
            raise ValueError("routing probabilities must be finite FP32 matching IDs")
        for value, scale, width in (
            (x, xs, ROUTED_HIDDEN),
            (shared, ss, SHARED_HIDDEN),
        ):
            if value.dtype != torch.float8_e4m3fn or value.shape != (len(ids), width):
                raise ValueError("invalid input shape/dtype")
            if scale.dtype != torch.uint8 or scale.shape != (
                len(ids),
                width // MX_PAIR_ELEMENTS,
                SCALE_PAIR,
            ):
                raise ValueError("invalid paired scale shape/dtype")
            if not torch.isfinite(value.float()).all() or bool(
                (scale == SPECIAL_EXPONENT).any()
            ):
                raise ValueError("nonfinite MX input")
            if bool(
                (
                    Golden.mx_decode_fp64(value, scale).abs()
                    > torch.finfo(torch.float32).max
                ).any()
            ):
                raise ValueError("decoded input overflows FP32")

    def fixture(self, rank, iteration, route):
        value = (
            1.0
            + rank / TOP_K
            + torch.arange(TOKEN_COUNT).float() / FP32_VECTOR_LANES
            + iteration / WORLD_SIZE
        ).to(torch.float8_e4m3fn)
        routed = (
            value.view(torch.uint8)[:, None]
            .expand(-1, ROUTED_HIDDEN)
            .contiguous()
            .view(torch.float8_e4m3fn)
        )
        shared = (
            value.view(torch.uint8)[:, None]
            .expand(-1, SHARED_HIDDEN)
            .contiguous()
            .view(torch.float8_e4m3fn)
        )
        token = (
            torch.arange(TOKEN_COUNT, dtype=torch.int32)[:, None] + rank * TOKEN_COUNT
        )
        slots = torch.arange(TOP_K, dtype=torch.int32)[None, :]
        route = ROUTES[iteration % 4] if route == "mixed" else route
        if route == "uniform":
            ids = (token * TOP_K + slots + iteration * ROUTE_ROTATION) % EXPERT_COUNT
        elif route in ("customer-uniform", "customer-group4"):
            key = token if route == "customer-uniform" else token // RANKS_PER_ISLAND
            ids = (slots // SCALE_PAIR) * LOCAL_EXPERTS + (
                key * SCALE_PAIR + slots % SCALE_PAIR
            ) % LOCAL_EXPERTS
        elif route == "concentrated":
            ids = (slots + iteration * LOCAL_EXPERTS).expand(
                TOKEN_COUNT, -1
            ) % EXPERT_COUNT
        elif route == "balanced-skew":
            ids = (
                (slots // SCALE_PAIR) * LOCAL_EXPERTS
                + (slots % SCALE_PAIR + iteration * SKEW_ROTATION) % LOCAL_EXPERTS
            ).expand(TOKEN_COUNT, -1)
        elif route == "random":
            rng = torch.Generator().manual_seed(
                RANDOM_SEED + rank * RANK_SEED_STRIDE + iteration
            )
            ids = (
                torch.rand((TOKEN_COUNT, EXPERT_COUNT), generator=rng)
                .argsort(-1)[:, :TOP_K]
                .int()
            )
        else:
            raise ValueError(f"unknown route {route}")
        if route == "random":
            weights = torch.rand((TOKEN_COUNT, TOP_K), generator=rng)
            weights /= weights.sum(-1, keepdim=True)
        else:
            weights = (
                ((slots.float() + 1.0) / (TOP_K * (TOP_K + 1) / 2))
                .expand(TOKEN_COUNT, -1)
                .contiguous()
            )
        routed_sf = torch.full(
            (TOKEN_COUNT, ROUTED_SCALES // SCALE_PAIR, SCALE_PAIR),
            INPUT_SCALE,
            dtype=torch.uint8,
        )
        shared_sf = torch.full(
            (TOKEN_COUNT, SHARED_SCALES // SCALE_PAIR, SCALE_PAIR),
            INPUT_SCALE,
            dtype=torch.uint8,
        )
        return ids.contiguous(), weights, routed, routed_sf, shared, shared_sf

    def smooth_values(self, expert_ids, width):
        return (
            1.003
            + (expert_ids.float() % RANKS_PER_ISLAND)[..., None] / WORLD_SIZE
            + (torch.arange(width) % WORLD_SIZE).float() / MX_GROUP_ELEMENTS
        )

    def weight_basis(self, k):
        return torch.tensor(WEIGHT_PATTERN).repeat(k // len(WEIGHT_PATTERN))

    def weight_sign(self, n):
        return (
            1.0
            - 2.0
            * (
                (
                    torch.arange(n) // SKEW_ROTATION
                    + torch.arange(n) // MX_GROUP_ELEMENTS
                )
                % 2
            ).float()
        )

    def structured_weight(self, n, k, experts=None):
        if experts is None:
            return (self.weight_sign(n)[:, None] * self.weight_basis(k)[None, :]).to(
                torch.float8_e4m3fn
            )
        codes = torch.tensor([1, 2, 3, 4, 5, 6, 7, 0], dtype=torch.uint8).repeat(
            k // len(WEIGHT_PATTERN)
        )
        raw = codes[None, :] + ((self.weight_sign(n) < 0).to(torch.uint8) * 8)[:, None]
        return (
            (raw[:, 0::2] | (raw[:, 1::2] << 4))[None]
            .expand(experts, -1, -1)
            .contiguous()
        )

    def expected(
        self,
        rank,
        iteration,
        route,
        scale_alg=0,
        smooth=False,
        clamp=10.0,
        structured=False,
    ):
        ids, probs, x, _, sx, _ = self.fixture(rank, iteration, route)
        if structured:
            dot = (x.float() * self.weight_basis(ROUTED_HIDDEN)).sum(
                -1
            ) * 2.0**WEIGHT_EXPONENT
            gu = (dot[:, None] * self.weight_sign(2 * INTERMEDIATE)).bfloat16()
        else:
            gate = (x.float() * 1.5).bfloat16()
            gu = torch.cat((gate, gate), -1)
        activation = self.swiglu(gu, clamp=clamp)[:, None, :].expand(-1, TOP_K, -1)
        if smooth:
            activation = (
                activation.float()
                * self.smooth_values(ids, INTERMEDIATE).bfloat16().float()
            ).bfloat16()
        q, sf = self.mx_quantize(activation, scale_alg)
        activation = self.mx_dequantize(q, sf)
        factor = torch.pow(2.0, (ids // LOCAL_EXPERTS + ids % RANKS_PER_ISLAND).float())
        dot = (
            (activation * self.weight_basis(INTERMEDIATE)).sum(-1)
            if structured
            else activation.sum(-1)
        )
        down = (dot * 2.0**WEIGHT_EXPONENT * factor).bfloat16()
        rows = (
            down[:, :, None] * self.weight_sign(ROUTED_HIDDEN)
            if structured
            else down[:, :, None].expand(-1, -1, ROUTED_HIDDEN)
        )
        routed = self.combine_partials(self.owner_partials(rows, ids, probs), rank)
        oq, osf = self.mx_quantize(routed, scale_alg)
        if structured:
            dot = (sx.float() * self.weight_basis(SHARED_HIDDEN)).sum(
                -1
            ) * 2.0**WEIGHT_EXPONENT
            sgu = (dot[:, None] * self.weight_sign(SHARED_HIDDEN)).bfloat16()
            sq, ss = self.mx_quantize(self.swiglu(sgu), scale_alg)
            dot = (self.mx_dequantize(sq, ss) * self.weight_basis(INTERMEDIATE)).sum(
                -1
            ) * 2.0**WEIGHT_EXPONENT
            shared = (dot[:, None] * self.weight_sign(SHARED_HIDDEN)).bfloat16()
        else:
            sg = (sx.float()[:, :INTERMEDIATE] * 3.0).bfloat16()
            sq, ss = self.mx_quantize(self.swiglu(torch.cat((sg, sg), -1)), scale_alg)
            shared = (
                self.mx_dequantize(sq, ss)[:, :1].expand(-1, SHARED_HIDDEN) * 1.5
            ).bfloat16()
        return shared, routed, oq, osf

    def check_equal(self, actual, wanted, label):
        actual = actual.detach().cpu()
        if actual.shape != wanted.shape or actual.dtype != wanted.dtype:
            raise AssertionError(f"{label}: shape/dtype mismatch")
        if actual.dtype == torch.bfloat16:
            if not torch.isfinite(actual).all() or not torch.isfinite(wanted).all():
                raise AssertionError(f"{label}: nonfinite result")
            torch.testing.assert_close(
                actual,
                wanted,
                rtol=0,
                atol=0,
                msg=lambda message: f"{label}: {message}",
            )
        elif not torch.equal(actual, wanted):
            raise AssertionError(
                f"{label}: byte mismatch count={int((actual != wanted).sum())}"
            )

    def check_outputs(self, actual, wanted):
        if len(actual) != 3 or len(wanted) != 4:
            raise AssertionError(
                "expected three outputs and a complete four-stage oracle"
            )
        if not torch.isfinite(wanted[1]).all():
            raise AssertionError("routed BF16 oracle is nonfinite")
        for name, got, want in zip(
            ("shared", "routed_q", "routed_sf"),
            actual,
            (wanted[0], wanted[2], wanted[3]),
        ):
            self.check_equal(got, want, name)
