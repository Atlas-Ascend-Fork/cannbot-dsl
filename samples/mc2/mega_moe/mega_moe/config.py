# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


"""Numerical configuration for the HY4 MegaMoE operator."""

from dataclasses import dataclass
import math
import struct

from .tensor_contract import (
    LOCAL_EXPERTS,
    ROUTE_CAPACITY,
    ROUTED_HIDDEN,
    TOKEN_COUNT,
    TOP_K,
)


@dataclass(frozen=True)
class MegaMoEConfig:
    """Only numerical parameters vary; shapes and scheduling are fixed."""

    num_tokens: int = TOKEN_COUNT
    top_k: int = TOP_K
    scale_alg: int = 0
    clamp: float = 10.0

    def __post_init__(self):
        for name, expected in (("num_tokens", TOKEN_COUNT), ("top_k", TOP_K)):
            if type(getattr(self, name)) is not int or getattr(self, name) != expected:
                raise ValueError(
                    f"{name} must be {expected} for the fixed configuration"
                )
        if type(self.scale_alg) is not int or self.scale_alg not in (0, 1):
            raise ValueError("scale_alg must be 0 or 1")
        try:
            clamp = struct.unpack("f", struct.pack("f", self.clamp))[0]
        except (OverflowError, TypeError, struct.error) as error:
            raise ValueError("clamp must be finite and positive in FP32") from error
        if isinstance(self.clamp, bool) or not math.isfinite(clamp) or clamp <= 0:
            raise ValueError("clamp must be finite and positive in FP32")
        object.__setattr__(self, "clamp", clamp)

    @property
    def capacity(self):
        return ROUTE_CAPACITY

    @property
    def local_experts(self):
        return LOCAL_EXPERTS


@dataclass(frozen=True)
class QuantConfig:
    hidden_size: int = ROUTED_HIDDEN
    scale_alg: int = 0
