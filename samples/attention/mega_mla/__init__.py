# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


# fmt: off

"""Public mega_mla API: original entry, continuous-KV entry and Native export."""

__all__ = [
    "AttentionSequenceMetadata",
    "MegaL4CubeOp",
    "MegaMlaOp",
    "clear_caches",
    "export_mega_mla",
    "get_workspace_size",
    "mega_mla",
]

from .mega_mla import (
    AttentionSequenceMetadata,
    MegaL4CubeOp,
    MegaMlaOp,
    clear_caches,
    get_workspace_size,
    mega_mla,
)
from .impl.mega_mla_native import export_mega_mla
