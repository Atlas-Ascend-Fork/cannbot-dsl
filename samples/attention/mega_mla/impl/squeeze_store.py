# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Bridge the squeeze-store APIs in Recipes' DSL 0.8.3 and Native DSL 0.8.5."""

from cannbotdsl.ops import reg


if hasattr(reg, "vstore_unalign_begin"):
    # 0.8.3 forms a squeezed register before updating the store cursor.
    squeeze_begin = reg.vstore_unalign_begin

    def squeeze_store(tensor, offset, value, cursor, *, mask):
        squeezed = reg.vsqueeze_and_storeunalign_init(value, mask=mask)
        reg.vsqueeze_and_storeunalign(tensor, offset, squeezed, cursor)
else:
    squeeze_begin = reg.vsqueeze_and_storeunalign_init
    squeeze_store = reg.vsqueeze_and_storeunalign
