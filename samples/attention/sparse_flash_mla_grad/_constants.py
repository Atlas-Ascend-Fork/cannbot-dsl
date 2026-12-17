# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Host 绑定与设备 kernel 共用的分块参数及 metadata 布局。"""

D = 512
QUERY_TILE = 64
KV_TILE = 64
MASK_CAUSAL = 3
MASK_BAND = 4
METADATA_FIELDS = 7
METADATA_CORE_MAX_NUM = 36
METADATA_GROUP_STRIDE = METADATA_CORE_MAX_NUM * METADATA_FIELDS
METADATA_ELEMENTS = 1024
