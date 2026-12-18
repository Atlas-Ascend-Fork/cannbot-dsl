# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Resolve request-local cache pages at the point of a device cache read."""

from cannbotdsl import dtypes
from cannbotdsl.lang import const_expr
from cannbotdsl.lang.jit import jit
from cannbotdsl.ops.scalar import vec_store_bypass


class PhysicalIndexNormalizer:
    """Resolve raw prefixes and logical pages once, before the shared online stream."""

    @jit
    def run(
        self,
        source,
        lengths,
        table,
        target,
        tokens,
        width,
        page_size,
        length_stride,
        batch_stride,
        pool_pages,
        worker,
        workers,
    ):
        for item in range(worker, tokens * width, workers):
            token, column = item // width, item % width
            index = dtypes.int32(source[token, column])
            if const_expr(length_stride > 0):
                if column >= dtypes.int32(lengths[token // length_stride]):
                    index = dtypes.int32(-1)
            if const_expr(batch_stride > 0):
                if index >= table.shape[1] * page_size:
                    index = dtypes.int32(-1)
                if index >= 0:
                    page = dtypes.int32(
                        table[token // batch_stride, index // page_size]
                    )
                    if page >= 0 and page < pool_pages:
                        index = page * page_size + index % page_size
                    else:
                        index = dtypes.int32(-1)
            vec_store_bypass(target.ptr((token, column)), index)
