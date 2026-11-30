# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import torch
import torch_npu  # noqa: F401  # 向 PyTorch 注册 Ascend NPU 后端
import torchair  # noqa: F401  # 注册 npugraph_ex 图编译后端

from cannbotdsl import Buffer, MemLoc, host, kernel, make_layout, mem_copy, vf
from cannbotdsl.ops.reg import update_mask, vadd, vload, vstore


@kernel
def _reg_add_kernel(src0, src1, dst):
    # 分配三块 UB 缓冲区，并取得用于访问它们的 Tensor
    src0_ub = Buffer(MemLoc.UB, src0.dtype, make_layout((64,)))
    src1_ub = Buffer(MemLoc.UB, src1.dtype, make_layout((64,)))
    dst_ub = Buffer(MemLoc.UB, dst.dtype, make_layout((64,)))

    # 将两个输入从 GM 搬入 UB
    mem_copy(src0_ub, src0)
    mem_copy(src1_ub, src1)

    with vf(mode="simd"):
        # 让全部 64 个 float32 元素参与计算；float32 的位宽为 32 bit
        mask, _ = update_mask(64, elem_bits=32)
        # 从两个 UB 缓冲区的起始位置加载数据，逐元素相加
        result = vadd(vload(src0_ub), vload(src1_ub), mask=mask)
        # 从输出缓冲区的第 0 个元素开始，写入相加结果
        vstore(dst_ub, 0, result, mask)

    # 将计算结果从 UB 搬回 GM
    mem_copy(dst, dst_ub)


@host
def run(src0, src1, dst):
    _reg_add_kernel[1](src0, src1, dst)


def add(src0, src1):
    dst = torch.empty_like(src0)
    run(src0, src1, dst)
    return dst


@torch.library.custom_op("guide_ops::add", mutates_args=(), device_types="npu")
def add_npu(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return add(x, y)


@add_npu.register_fake
def add_fake(x, y):
    return torch.empty_like(x)


def model(x, y):
    return torch.ops.guide_ops.add(x, y)


def main():
    compiled_model = torch.compile(model, backend="npugraph_ex", fullgraph=True)
    x = torch.arange(64, dtype=torch.float32, device="npu")
    y = torch.ones_like(x)
    result = compiled_model(x, y)
    torch.testing.assert_close(result.cpu(), (x + y).cpu())


if __name__ == "__main__":
    main()
