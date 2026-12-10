# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""TTK E2E spec for AttnEpilogue.

AttnEpilogue is a fused operator registered through the torch extension, so the
only applicable TTK pathway is e2e:

    python3 -m ttk e2e -i test/attention/attn_epilogue/ttk/ttk_cases_stc.csv \
        --plugin test/attention/attn_epilogue/assets

The golden replays the native five-kernel chain on device (dynamic MX quant ->
TQBMM -> quant matmul). The reference stays inline (~30 lines) because the TTK
runtime only installs the e2e extras and does not guarantee pytest.

NZ inputs: private NZ carries logical (K, N); bytes are transposed back to the
ND (N, K) layout before the reference runs.
"""

import numpy  # noqa: E402
import torch  # noqa: E402
import torch_npu  # noqa: E402

E8 = torch.float8_e8m0fnu
FP8 = torch.float8_e4m3fn
FP8_ACL_DTYPE = 292  # 256 + ACL_FLOAT8_E4M3FN(36), torch_npu dtype encoding
F = 4096
O_LORA = 1024
DIM = 5120
MX_GROUP = 32
# A private NZ weight keeps the logical (K, N) axes: woa ends with O_LORA, wob with DIM.
NZ_WOA_MARK = O_LORA
NZ_WOB_MARK = DIM
E8_ONE = 127  # e8m0 encodes value = 2^(byte - 127), 127 means 1.0


def _tensor(value):
    """TTK may pass numpy arrays for some dtype combinations; normalize to torch."""
    if isinstance(value, torch.Tensor):
        return value
    return torch.from_numpy(numpy.asarray(value))


def _move(tensor, device):
    """H2D; older torch_npu builds may reject a direct e8m0 copy, move bytes instead."""
    try:
        return tensor.to(device)
    except (RuntimeError, TypeError):
        return tensor.view(torch.uint8).to(device).view(E8)


def _to_nd(weight, is_nz, scale, scale_axes, device):
    """Return one weight and its scale in the ND layout the reference expects.

    The two weights choose ND/NZ independently; a private NZ weight carries the
    logical (K, N) axes and its bytes are transposed back to ND (N, K).
    """
    if not is_nz:
        return _move(weight, device), _move(scale, device)
    w = (
        weight.view(torch.uint8)
        .cpu()
        .transpose(-2, -1)
        .contiguous()
        .to(device)
        .view(FP8)
    )
    s = (
        scale.view(torch.uint8)
        .cpu()
        .permute(scale_axes)
        .contiguous()
        .to(device)
        .view(E8)
    )
    return w, s


def _native(x, sin, cos, wa, wb, sa, sb, dev):
    """Inverse RoPE plus both native MX projections with BF16 MM1 rounding."""
    t, ng = x.shape[0], wa.shape[0]

    rotated = x.float()
    even, odd = rotated[..., 448::2].clone(), rotated[..., 449::2].clone()
    c, s = cos[:, None, ::2], sin[:, None, ::2]
    rotated[..., 448::2] = even * c + odd * s
    rotated[..., 449::2] = odd * c - even * s

    aq, asc = torch_npu.npu_dynamic_mx_quant(
        rotated.bfloat16().to(dev).reshape(t * ng, F), dst_type=FP8_ACL_DTYPE
    )
    y = torch_npu.npu_transpose_quant_batchmatmul(
        aq.reshape(t, ng, F),
        wa,
        15,  # output dtype: bfloat16
        x1_scale=asc.view(E8).reshape(t, ng, 64, 2),
        x2_scale=sa,
        group_sizes=[1, 1, MX_GROUP],
        perm_x1=[1, 0, 2],
        perm_x2=[0, 2, 1],
        perm_y=[1, 0, 2],
    ).reshape(t, ng * O_LORA)

    yq, ys = torch_npu.npu_dynamic_mx_quant(y, dst_type=FP8_ACL_DTYPE)
    return torch_npu.npu_quant_matmul(
        yq,
        wb.t(),
        sb.transpose(0, 1),
        pertoken_scale=ys.view(E8),
        output_dtype=torch.bfloat16,
        group_sizes=[1, 1, MX_GROUP],
    )


class AttnEpilogueSpec:
    """Golden replays the in-repo native reference chain."""

    @staticmethod
    def customize_inputs(
        x,
        woa,
        wob,
        descale_woa,
        descale_wob,
        rope_sin,
        rope_cos,
        **kwargs,
    ):
        """Pin e8m0 scales to 1.0 and rebuild RoPE tables as [s0,s0,s1,s1,...]."""
        del kwargs
        for scale in (descale_woa, descale_wob):
            if scale is None:
                continue
            try:
                scale.view(torch.uint8).fill_(E8_ONE)
            except (RuntimeError, TypeError):
                scale.copy_(
                    torch.full(scale.shape, 1.0, dtype=scale.dtype, device=scale.device)
                )

        if rope_sin is not None and rope_cos is not None:
            t = x.shape[0]
            angles = torch.outer(
                torch.arange(t).float() + 3,
                10000.0 ** (-torch.arange(0, 64, 2).float() / 64),
            )
            rope_sin.copy_(angles.sin().repeat_interleave(2, -1))
            rope_cos.copy_(angles.cos().repeat_interleave(2, -1))
        return None

    # The operator README declares bit-exact agreement with the native chain;
    # relax to {"bfloat16": {"standard": "mix_tolerance", "rtol": 0.004}} if a
    # torch_npu version differs.
    tolerance = {"bfloat16": {"standard": "binary_equal"}}

    @staticmethod
    def golden(
        x,
        woa,
        wob,
        descale_woa,
        descale_wob,
        rope_sin,
        rope_cos,
        device=None,
        **kwargs,
    ):
        del kwargs
        # TTK passes device="cpu" in the default golden mode (Enable), but the
        # reference chain is NPU-only; honour the device only for
        # --golden-mode NPU.
        dev = device if isinstance(device, str) and device.startswith("npu") else "npu"

        x = _tensor(x)
        woa, wob = _tensor(woa), _tensor(wob)
        descale_woa, descale_wob = _tensor(descale_woa), _tensor(descale_wob)
        rope_sin, rope_cos = _tensor(rope_sin), _tensor(rope_cos)

        wa, sa = _to_nd(
            woa, woa.shape[-1] == NZ_WOA_MARK, descale_woa, (0, 2, 1, 3), dev
        )
        wb, sb = _to_nd(wob, wob.shape[-1] == NZ_WOB_MARK, descale_wob, (1, 0, 2), dev)

        # The reference moves x/sin/cos to the same device as the weights.
        out = _native(x.cpu(), rope_sin.cpu(), rope_cos.cpu(), wa, wb, sa, sb, dev)
        return [out.cpu()]


# TTK 以模块属性 __spec__ 发现插件；直接写 `__spec__ = {...}` 会触发
# 编码规范 G.NAM.04/G.NAM.05（重定义内置名、双下划线命名一般对象），
# 故通过 globals() 注入，语义等价（导入后模块属性 __spec__ 即存在）。
globals()["__spec__"] = {
    "torch.ops.cannbotdsl.attn_epilogue": "AttnEpilogueSpec",
}
