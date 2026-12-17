# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# fmt: off

import math

import pytest
import torch

from sparse_flash_mla_grad import sparse_flash_mla_grad, sparse_flash_mla_grad_metadata


def _prefix(lengths):
    return torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], dtype=torch.int32)


def _valid_indices(row, count, capacity):
    """稀疏行只使用首个补位或越界索引之前的连续前缀。"""
    indices = []
    for index in row[:max(0, count)].tolist():
        if not 0 <= index < capacity:
            break
        indices.append(index)
    return indices


def _forward_backward(case, dtype):
    """用 FP32 参考实现计算前向输出、LSE、各路反向梯度及稀疏 L1Norm。"""
    q = case["q"]
    dout = case["dout"]
    ori_kv = case["ori_kv"]
    cmp_kv = case.get("cmp_kv")
    layout = case.get("layout", "BSND")
    n1 = q.shape[-2]
    token_count = q.shape[0] if layout == "TND" else q.shape[0] * q.shape[1]
    q_flat = q.reshape(token_count, n1, -1).float()
    dout_flat = dout.reshape(token_count, n1, -1).float()
    ori_flat = ori_kv.reshape(-1, 512).float() if ori_kv is not None else None
    cmp_flat = cmp_kv.reshape(-1, 512).float() if cmp_kv is not None else None
    if layout == "TND":
        cu_q = case["cu_seqlens_q"]
        cu_ori = case.get("cu_seqlens_ori_kv")
        cu_cmp = case.get("cu_seqlens_cmp_kv")
        batch_count = len(cu_q) - 1
        q_lengths = (cu_q[1:] - cu_q[:-1]).tolist()
        ori_lengths = (cu_ori[1:] - cu_ori[:-1]).tolist() if cu_ori is not None else [0] * batch_count
        cmp_lengths = (cu_cmp[1:] - cu_cmp[:-1]).tolist() if cu_cmp is not None else [0] * batch_count
    else:
        batch_count = q.shape[0]
        cu_q = _prefix([q.shape[1]] * batch_count)
        cu_ori = _prefix([ori_kv.shape[1]] * batch_count) if ori_kv is not None else None
        cu_cmp = _prefix([cmp_kv.shape[1]] * batch_count) if cmp_kv is not None else None
        q_lengths = [q.shape[1]] * batch_count
        ori_lengths = [ori_kv.shape[1]] * batch_count if ori_kv is not None else [0] * batch_count
        cmp_lengths = [cmp_kv.shape[1]] * batch_count if cmp_kv is not None else [0] * batch_count
    used_q = case.get("seqused_q", torch.tensor(q_lengths, dtype=torch.int32)).tolist()
    used_ori = case.get("seqused_ori_kv", torch.tensor(ori_lengths, dtype=torch.int32)).tolist()
    used_cmp = case.get("seqused_cmp_kv", torch.tensor(cmp_lengths, dtype=torch.int32)).tolist()
    ori_idx = case.get("ori_sparse_indices")
    cmp_idx = case.get("cmp_sparse_indices")
    ori_idx = ori_idx.reshape(token_count, -1) if ori_idx is not None else None
    cmp_idx = cmp_idx.reshape(token_count, -1) if cmp_idx is not None else None
    ori_topk = case.get("ori_topk_length")
    cmp_topk = case.get("cmp_topk_length")
    ori_topk = ori_topk.reshape(token_count) if ori_topk is not None else None
    cmp_topk = cmp_topk.reshape(token_count) if cmp_topk is not None else None
    sinks = case.get("sinks")
    ratio = case.get("cmp_ratio", 1)
    scale = case.get("softmax_scale", 1 / math.sqrt(512))
    residual = case.get("cmp_residual_kv", torch.zeros(batch_count, dtype=torch.int32))
    out = torch.zeros_like(q_flat)
    lse = torch.zeros((token_count, n1), dtype=torch.float32)
    dq = torch.zeros_like(q_flat)
    dori = torch.zeros_like(ori_flat) if ori_flat is not None else None
    dcmp = torch.zeros_like(cmp_flat) if cmp_flat is not None else None
    dsinks = torch.zeros((n1,), dtype=torch.float32) if sinks is not None else None
    ori_l1 = torch.zeros(ori_idx.shape, dtype=torch.float32) if ori_idx is not None else None
    cmp_l1 = torch.zeros(cmp_idx.shape, dtype=torch.float32) if cmp_idx is not None else None

    for batch in range(batch_count):
        for s1 in range(used_q[batch]):
            token = int(cu_q[batch]) + s1
            ori_start = 0
            ori_end = used_ori[batch]
            if case.get("ori_mask_mode", 0) == 3:
                ori_end = min(ori_end, max(0, ori_end - used_q[batch] + s1 + 1))
            elif case.get("ori_mask_mode", 0) == 4:
                left = case.get("ori_win_left", -1)
                right = case.get("ori_win_right", -1)
                if left != -1:
                    ori_start = max(0, s1 + ori_end - used_q[batch] - left)
                if right != -1:
                    ori_end = min(ori_end, s1 + ori_end - used_q[batch] + right + 1)
                ori_end = max(ori_start, ori_end)
            cmp_end = used_cmp[batch]
            if case.get("cmp_mask_mode", 0) == 3:
                restored = cmp_end * ratio + (int(residual[batch]) if ratio != 1 else 0)
                cmp_end = min(cmp_end, max(0, (restored - used_q[batch] + s1 + 1) // ratio))

            selected = []
            destinations = []
            if ori_flat is not None:
                if ori_idx is not None:
                    count = min(ori_idx.shape[1], max(0, ori_end - ori_start))
                    if ori_topk is not None:
                        count = min(count, int(ori_topk[token]))
                    indices = _valid_indices(ori_idx[token], count, used_ori[batch])
                    if indices:
                        base = int(cu_ori[batch])
                        selected.append(ori_flat[base + torch.tensor(indices, dtype=torch.long)])
                        destinations.append(("ori", indices))
                elif ori_end > ori_start:
                    indices = list(range(ori_start, ori_end))
                    selected.append(ori_flat[int(cu_ori[batch]) + torch.tensor(indices, dtype=torch.long)])
                    destinations.append(("ori", indices))
            if cmp_flat is not None:
                if cmp_idx is not None:
                    count = min(cmp_idx.shape[1], cmp_end)
                    if cmp_topk is not None:
                        count = min(count, int(cmp_topk[token]))
                    indices = _valid_indices(cmp_idx[token], count, used_cmp[batch])
                    if indices:
                        base = int(cu_cmp[batch])
                        selected.append(cmp_flat[base + torch.tensor(indices, dtype=torch.long)])
                        destinations.append(("cmp", indices))
                elif cmp_end > 0:
                    indices = list(range(cmp_end))
                    selected.append(cmp_flat[int(cu_cmp[batch]) + torch.tensor(indices, dtype=torch.long)])
                    destinations.append(("cmp", indices))
            if not selected:
                if sinks is not None:
                    lse[token] = sinks
                continue
            kv = torch.cat(selected, dim=0)
            lengths = [tensor.shape[0] for tensor in selected]
            scores = q_flat[token] @ kv.T * scale
            if sinks is None:
                lse[token] = torch.logsumexp(scores, dim=-1)
            else:
                lse[token] = torch.logsumexp(torch.cat((scores, sinks[:, None]), dim=-1), dim=-1)
            p = torch.exp(scores - lse[token, :, None])
            out[token] = (p.to(dtype).float() @ kv).to(dtype)
            dp = dout_flat[token] @ kv.T
            delta = (dout_flat[token] * out[token]).sum(-1)
            ds = p * (dp - delta[:, None])
            p16 = p.to(dtype).float()
            ds16 = ds.to(dtype).float()
            dq[token] = ds16 @ kv * scale
            dkv = ds16.T @ q_flat[token] * scale + p16.T @ dout_flat[token]
            if sinks is not None:
                dsinks -= (p * dp).sum(-1) * torch.exp(sinks - lse[token])
            offset = 0
            for (kind, indices), length in zip(destinations, lengths):
                part = dkv[offset:offset + length]
                target = dori if kind == "ori" else dcmp
                base = int(cu_ori[batch]) if kind == "ori" else int(cu_cmp[batch])
                target.index_add_(0, torch.tensor(indices, dtype=torch.long) + base, part)
                probabilities = p[:, offset:offset + length]
                if kind == "ori" and ori_l1 is not None:
                    ori_l1[token, :length] += probabilities.sum(0) / n1
                if kind == "cmp" and cmp_l1 is not None:
                    cmp_l1[token, :length] += probabilities.sum(0) / n1
                offset += length

    def restore(tensor):
        if layout == "TND":
            return tensor
        return tensor.reshape(q.shape)

    dq = restore(dq.to(dtype))
    dori = dori.to(dtype).reshape(ori_kv.shape) if dori is not None else None
    dcmp = dcmp.to(dtype).reshape(cmp_kv.shape) if dcmp is not None else None
    out = restore(out).to(dtype)
    if layout == "BSND":
        lse = lse.reshape(q.shape[0], q.shape[1], 1, n1).permute(0, 2, 1, 3).contiguous()
    else:
        lse = lse.unsqueeze(0)
    if ori_l1 is not None:
        ori_l1 = ori_l1.reshape(case["ori_sparse_indices"].shape)
    if cmp_l1 is not None:
        cmp_l1 = cmp_l1.reshape(case["cmp_sparse_indices"].shape)
    return out, lse, (dq, dori, dcmp, dsinks, ori_l1, cmp_l1)


def _make_metadata(case):
    """从测试输入提取布局和序列信息，独立启动 AICPU 调度算子。"""
    q = case["q"]
    ori_kv = case.get("ori_kv")
    cmp_kv = case.get("cmp_kv")
    ori_indices = case.get("ori_sparse_indices")
    cmp_indices = case.get("cmp_sparse_indices")
    layout = case.get("layout", "BSND")
    names = ("cu_seqlens_q", "cu_seqlens_ori_kv", "cu_seqlens_cmp_kv", "seqused_q", "seqused_ori_kv",
             "seqused_cmp_kv", "cmp_residual_kv", "ori_topk_length", "cmp_topk_length")
    tensors = {name: case[name].npu() if case.get(name) is not None else None for name in names}
    return sparse_flash_mla_grad_metadata(
        **tensors,
        num_heads_q=q.shape[-2],
        num_heads_kv=1,
        head_dim=512,
        batch_size=q.shape[0] if layout == "BSND" else case["cu_seqlens_q"].numel() - 1,
        max_seqlen_q=q.shape[1] if layout == "BSND" else 0,
        max_seqlen_ori_kv=ori_kv.shape[1] if layout == "BSND" and ori_kv is not None else 0,
        max_seqlen_cmp_kv=cmp_kv.shape[1] if layout == "BSND" and cmp_kv is not None else 0,
        ori_topk=0 if ori_indices is None else ori_indices.shape[-1],
        cmp_topk=0 if cmp_indices is None else cmp_indices.shape[-1],
        cmp_ratio=case.get("cmp_ratio", 1),
        ori_mask_mode=case.get("ori_mask_mode", 0),
        cmp_mask_mode=case.get("cmp_mask_mode", 0),
        ori_win_left=case.get("ori_win_left", -1),
        ori_win_right=case.get("ori_win_right", -1),
        layout_q=layout,
        layout_kv=layout,
        has_ori_kv=ori_kv is not None,
        has_cmp_kv=cmp_kv is not None)


def _assert_precision(name, actual, expected):
    """分输出检查相对 L2 和峰值误差。dQ 按 token 和 64 个 head 分组，防止局部漏算。"""
    assert actual.shape == expected.shape and actual.dtype == expected.dtype, name
    assert torch.isfinite(actual).all(), name
    if not actual.numel():
        return
    # 相对 L2 上限、相对峰值上限和接近零时的绝对误差底限。
    if name in ("ori_l1", "cmp_l1"):
        l2, peak, floor = 1e-5, 2e-5, 2e-7
        assert torch.count_nonzero(actual[expected == 0]) == 0, name
    elif name == "dsinks":
        l2, peak, floor = 1e-4, 5e-4, 1e-7
    elif expected.dtype == torch.bfloat16:
        l2, peak, floor = 0.01, 0.02, 1e-7
    else:
        l2, peak, floor = 0.003, 0.005, 1e-7
    groups = zip(actual.split(64, dim=-2), expected.split(64, dim=-2)) if name == "dq" else [(actual, expected)]
    for group, (got, ref) in enumerate(groups):
        rows = math.prod(ref.shape[:-2]) if name == "dq" else 1
        got, ref = got.float().reshape(rows, -1), ref.float().reshape(rows, -1)
        diff = got - ref
        norm = ref.norm(dim=1)
        assert torch.all((got.norm(dim=1) == 0) == (norm == 0)), (name, group, "zero row")
        assert torch.all(diff.norm(dim=1) <= l2 * norm + floor), (name, group, "L2", diff.norm(dim=1), norm)
        assert torch.all(diff.abs().amax(1) <= peak * ref.abs().amax(1) + floor), (name, group, "peak")


def _check_outputs(actual, expected, device):
    for index, name in enumerate(("dq", "dori", "dcmp", "dsinks", "ori_l1", "cmp_l1")):
        if expected[index] is None:
            assert actual[index] is None
            continue
        assert actual[index].device == device
        _assert_precision(name, actual[index].cpu(), expected[index])


def _prepare_case(case, dtype, metadata=None):
    """准备参考结果和设备输入，便于复用同一份调度表和输入张量。"""
    out, lse, expected = _forward_backward(case, dtype)
    kwargs = {key: value for key, value in case.items() if key not in ("q", "dout", "layout", "softmax_scale")}
    options = {
        "softmax_scale": case.get("softmax_scale", 1 / math.sqrt(512)),
        "layout_q": case.get("layout", "BSND"),
        "layout_kv": case.get("layout", "BSND"),
        **{key: value.npu() if torch.is_tensor(value) else value for key, value in kwargs.items()}}
    options["metadata"] = _make_metadata(case) if metadata is None else metadata
    args = (case["q"].npu(), case["dout"].npu(), out.npu(), lse.npu())
    return args, options, expected


def _run_case(case, dtype=torch.bfloat16, use_torch_compile=False, repeat=False, metadata=None):
    """检查六个公开输出的可选性、类型和精度，可选图模式或复用同一份调度表。"""
    args, options, expected = _prepare_case(case, dtype, metadata)
    runner = (torch.compile(sparse_flash_mla_grad, fullgraph=True, backend="eager") if use_torch_compile
              else sparse_flash_mla_grad)
    for _ in range(2 if repeat else 1):
        actual = runner(*args, **options)
        torch.npu.synchronize()
        _check_outputs(actual, expected, options["metadata"].device)


def _base_case(s1=2, s2=65, n1=64):
    torch.manual_seed(7)
    q = (torch.randn(1, s1, n1, 512) * 0.1).to(torch.bfloat16)
    dout = (torch.randn_like(q) * 0.1).to(torch.bfloat16)
    return {
        "q": q,
        "dout": dout,
        "ori_kv": (torch.randn(1, s2, 1, 512) * 0.1).to(torch.bfloat16),
        "sinks": torch.linspace(-0.2, 0.2, n1),
        "ori_mask_mode": 0}


@pytest.mark.parametrize("missing", ["all", "token", "heads"])
def test_precision_detects_missing_gradients(missing):
    """覆盖曾经能通过逐元素绝对容差的整路、整行和整组漏算。"""
    _, _, expected = _forward_backward(_base_case(2, 128, 128), torch.bfloat16)
    dq = expected[0].clone()
    if missing == "all":
        dq.zero_()
    elif missing == "token":
        dq[:, 1].zero_()
    else:
        dq[:, :, 64:].zero_()
    with pytest.raises(AssertionError, match="dq"):
        _assert_precision("dq", dq, expected[0])


def test_swa_bsnd():
    _run_case(_base_case())


def test_torch_interface():
    _run_case(_base_case(), use_torch_compile=True)


def test_cfa_bsnd():
    case = _base_case(s1=3, s2=16)
    case.update(
        cmp_kv=(torch.randn(1, 4, 1, 512) * 0.1).to(torch.bfloat16),
        cmp_ratio=4,
        cmp_residual_kv=torch.tensor([0], dtype=torch.int32),
        ori_mask_mode=4,
        ori_win_left=127,
        ori_win_right=0,
        cmp_mask_mode=3)
    _run_case(case)


def test_scfa_bsnd():
    case = _base_case(s1=3, s2=16)
    indices = torch.full((1, 3, 1, 5), -1, dtype=torch.int32)
    lengths = torch.tensor([[1, 2, 3]], dtype=torch.int32)
    for s1 in range(3):
        count = min(4, s1 + 1, 5)
        indices[0, s1, 0, :count] = torch.arange(count, dtype=torch.int32)
    case.update(
        cmp_kv=(torch.randn(1, 4, 1, 512) * 0.1).to(torch.bfloat16),
        cmp_sparse_indices=indices,
        cmp_topk_length=lengths.reshape(1, 3, 1),
        cmp_ratio=4,
        cmp_residual_kv=torch.tensor([0], dtype=torch.int32),
        ori_mask_mode=4,
        ori_win_left=127,
        ori_win_right=0,
        cmp_mask_mode=3)
    _run_case(case)


def test_ori_sparse_bsnd():
    case = _base_case(s1=2, s2=8)
    case.update(
        ori_sparse_indices=torch.tensor([[[[0, 2, 4, 6, -1]], [[1, 3, 5, 7, -1]]]], dtype=torch.int32),
        ori_topk_length=torch.tensor([[[4], [4]]], dtype=torch.int32))
    _run_case(case)


@pytest.mark.parametrize(("n1", "with_cmp"), [(32, False), (96, True)])
def test_sparse_l1norm_padded_heads(n1, with_cmp):
    case = _base_case(s1=1, s2=2, n1=n1)
    case["q"].zero_()
    case.pop("sinks")
    indices = torch.tensor([[[[0, 1]]]], dtype=torch.int32)
    lengths = torch.tensor([[[2]]], dtype=torch.int32)
    case.update(ori_sparse_indices=indices, ori_topk_length=lengths)
    if with_cmp:
        case.update(cmp_kv=case["ori_kv"].clone(), cmp_sparse_indices=indices, cmp_topk_length=lengths)
    _run_case(case)


def test_reuse_metadata_on_limited_stream():
    case = _base_case(s1=1, s2=2, n1=64)
    case.update(ori_sparse_indices=torch.tensor([[[[0, 1]]]], dtype=torch.int32),
                ori_topk_length=torch.tensor([[[2]]], dtype=torch.int32))
    metadata = _make_metadata(case)
    props = torch.npu.get_device_properties(torch.npu.current_device())
    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    torch.npu.set_stream_limit(stream, cube_num=max(1, props.cube_core_num // 2),
                               vector_num=max(2, props.vector_core_num // 2))
    try:
        with torch.npu.stream(stream):
            _run_case(case, metadata=metadata)
    finally:
        torch.npu.reset_stream_limit(stream)


def test_split_heads_bsnd():
    _run_case(_base_case(s1=1, s2=64, n1=128))


def test_split_heads_sparse_bsnd():
    case = _base_case(s1=2, s2=8, n1=128)
    case.update(
        ori_sparse_indices=torch.tensor([[[[0, 2, 4, 6, -1]], [[1, 3, 5, 7, -1]]]], dtype=torch.int32),
        ori_topk_length=torch.tensor([[[4], [4]]], dtype=torch.int32))
    _run_case(case)


def test_tnd_variable_lengths():
    torch.manual_seed(11)
    n1 = 64
    q = (torch.randn(3, n1, 512) * 0.1).to(torch.bfloat16)
    case = {
        "layout": "TND",
        "q": q,
        "dout": (torch.randn_like(q) * 0.1).to(torch.bfloat16),
        "ori_kv": (torch.randn(9, 1, 512) * 0.1).to(torch.bfloat16),
        "cu_seqlens_q": torch.tensor([0, 2, 3], dtype=torch.int32),
        "cu_seqlens_ori_kv": torch.tensor([0, 5, 9], dtype=torch.int32),
        "seqused_q": torch.tensor([1, 1], dtype=torch.int32),
        "seqused_ori_kv": torch.tensor([4, 3], dtype=torch.int32),
        "sinks": torch.zeros(n1),
        "ori_mask_mode": 0}
    _run_case(case)


def test_ori_cmp_sparse_bsnd():
    case = _base_case(s1=2, s2=8)
    case.update(
        ori_sparse_indices=torch.tensor([[[[0, 2, 4, 6, -1]], [[1, 3, 5, 7, -1]]]], dtype=torch.int32),
        ori_topk_length=torch.tensor([[[4], [4]]], dtype=torch.int32),
        cmp_kv=(torch.randn(1, 4, 1, 512) * 0.1).to(torch.bfloat16),
        cmp_sparse_indices=torch.tensor([[[[0, 1, 2]], [[1, 2, 3]]]], dtype=torch.int32),
        cmp_topk_length=torch.tensor([[[3], [3]]], dtype=torch.int32))
    _run_case(case)


def test_ori_sparse_cmp_dense_bsnd():
    case = _base_case(s1=2, s2=8)
    case.update(
        ori_sparse_indices=torch.tensor([[[[0, 2, 4, 6, -1]], [[1, 3, 5, 7, -1]]]], dtype=torch.int32),
        ori_topk_length=torch.tensor([[[4], [4]]], dtype=torch.int32),
        cmp_kv=(torch.randn(1, 4, 1, 512) * 0.1).to(torch.bfloat16))
    _run_case(case)


def test_fp16_without_sinks():
    case = _base_case(s1=2, s2=64)
    case.pop("sinks")
    for name in ("q", "dout", "ori_kv"):
        case[name] = case[name].to(torch.float16)
    _run_case(case, dtype=torch.float16)


def test_metadata_reuse():
    _run_case(_base_case(), repeat=True)


def test_metadata_required():
    case = _base_case(s1=1, s2=1)
    q = case["q"].npu()
    lse = torch.zeros((1, q.shape[-2]), dtype=torch.float32).npu()
    with pytest.raises(ValueError, match="metadata must be"):
        sparse_flash_mla_grad(q, case["dout"].npu(), q, lse, ori_kv=case["ori_kv"].npu())


@pytest.mark.parametrize("name", ["ori", "cmp"])
@pytest.mark.parametrize("offsets", [None, [0, 2]])
def test_tnd_requires_matching_kv_prefix(name, offsets):
    q = torch.empty((2, 64, 512), device="npu", dtype=torch.bfloat16)
    lse = torch.empty((1, 2, 64), device=q.device, dtype=torch.float32)
    metadata = torch.zeros(1024, device=q.device, dtype=torch.int32)
    cu_q = torch.tensor([0, 1, 2], device=q.device, dtype=torch.int32)
    prefix = None if offsets is None else torch.tensor(offsets, device=q.device, dtype=torch.int32)
    options = {f"{name}_kv": q[:, :1], f"cu_seqlens_{name}_kv": prefix}
    with pytest.raises(ValueError, match=f"cu_seqlens_{name}_kv"):
        sparse_flash_mla_grad(q, q, q, lse, metadata=metadata, layout_q="TND", layout_kv="TND",
                              cu_seqlens_q=cu_q, **options)


@pytest.mark.parametrize(("n1", "n2"), [(0, 1), (129, 1), (64, 2)])
def test_metadata_rejects_unsupported_heads(n1, n2):
    with pytest.raises(ValueError, match="num_heads_q"):
        sparse_flash_mla_grad_metadata(num_heads_q=n1, num_heads_kv=n2)


@pytest.mark.parametrize("n1", [64, 128])
@pytest.mark.parametrize("branch", ["ori", "cmp"])
def test_causal_sparse_padding(n1, branch):
    """因果模式允许不传 topk_length，补位不应贡献概率或梯度。"""
    case = _base_case(s1=1, s2=8, n1=n1)
    case["q"].zero_()
    case.pop("sinks")
    if branch == "cmp":
        case["cmp_kv"], case["ori_kv"] = case["ori_kv"], None
    case[f"{branch}_mask_mode"] = 3
    case[f"{branch}_sparse_indices"] = torch.tensor([[[[0, 1, -1, -1]]]], dtype=torch.int32)
    _run_case(case)


def test_joint_sparse_padding_across_tiles():
    """同一行两路 KV 分别跨 tile 和全补位，另一行保留显式长度的裁剪。"""
    case = _base_case(s1=2, s2=80, n1=96)
    ori = torch.full((1, 2, 1, 72), -1, dtype=torch.int32)
    ori[0, 0, 0, :65] = torch.arange(65)
    ori[0, 1, 0, :3] = torch.tensor([0, 5, 9])
    cmp = torch.tensor([[[[-1, -1, -1, -1]], [[1, 2, -1, -1]]]], dtype=torch.int32)
    case.update(ori_sparse_indices=ori, ori_mask_mode=3, cmp_mask_mode=3, cmp_kv=case["ori_kv"].clone(),
                cmp_sparse_indices=cmp, ori_topk_length=torch.tensor([[[72], [2]]], dtype=torch.int32))
    _run_case(case)


def test_all_sparse_indices_padded():
    case = _base_case(s1=1, s2=8)
    case.update(ori_mask_mode=3, ori_sparse_indices=torch.full((1, 1, 1, 4), -1, dtype=torch.int32))
    _run_case(case)


@pytest.mark.parametrize(("change", "match"), [
    ({"max_seqlen_q": 0}, "max_seqlen_q"),
    ({"max_seqlen_ori_kv": 0}, "max_seqlen_ori_kv"),
    ({"has_cmp_kv": True}, "max_seqlen_cmp_kv"),
    ({"batch_size": 0}, "batch_size"),
    ({"batch_size": 2 ** 30}, "int32"),
    ({"has_ori_kv": False}, "has_ori_kv"),
    ({"ori_mask_mode": 2}, "ori_mask_mode"),
    ({"ori_topk": -1}, "ori_topk"),
    ({"ori_topk": 2}, "ori_topk_length"),
    ({"has_cmp_kv": True, "cmp_ratio": 4, "cmp_mask_mode": 3, "max_seqlen_cmp_kv": 2}, "cmp_residual_kv"),
])
def test_metadata_invalid_attributes(change, match):
    options = dict(num_heads_q=64, batch_size=1, max_seqlen_q=2, max_seqlen_ori_kv=8, has_cmp_kv=False)
    options.update(change)
    with pytest.raises(ValueError, match=match):
        sparse_flash_mla_grad_metadata(**options)


def test_metadata_requires_bsnd_q_size():
    with pytest.raises(ValueError, match="max_seqlen_q"):
        sparse_flash_mla_grad_metadata(num_heads_q=64, batch_size=1, max_seqlen_ori_kv=65, has_cmp_kv=False)


@pytest.mark.parametrize("name", ["seqused_q", "seqused_ori_kv", "seqused_cmp_kv", "cmp_residual_kv"])
def test_metadata_length_shape(name):
    wrong = torch.zeros(2, device="npu", dtype=torch.int32)
    with pytest.raises(ValueError, match=name):
        sparse_flash_mla_grad_metadata(num_heads_q=64, batch_size=1, max_seqlen_q=2, max_seqlen_ori_kv=8,
                                       max_seqlen_cmp_kv=2, **{name: wrong})


@pytest.mark.parametrize("name", ["ori", "cmp"])
def test_metadata_topk_shape(name):
    wrong = torch.ones((1, 1, 1), device="npu", dtype=torch.int32)
    with pytest.raises(ValueError, match=f"{name}_topk_length"):
        sparse_flash_mla_grad_metadata(num_heads_q=64, batch_size=1, max_seqlen_q=2, max_seqlen_ori_kv=8,
                                       max_seqlen_cmp_kv=2, **{f"{name}_topk": 2, f"{name}_topk_length": wrong})


def test_metadata_tnd_requires_matching_prefix():
    cu_q = torch.tensor([0, 2, 3], device="npu", dtype=torch.int32)
    for prefix in (None, cu_q[:2]):
        with pytest.raises(ValueError, match="cu_seqlens_ori_kv"):
            sparse_flash_mla_grad_metadata(num_heads_q=64, layout_q="TND", layout_kv="TND", cu_seqlens_q=cu_q,
                                           cu_seqlens_ori_kv=prefix, has_cmp_kv=False)


@pytest.mark.parametrize(("name", "shape"), [
    ("seqused_q", (2,)), ("ori_sparse_indices", (1, 1, 2, 2)), ("ori_topk_length", (1, 1, 1))
])
def test_grad_rejects_mismatched_sparse_inputs(name, shape):
    case = _base_case()
    q = case["q"].npu()
    options = dict(ori_sparse_indices=torch.zeros((1, 2, 1, 2), device=q.device, dtype=torch.int32),
                   ori_topk_length=torch.ones((1, 2, 1), device=q.device, dtype=torch.int32))
    options[name] = torch.zeros(shape, device=q.device, dtype=torch.int32)
    lse = torch.zeros((1, 1, 2, 64), device=q.device)
    with pytest.raises(ValueError, match=name):
        sparse_flash_mla_grad(q, q, q, lse, ori_kv=case["ori_kv"].npu(), metadata=_make_metadata(case), **options)


@pytest.mark.parametrize(("tokens", "heads"), [(1, 128), (2, 64), (3, 128)])
def test_metadata_rejects_other_schedule(tokens, heads):
    metadata = _make_metadata(_base_case(tokens, 128, heads))
    with pytest.raises(ValueError, match="metadata"):
        _run_case(_base_case(2, 128, 128), metadata=metadata)


@pytest.mark.parametrize("via_dlpack", [False, True])
def test_metadata_revalidate_after_mutation(via_dlpack):
    """共享存储的写入可能不会更新原张量的版本号，复用调度表时仍须校验。"""
    case = _base_case()
    metadata = _make_metadata(case)
    _run_case(case, metadata=metadata)
    alias = torch.from_dlpack(metadata) if via_dlpack else metadata
    alias.zero_()
    for table in (metadata, metadata.clone()):
        with pytest.raises(ValueError, match="metadata"):
            _run_case(case, metadata=table)


@pytest.mark.parametrize("layout", ["BSND", "TND"])
@pytest.mark.parametrize(("name", "invalid"), [
    ("ori_topk_length", -1), ("ori_topk_length", 3),
    ("cmp_topk_length", -1), ("cmp_topk_length", 4),
    ("cmp_residual_kv", -1), ("cmp_residual_kv", 4)])
def test_grad_revalidates_lengths_on_reuse(layout, name, invalid):
    """用同一张合法调度表检查两路不同的 K 和压缩余数，覆盖边界及原地修改。"""
    case = _base_case(2, 8)
    case.update(cmp_kv=case["ori_kv"][:, :4].clone(), cmp_mask_mode=3, cmp_ratio=4,
                cmp_residual_kv=torch.tensor([3], dtype=torch.int32),
                ori_sparse_indices=torch.tensor([[[[0, 1]], [[1, 2]]]], dtype=torch.int32),
                cmp_sparse_indices=torch.tensor([[[[0, 1, 2]], [[1, 2, 3]]]], dtype=torch.int32),
                ori_topk_length=torch.tensor([[[0], [2]]], dtype=torch.int32),
                cmp_topk_length=torch.tensor([[[3], [0]]], dtype=torch.int32))
    if layout == "TND":
        for key in ("q", "dout", "ori_kv", "cmp_kv", "ori_sparse_indices", "cmp_sparse_indices",
                    "ori_topk_length", "cmp_topk_length"):
            case[key] = case[key].squeeze(0)
        case.update(layout="TND", cu_seqlens_q=_prefix([2]), cu_seqlens_ori_kv=_prefix([8]),
                    cu_seqlens_cmp_kv=_prefix([4]))
    args, options, expected = _prepare_case(case, torch.bfloat16)
    _check_outputs(sparse_flash_mla_grad(*args, **options), expected, options["metadata"].device)
    options[name].reshape(-1)[-1] = invalid
    with pytest.raises(ValueError, match=name):
        sparse_flash_mla_grad(*args, **options)


@pytest.mark.parametrize("shape", [(3, 1, 2, 64), (2, 3, 1, 64), (6, 64)])
def test_lse_axis_order(shape):
    q = torch.empty((2, 3, 64, 512), device="npu", dtype=torch.bfloat16)
    lse = q.new_zeros(shape, dtype=torch.float32)
    with pytest.raises(ValueError, match="softmax_lse"):
        sparse_flash_mla_grad(q, q, q, lse, ori_kv=q[:, :, :1], metadata=q.new_zeros(1024, dtype=torch.int32))


@pytest.mark.parametrize("scale", [None, 1.0, 1 / math.sqrt(512)])
def test_scale_matches_forward(scale):
    case = _base_case(2, 8)
    case["softmax_scale"] = 1.0 if scale is None else scale
    out, lse, expected = _forward_backward(case, torch.bfloat16)
    options = {} if scale is None else {"softmax_scale": scale}
    metadata = _make_metadata(case)
    actual = sparse_flash_mla_grad(
        case["q"].npu(), case["dout"].npu(), out.npu(), lse.npu(), ori_kv=case["ori_kv"].npu(),
        sinks=case["sinks"].npu(), metadata=metadata, **options)
    _check_outputs(actual, expected, metadata.device)


@pytest.mark.parametrize(("name", "values"), [
    ("cu_seqlens_q", [0, 1, 1]), ("cu_seqlens_ori_kv", [0, 1, 3]), ("cu_seqlens_cmp_kv", [0, 1, 1]),
    ("cu_seqlens_q", [1, 1, 2]), ("cu_seqlens_ori_kv", [0, 3, 2]), ("seqused_cmp_kv", [1, 2]),
])
def test_tnd_rejects_inconsistent_storage(name, values):
    q = torch.empty((2, 64, 512), device="npu", dtype=torch.bfloat16)
    prefix = q.new_tensor([0, 1, 2], dtype=torch.int32)
    options = dict(cu_seqlens_q=prefix, cu_seqlens_ori_kv=prefix, cu_seqlens_cmp_kv=prefix)
    options[name] = q.new_tensor(values, dtype=torch.int32)
    lse = q.new_zeros((1, 2, 64), dtype=torch.float32)
    with pytest.raises(ValueError, match=name):
        sparse_flash_mla_grad(q, q, q, lse, ori_kv=q[:, :1], cmp_kv=q[:, :1], layout_q="TND", layout_kv="TND",
                              metadata=_make_metadata(_base_case()), **options)


def test_tnd_empty_topk_length():
    """空查询没有需要归约的长度值，KV 梯度应为零。"""
    q = torch.empty((0, 64, 512), dtype=torch.bfloat16, device="npu")
    kv = q.new_zeros((2, 1, 512))
    indices = q.new_empty((0, 1, 2), dtype=torch.int32)
    lengths = q.new_empty((0, 1), dtype=torch.int32)
    cu_q, cu_kv = _prefix([0]).npu(), _prefix([2]).npu()
    metadata = sparse_flash_mla_grad_metadata(num_heads_q=64, layout_q="TND", layout_kv="TND", has_cmp_kv=False,
                                              cu_seqlens_q=cu_q, cu_seqlens_ori_kv=cu_kv, ori_topk=2,
                                              ori_topk_length=lengths)
    dq, dori, _, _, ori_l1, _ = sparse_flash_mla_grad(
        q, q, q, q.new_empty((1, 0, 64), dtype=torch.float32), ori_kv=kv, ori_sparse_indices=indices,
        ori_topk_length=lengths, cu_seqlens_q=cu_q, cu_seqlens_ori_kv=cu_kv, layout_q="TND", layout_kv="TND",
        metadata=metadata)
    assert dq.shape == q.shape and ori_l1.shape == indices.shape
    assert torch.equal(dori, torch.zeros_like(kv))


def test_tnd_empty_compressed_storage():
    case = _base_case(1, 2)
    for name in ("q", "dout", "ori_kv"):
        case[name] = case[name].squeeze(0)
    case.update(layout="TND", cu_seqlens_q=_prefix([1]), cu_seqlens_ori_kv=_prefix([2]),
                cmp_kv=case["ori_kv"][:0], cu_seqlens_cmp_kv=_prefix([0]), cmp_ratio=4, cmp_mask_mode=3,
                cmp_residual_kv=torch.tensor([2], dtype=torch.int32))
    _run_case(case)


@pytest.mark.parametrize("name", ["num_heads_q", "cmp_ratio", "aic_core_num", "aiv_core_num"])
def test_metadata_requires_integer(name):
    options = dict(num_heads_q=64, batch_size=1, max_seqlen_q=2, max_seqlen_ori_kv=8, has_cmp_kv=False)
    options[name] = 1.5
    with pytest.raises(TypeError, match=name):
        sparse_flash_mla_grad_metadata(**options)


def test_grad_invalid_attributes():
    case = _base_case()
    q = case["q"].npu()
    lse = q.new_zeros((1, 1, 2, 64), dtype=torch.float32)
    options = dict(ori_kv=case["ori_kv"].npu(), metadata=_make_metadata(case))
    for name, value in (("ori_win_left", -2), ("ori_win_right", -3), ("cmp_ratio", 1.5),
                        ("cu_seqlens_q", q.new_zeros(3, dtype=torch.int32)),
                        ("ori_sparse_indices", q.new_empty((1, 2, 1, 0), dtype=torch.int32))):
        with pytest.raises((ValueError, TypeError), match=name):
            sparse_flash_mla_grad(q, q, q, lse, **options, **{name: value})


def test_strided_lengths_and_flat_topk():
    case = _base_case(2, 8)
    for name in ("q", "dout", "ori_kv"):
        case[name] = case[name].repeat(2, 1, 1, 1)
    case["ori_sparse_indices"] = torch.tensor([0, 1], dtype=torch.int32).repeat(2, 2, 1, 1)
    case["ori_topk_length"] = torch.tensor([1, 2, 2, 1], dtype=torch.int32)
    case["seqused_ori_kv"] = torch.tensor([8, 4], dtype=torch.int32)
    out, lse, expected = _forward_backward(case, torch.bfloat16)
    lengths = case["seqused_ori_kv"].npu()
    lengths = torch.stack((lengths, lengths), dim=1)[:, 0]
    assert not lengths.is_contiguous()
    topk = case["ori_topk_length"].npu()
    metadata = sparse_flash_mla_grad_metadata(num_heads_q=64, batch_size=2, max_seqlen_q=2,
                                              max_seqlen_ori_kv=8, has_cmp_kv=False, seqused_ori_kv=lengths,
                                              ori_topk=2, ori_topk_length=topk)
    actual = sparse_flash_mla_grad(case["q"].npu(), case["dout"].npu(), out.npu(), lse.npu(),
                                   ori_kv=case["ori_kv"].npu(), sinks=case["sinks"].npu(), metadata=metadata,
                                   ori_sparse_indices=case["ori_sparse_indices"].npu(), ori_topk_length=topk,
                                   seqused_ori_kv=lengths, softmax_scale=1 / math.sqrt(512))
    _check_outputs(actual, expected, metadata.device)
    lengths[1] = 9
    with pytest.raises(ValueError, match="seqused_ori_kv"):
        sparse_flash_mla_grad(case["q"].npu(), case["dout"].npu(), out.npu(), lse.npu(),
                              ori_kv=case["ori_kv"].npu(), metadata=metadata, seqused_ori_kv=lengths)


@pytest.mark.parametrize("layout", ["BSND", "TND"])
def test_metadata_and_grad_in_one_graph(layout):
    case = _base_case(2, 8, 128)
    case["softmax_scale"] = 1.0
    if layout == "TND":
        for name in ("q", "dout", "ori_kv"):
            case[name] = case[name].squeeze(0)
        case.update(layout="TND", cu_seqlens_q=_prefix([2]), cu_seqlens_ori_kv=_prefix([8]))
    out, lse, expected = _forward_backward(case, torch.bfloat16)
    prefixes = {name: value.npu() for name, value in case.items() if name.startswith("cu_seqlens_")}

    def run(q, dout, out, lse, kv, sinks):
        metadata = sparse_flash_mla_grad_metadata(
            num_heads_q=128, batch_size=1, max_seqlen_q=2, max_seqlen_ori_kv=8, has_cmp_kv=False,
            layout_q=layout, layout_kv=layout, **prefixes)
        return sparse_flash_mla_grad(q, dout, out, lse, ori_kv=kv, sinks=sinks, metadata=metadata,
                                     layout_q=layout, layout_kv=layout, **prefixes)

    inputs = [x.npu() for x in (case["q"], case["dout"], out, lse, case["ori_kv"], case["sinks"])]
    actual = torch.compile(run, fullgraph=True, backend="eager")(*inputs)
    _check_outputs(actual, expected, inputs[0].device)


def test_binary_mode_after_warmup(monkeypatch):
    case = _base_case()
    metadata = _make_metadata(case)
    _run_case(case, metadata=metadata)
    # 预热后仍由 DSL 框架处理运行模式，不能绕过编译工厂直接复用已加载的程序。
    # SDK 0.8.5 的 PyPI wheel 使用旧变量，CI 版本优先读取新变量。
    monkeypatch.setenv("CANNBOTDSL_BINARY_MODE", "invalid")
    monkeypatch.setenv("CANNBOTDSL_NATIVE_BINARY_MODE", "invalid")
    with pytest.raises(RuntimeError, match=r"invalid CANNBOTDSL_(?:NATIVE_)?BINARY_MODE: invalid"):
        _run_case(case, metadata=metadata)


def test_deterministic_mode():
    enabled = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    case = _base_case()
    metadata = _make_metadata(case)
    try:
        torch.use_deterministic_algorithms(True)
        with pytest.raises(RuntimeError, match="atomic reductions"):
            _run_case(case, metadata=metadata)
        torch.use_deterministic_algorithms(True, warn_only=True)
        with pytest.warns(RuntimeWarning, match="atomic reductions"):
            _run_case(case, metadata=metadata)
    finally:
        torch.use_deterministic_algorithms(enabled, warn_only=warn_only)


def test_meta_output_contract():
    q = torch.empty((1, 2, 96, 512), device="meta", dtype=torch.float16)
    lse = torch.empty((1, 1, 2, 96), device=q.device, dtype=torch.float32)
    kv = q.new_empty((1, 4, 1, 512))
    indices = q.new_empty((1, 2, 1, 2), dtype=torch.int32)
    sinks = q.new_empty((96,), dtype=torch.float32)
    metadata = sparse_flash_mla_grad_metadata(num_heads_q=96, batch_size=1, max_seqlen_q=2,
                                              max_seqlen_cmp_kv=4, has_ori_kv=False, cmp_mask_mode=3,
                                              cmp_topk=2, device=q.device)
    assert metadata.shape == (1024,) and metadata.dtype == torch.int32 and metadata.device == q.device
    results = sparse_flash_mla_grad(q, q, q, lse, cmp_kv=kv, cmp_sparse_indices=indices, cmp_mask_mode=3,
                                    sinks=sinks, metadata=metadata)
    assert len(results) == 6
    for result, reference in zip(results, (q, None, kv, sinks, None, indices.float())):
        if reference is None:
            assert result is None
        else:
            assert result.shape == reference.shape
            assert result.dtype == reference.dtype
            assert result.device == reference.device
