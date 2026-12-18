# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Shared host/device layout for the private, single-allocation GM workspace."""

from math import prod

if __package__:
    from .attention_geometry import select_split_kv_parts, use_native_attention
else:
    from attention_geometry import select_split_kv_parts, use_native_attention


class AttentionWorkspaceLayout:
    """Disjoint typed regions; offsets and sizes are expressed in bytes.

    Every region starts at a 512-byte boundary. Regions retain their original
    lifetimes and never overlap, including the immutable zero-fill record.
    The caller owns the GM allocation; device binding only creates alias views.
    Typed host aliases share that allocation and cross the private device ABI
    separately. This avoids dtype-changing GM views in the 0.8 compiler's
    FIXPIPE atomic and ND2NZ lowering; no data is copied or converted.
    """

    ALIGNMENT = 512

    def __init__(
        self,
        tokens,
        heads,
        k,
        compressed_pages,
        page_size,
        strategy,
        *,
        filter_indices=False,
        win_len=128,
        compressed_page_size=None,
        grid=32,
        dynamic_shapes=False,
    ):
        decoded = (
            (1, 1, 512)
            if strategy == "indexed"
            else (
                compressed_pages,
                page_size if compressed_page_size is None else compressed_page_size,
                512,
            )
        )
        specs = (
            ("qr", (tokens, 1280), "float32", 4),
            ("kv", (tokens, 512), "float32", 4),
            ("qfull", (tokens, heads * 512), "bfloat16", 2),
            ("x8", (tokens, 5120), "float8_e4m3fn", 1),
            ("sx", (tokens, 80, 2), "float8_e8m0", 1),
            ("qn8", (tokens, 1280), "float8_e4m3fn", 1),
            ("sqn", (tokens, 20, 2), "float8_e8m0", 1),
            ("kvn", (tokens, 512), "bfloat16", 2),
            ("qb", (tokens, heads, 512), "bfloat16", 2),
            ("cmp_dec", decoded, "bfloat16", 2),
            ("zero", (1, 512), "bfloat16", 2),
        )
        # Normalized physical indices are also used by raw length/page-table inputs.
        specs += (
            ("seq_win_idx", (tokens, win_len), "int32", 4),
            ("seq_cmp_idx", (tokens, k - win_len), "int32", 4),
            ("seq_slot", (tokens,), "int32", 4),
        )
        parts = (
            1
            if dynamic_shapes
            else select_split_kv_parts(
                heads, tokens, grid, k, win_len=win_len, indexed=strategy == "indexed"
            )
        )
        self.parts = parts
        if (
            dynamic_shapes
            or parts > 1
            or not use_native_attention(
                heads, win_len, strategy == "indexed", tokens=tokens, grid=grid, k=k
            )
        ):
            specs += (
                ("partial_o", (tokens, parts, heads, 512), "float32", 4),
                ("softmax_stats", (tokens, parts, heads, 8), "float32", 4),
            )
        if heads == 64 and not dynamic_shapes:
            specs += (("offset_plan", (tokens, k), "int32", 4),)
        regions = []
        cursor = 0
        for name, shape, dtype, width in specs:
            cursor = self._align(cursor)
            size = prod(shape) * width
            regions.append((name, shape, dtype, cursor, size))
            cursor += size
        self.regions = tuple(regions)
        self.nbytes = self._align(cursor)

    @classmethod
    def _align(cls, value):
        return (value + cls.ALIGNMENT - 1) // cls.ALIGNMENT * cls.ALIGNMENT

    def allocate(self, device, *, with_views=True):
        """Allocate one FP32 tensor and return byte-offset diagnostic views."""
        import torch

        storage = torch.empty(self.nbytes // 4, dtype=torch.float32, device=device)
        return storage, self.views(storage) if with_views else None

    def use(self, workspace, device, *, with_views=True):
        """Validate caller-owned byte storage and bind only the required prefix."""
        import torch

        if (
            not isinstance(workspace, torch.Tensor)
            or workspace.dtype != torch.uint8
            or workspace.ndim != 1
            or workspace.device != device
            or not workspace.is_contiguous()
            or workspace.numel() < self.nbytes
            or workspace.data_ptr() % self.ALIGNMENT
        ):
            raise ValueError(
                f"workspace must be contiguous uint8 [>={self.nbytes}] on {device}, "
                f"with a {self.ALIGNMENT}-byte aligned address"
            )
        storage = workspace[: self.nbytes].view(torch.float32)
        return storage, self.views(storage) if with_views else None

    def prepare_storage(self, device, workspace, inputs, window_cache, out):
        """Validate every writable range and bind scratch without diagnostic views."""

        def span(tensor):
            start = tensor.data_ptr()
            size = tensor.nbytes
            # Only cache pages may be padded. Include any gaps between pages
            # but exclude unused bytes before and after the tensor view.
            if tensor.ndim == 4 and not tensor.is_contiguous():
                size = (
                    (tensor.shape[0] - 1) * tensor.stride(0)
                    + tensor.shape[1] * tensor.stride(1)
                ) * tensor.element_size()
            return start, start + size

        spans = [span(x) for x in inputs if x is not None and x.numel()]

        def check_writable(tensor, message):
            begin, end = span(tensor)
            if any(left < end and begin < right for left, right in spans):
                raise ValueError(message)
            spans.append((begin, end))

        check_writable(
            window_cache, "writable window cache must not overlap other inputs"
        )
        if out is not None:
            check_writable(out, "out must not overlap inputs")
        if workspace is None:
            storage, _ = self.allocate(device, with_views=False)
        else:
            storage, _ = self.use(workspace, device, with_views=False)
            check_writable(storage, "workspace must not overlap inputs or out")
        return storage

    def views(self, storage):
        """Diagnostic aliases share the allocation; no tensor data is copied."""
        import torch

        byte_storage = storage.view(torch.uint8)
        views = {}
        for name, shape, dtype, offset, size in self.regions:
            torch_dtype = (
                torch.float8_e8m0fnu
                if dtype == "float8_e8m0"
                else getattr(torch, dtype)
            )
            end = offset + size
            views[name] = byte_storage[offset:end].view(torch_dtype).view(shape)
        return views

    def arguments(self, storage):
        """Return five typed aliases of the same host allocation."""
        import torch

        return (
            storage,
            storage.view(torch.bfloat16),
            storage.view(torch.float8_e4m3fn),
            storage.view(torch.float8_e8m0fnu),
            storage.view(torch.int32),
        )

    def bind(self, fp32, bf16, fp8, e8m0, int32):
        """Create device Tensor views without allocating or copying data."""
        roots = {
            "float32": (fp32, 4),
            "bfloat16": (bf16, 2),
            "float8_e4m3fn": (fp8, 1),
            "float8_e8m0": (e8m0, 1),
            "int32": (int32, 4),
        }
        views = {}
        for name, shape, dtype, offset, size in self.regions:
            storage, width = roots[dtype]
            start = offset // width
            end = (offset + size) // width
            views[name] = storage[start:end,].view(shape)
        return views
