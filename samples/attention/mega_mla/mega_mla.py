# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


"""Public mega_mla API, caller-owned scratch and cached compiled launchers."""

from __future__ import annotations

import threading
from dataclasses import replace

import cannbotdsl as _dsl
from cannbotdsl import Tensor, dtypes
from cannbotdsl.lang.host import host

if __package__:
    from .impl.attention_geometry import (
        COMPRESSED_DECODE_STRATEGIES,
        choose_compressed_cache_decode_strategy,
        validate_attention_geometry,
        validate_query_heads,
    )
    from .impl.attention_inputs import (
        prepare_attention_arguments,
        available_aic_count,
        get_workspace_size as get_workspace_size,
    )
    from .impl.attention_sequence_filter import AttentionSequenceFilter
    from .impl.attention_sequence_inputs import (
        AttentionSequenceMetadata,
        AttentionSequenceConfig,
    )
    from .impl.attention_workspace import AttentionWorkspaceLayout
    from .impl.mega_mla_kernel import MegaMlaKernel
else:
    from attention_geometry import (
        COMPRESSED_DECODE_STRATEGIES,
        choose_compressed_cache_decode_strategy,
        validate_attention_geometry,
        validate_query_heads,
    )
    from attention_inputs import (
        prepare_attention_arguments,
        available_aic_count,
        get_workspace_size as get_workspace_size,
    )
    from attention_sequence_filter import AttentionSequenceFilter
    from attention_sequence_inputs import (
        AttentionSequenceMetadata,
        AttentionSequenceConfig,
    )
    from attention_workspace import AttentionWorkspaceLayout
    from mega_mla_kernel import MegaMlaKernel


def _mla_batch_consistency_enabled():
    """Preserve sparse order at deterministic level 3; otherwise allow pair DMA."""
    try:
        import torch_npu

        return int(torch_npu.npu._get_deterministic_level()) == 3
    except (ImportError, AttributeError):
        # Preserve ordered copies when this torch_npu capability is unavailable.
        return True


def _mla_dynamic_contract(descriptors, config):
    """Share the Native/JIT contract; only H, layouts and optional-input ABI are static."""
    t = _dsl.Dim("T", min=1)
    batch = _dsl.Dim("B", min=1)
    kw = _dsl.Dim("WinSlots", min=64, multiple_of=64)
    kc = _dsl.Dim("CmpSlots", min=64, multiple_of=64)
    wi = _dsl.Dim("WinIndexRows", min=1)
    ci = _dsl.Dim("CmpIndexRows", min=1)
    words = _dsl.Dim("WorkspaceWords", min=1)
    has_sequence = len(descriptors) >= 31
    # The basic ABI accepts N TopK groups even when the page tables have B != N.
    topk_rows = (
        _dsl.Dim("TopkRows", min=1) if config.paged and not has_sequence else batch
    )
    replacements = {
        0: (t, 5120),
        9: (_dsl.Dim("WinPages", min=1), _dsl.Dim("WinPageSize", min=1), 1, 544),
        10: (_dsl.Dim("CmpPages", min=1), _dsl.Dim("CmpPageSize", min=1), 1, 320),
        11: (wi, kw),
        12: (ci, kc),
        14: (_dsl.Dim("CosRows", min=1), 32),
        15: (_dsl.Dim("SinRows", min=1), 32),
        16: (_dsl.Dim("SlotRows", min=1),),
        17: (batch, _dsl.Dim("WinTableWidth", min=1)) if config.paged else (wi, kw),
        18: (batch, _dsl.Dim("CmpTableWidth", min=1)) if config.paged else (ci, kc),
        19: ((t if config.win_topk_per_query else topk_rows),)
        if config.has_win_topk
        else (wi, kw),
        20: ((t if config.cmp_topk_per_query else topk_rows),)
        if config.has_cmp_topk
        else (ci, kc),
        21: (t, descriptors[21][0][1], 512),
        22: (words,),
        23: (words * 2,),
        24: (words * 4,),
        25: (words * 4,),
        26: (words,),
    }
    if has_sequence:
        # A standalone cu_seqlens_qo is the only source of B. The compiler
        # needs a directly bound dimension, not just the expression B + 1.
        binds_batch = (
            config.paged
            or config.has_used_q
            or (config.has_win_topk and not config.win_topk_per_query)
            or (config.has_cmp_topk and not config.cmp_topk_per_query)
        )
        cu_rows = batch + 1 if binds_batch else _dsl.Dim("CuQSize", min=2)
        replacements.update(
            {
                27: (cu_rows,) if config.has_cu_q else (wi, kw),
                28: (batch,) if config.has_used_q else (wi, kw),
                29: (batch,) if config.has_used_win else (wi, kw),
                30: (batch,) if config.has_used_cmp else (wi, kw),
            }
        )
        if config.extended_abi:
            replacements[31] = (t, 8)
    count = 32 if config.extended_abi else 31 if has_sequence else 27
    if len(descriptors) > count:
        replacements[count] = (t, 80, 2)
    specs = []
    for index, (shape, dtype, stride, fmt) in enumerate(descriptors):
        shape = replacements.get(index, shape)
        if index in (9, 10):
            width = 544 if index == 9 else 320
            stride = (
                _dsl.Dim("WinPitch" if index == 9 else "CmpPitch", min=1),
                width,
                width,
                1,
            )
        elif fmt == "nd":
            stride = None
        specs.append(_dsl.TensorSpec(shape, dtype, stride=stride, storage_format=fmt))
    if len(descriptors) == count:
        specs.append(None)
    specs.append(dtypes.int32)
    specs.append(dtypes.int32)
    return replace(config, tokens=16, batches=1), specs


class MegaMlaOp:
    MODEL_ATTENTION_K = 2176  # 128 window + 2048 compressed, model default

    def __init__(
        self,
        k=None,
        page_size=128,
        win_len=128,
        grid=32,
        mode="attn",
        rope_dim=64,
        tokens=None,
        gather_batch=32,
        *,
        heads=16,
        cmp_decode_strategy="auto",
        dynamic_shapes=True,
    ):
        self.heads = validate_query_heads(heads)
        if not isinstance(dynamic_shapes, bool):
            raise ValueError("dynamic_shapes must be bool")
        self.dynamic_shapes = dynamic_shapes and mode == "attn" and rope_dim == 64
        validate_attention_geometry(
            k=k, page_size=page_size, win_len=win_len, grid=grid, tokens=tokens
        )
        self.expected_k = k
        self.page_size = page_size
        self.win_len = win_len
        self.grid = grid
        self.mode = mode
        self.rope_dim = rope_dim
        self.tokens = tokens
        self.gather_batch = gather_batch
        if cmp_decode_strategy not in COMPRESSED_DECODE_STRATEGIES:
            raise ValueError("cmp_decode_strategy must be auto, predecode or indexed")
        self.cmp_decode_strategy = cmp_decode_strategy
        self.selected_cmp_decode_strategy = None
        self.kernel = None
        self._workspace_key = None
        self._workspace = None
        self._workspace_storage = None
        self._workspace_layout = None
        self._sequence_config = None
        self._compiled_launches = {}

    def run(
        self,
        hidden_states,
        query_norm_weight,
        kv_norm_weight,
        query_down_proj_weight,
        kv_proj_weight,
        query_up_proj_weight,
        query_down_proj_scale,
        kv_proj_scale,
        query_up_proj_scale,
        k_cache,
        extra_k_cache,
        indices_in_kvcache,
        extra_indices_in_kvcache,
        attn_sink,
        rope_cos,
        rope_sin,
        window_cache_slots,
        *,
        out=None,
        workspace=None,
        topk_length=None,
        extra_topk_length=None,
        block_table=None,
        extra_block_table=None,
        cu_seqlens_qo=None,
        seqused_q=None,
        cache_seqlens=None,
        extra_cache_seqlens=None,
        sequence_metadata=None,
        return_sequence_metadata=False,
        hidden_states_scale=None,
    ):
        """Return BF16 attention [T,heads,512], updating k_cache in place.

        return_sequence_metadata=True also returns an independent device
        snapshot. Later layers pass sequence_metadata instead of cu/used_q;
        KV lengths, indices, tables and slots remain layer-specific.
        rope_cos/rope_sin contain 32 independent FP32 coefficients for 64 RoPE features.
        Paired block tables [B,pages] select logical indices. cu_seqlens_qo
        optionally partitions packed T into unequal query spans; otherwise
        T=B*S and token t uses row t//S. seqused_q limits each span's active
        prefix; cache_seqlens/extra_cache_seqlens limit request-local cache indices.
        TopK lengths limit index columns independently of those KV lengths.
        Without tables indices remain physical (cache lengths are then rejected).
        window_cache_slots always contains physical window-cache write locations.
        workspace optionally supplies aligned uint8 scratch; absent scratch is
        temporary. An instance must not run concurrently on different streams.
        Warm up before graph capture or device profiling.
        """
        if hidden_states.device.type != "npu":
            raise ValueError("public run requires NPU tensors")
        if self.dynamic_shapes:
            if getattr(k_cache, "ndim", 0) >= 2:
                self.page_size = int(k_cache.shape[1])
            if getattr(indices_in_kvcache, "ndim", 0) == 2:
                self.win_len = int(indices_in_kvcache.shape[1])
        try:
            args, result = prepare_attention_arguments(
                self,
                hidden_states,
                query_norm_weight,
                kv_norm_weight,
                query_down_proj_weight,
                kv_proj_weight,
                query_up_proj_weight,
                query_down_proj_scale,
                kv_proj_scale,
                query_up_proj_scale,
                k_cache,
                extra_k_cache,
                indices_in_kvcache,
                extra_indices_in_kvcache,
                attn_sink,
                rope_cos,
                rope_sin,
                window_cache_slots,
                out=out,
                workspace=workspace,
                workspace_views=False,
                topk_length=topk_length,
                extra_topk_length=extra_topk_length,
                block_table=block_table,
                extra_block_table=extra_block_table,
                cu_seqlens_qo=cu_seqlens_qo,
                seqused_q=seqused_q,
                cache_seqlens=cache_seqlens,
                extra_cache_seqlens=extra_cache_seqlens,
                sequence_metadata=sequence_metadata,
                return_sequence_metadata=return_sequence_metadata,
                hidden_states_scale=hidden_states_scale,
            )
            self._compile_and_run(
                *args,
                topk_length=topk_length,
                extra_topk_length=extra_topk_length,
                sequence_config=self._sequence_config,
                hidden_states_scale=hidden_states_scale,
                cache_batch_stride=(
                    0
                    if block_table is None or self._sequence_config is not None
                    else int(hidden_states.shape[0]) // int(block_table.shape[0])
                ),
            )
            if return_sequence_metadata:
                return result, self._sequence_metadata_result
            return result
        finally:
            # Launch arguments keep temporary scratch alive through submission.
            # The allocator handles pending same-stream work after references drop.
            self._workspace = None
            self._workspace_storage = None
            self._sequence_metadata_result = None

    def _compile_and_run(
        self,
        *args,
        topk_length=None,
        extra_topk_length=None,
        cache_batch_stride=0,
        sequence_config=None,
        hidden_states_scale=None,
    ):
        """Specialize K/T from separate window/compressed index tensors.

        ``k`` is optional (a common model configuration is 2176); a supplied value is
        checked against the sum of runtime index widths rather than silently used.
        A fresh kernel object also avoids carrying JIT SSA state across calls.
        Optional int32 NPU lengths have shape [B]. With T=B*S, consecutive
        S queries share one length, matching FlashMLA decode's batch contract.
        Each absent length defaults to that route's index capacity.
        """
        expected_args = (
            27
            if sequence_config is None
            else 32
            if sequence_config.extended_abi
            else 31
        )
        if len(args) != expected_args:
            raise ValueError(
                f"expected {expected_args} tensors (business, output, workspace), got {len(args)}"
            )
        if len(args[11].shape) != 2 or len(args[12].shape) != 2:
            raise ValueError(
                "indices_in_kvcache and extra_indices_in_kvcache must have shape [T, K_route]"
            )
        if int(args[11].shape[-1]) != self.win_len:
            raise ValueError(
                f"indices_in_kvcache width must equal win_len={self.win_len}"
            )
        runtime_k = int(args[11].shape[-1]) + int(args[12].shape[-1])
        runtime_t = int(args[0].shape[0])
        if int(args[11].shape[0]) < runtime_t or int(args[12].shape[0]) < runtime_t:
            raise ValueError("both index tensors must cover input T")
        if self.expected_k is not None and runtime_k != self.expected_k:
            raise ValueError(f"index K={runtime_k}, configured K={self.expected_k}")
        if self.tokens is not None and runtime_t != self.tokens:
            raise ValueError(f"input T={runtime_t}, configured T={self.tokens}")
        if runtime_k <= self.win_len or runtime_k % 128:
            raise ValueError("K must exceed window length and be divisible by 128")
        import torch

        strides = []
        for name, length in (
            ("topk_length", topk_length),
            ("extra_topk_length", extra_topk_length),
        ):
            if sequence_config is not None or length is None:
                strides.append(0)
            else:
                if (
                    length.dtype != torch.int32
                    or length.ndim != 1
                    or length.shape[0] <= 0
                    or runtime_t % length.shape[0]
                    or not length.is_contiguous()
                    or length.device != args[0].device
                ):
                    raise ValueError(
                        f"{name} must be contiguous int32 [B] on the input device, with T divisible by B"
                    )
                strides.append(runtime_t // int(length.shape[0]))
        if (
            sequence_config is None
            and topk_length is not None
            and extra_topk_length is not None
            and topk_length.shape != extra_topk_length.shape
        ):
            raise ValueError("topk_length and extra_topk_length must use the same B")
        # Compile a fresh receiver only for a new ABI/configuration. Reusing
        # the compiled callable avoids tracing receiver fields that now carry SSA.
        launch_args = list(args)
        if hidden_states_scale is not None:
            # A metadata-only view: the caller's bytes are bound directly.
            launch_args.append(hidden_states_scale.view(runtime_t, 80, 2))
        compressed_page_size = int(args[10].shape[1])
        selected = choose_compressed_cache_decode_strategy(
            runtime_t,
            int(args[10].shape[0]) * compressed_page_size,
            runtime_k - self.win_len,
            self.cmp_decode_strategy,
            heads=self.heads,
            grid=self.grid,
            page_size=compressed_page_size,
            win_len=self.win_len,
            mode=self.mode,
            has_lengths=(sequence_config is not None or any(strides)),
        )
        self.selected_cmp_decode_strategy = selected
        mla_batch_consistency = _mla_batch_consistency_enabled()
        if self.dynamic_shapes:
            return self._compile_dynamic_and_run(
                launch_args,
                sequence_config,
                selected,
                strides,
                cache_batch_stride,
                mla_batch_consistency,
            )
        schema = tuple(
            (
                tuple(value.shape),
                value.dtype,
                tuple(value.stride()) if i in (9, 10) else None,
            )
            for i, value in enumerate(launch_args)
        )
        key = (
            runtime_t,
            runtime_k,
            self.heads,
            self.page_size,
            self.win_len,
            self.grid,
            self.mode,
            self.rope_dim,
            self.gather_batch,
            tuple(strides),
            selected,
            cache_batch_stride,
            schema,
            None if sequence_config is None else sequence_config.signature,
            mla_batch_consistency,
        )
        compiled = self._compiled_launches.get(key)
        if compiled is None:
            self.kernel = MegaMlaKernel(
                runtime_k,
                self.page_size,
                self.win_len,
                mode=self.mode,
                rope_dim=self.rope_dim,
                tokens=runtime_t,
                gather_batch=self.gather_batch,
                grid=self.grid,
                win_length_stride=strides[0],
                cmp_length_stride=strides[1],
                heads=self.heads,
                cmp_decode_strategy=selected,
                cache_batch_stride=cache_batch_stride,
                workspace_layout=self._workspace_layout,
                compressed_page_size=compressed_page_size,
                mla_batch_consistency=mla_batch_consistency,
            )
            if sequence_config is not None:
                self.kernel.sequence_filter = AttentionSequenceFilter(
                    sequence_config,
                    self.page_size,
                    self.win_len,
                    runtime_k - self.win_len,
                    compressed_page_size=compressed_page_size,
                )
            dtype_map = {
                torch.float32: dtypes.float32,
                torch.bfloat16: dtypes.bfloat16,
                torch.int8: dtypes.int8,
                torch.uint8: dtypes.uint8,
                torch.uint64: dtypes.uint64,
                torch.uint32: dtypes.uint32,
                torch.int32: dtypes.int32,
                torch.float8_e4m3fn: dtypes.float8_e4m3fn,
                torch.float8_e8m0fnu: dtypes.float8_e8m0,
            }
            specs = [
                _dsl.TensorSpec(
                    tuple(value.shape),
                    dtype_map[value.dtype],
                    stride=tuple(value.stride()) if i in (9, 10) else None,
                    storage_format="nz" if i in (3, 4, 5) else "nd",
                )
                for i, value in enumerate(launch_args)
            ]
            # A new specialization also needs a fresh host receiver: a prior
            # trace may have placed SSA fields on the original @host object.
            launch_owner = MegaMlaOp(
                runtime_k,
                self.page_size,
                self.win_len,
                self.grid,
                self.mode,
                self.rope_dim,
                runtime_t,
                self.gather_batch,
                heads=self.heads,
                cmp_decode_strategy=selected,
            )
            launch_owner.kernel = self.kernel
            entry = (
                launch_owner._launch_mega_mla
                if sequence_config is None
                else launch_owner._launch_mega_mla_with_metadata
                if sequence_config.extended_abi
                else launch_owner._launch_mega_mla_with_seqlens
            )
            compiled = _dsl.compile(entry, *specs)
            self._compiled_launches[key] = compiled
        return compiled(*launch_args)

    def _compile_dynamic_and_run(
        self, args, config, strategy, strides, cache_stride, consistency
    ):
        import torch

        batch = 1
        if config is None:
            if cache_stride:
                batch = int(args[17].shape[0])
            elif strides[0] or strides[1]:
                batch = int(args[19 if strides[0] else 20].shape[0])
            config = AttentionSequenceConfig(
                int(args[0].shape[0]),
                batch,
                False,
                False,
                False,
                False,
                bool(cache_stride),
                bool(strides[0] == 1),
                bool(strides[1] == 1),
                bool(strides[0]),
                bool(strides[1]),
            )
        else:
            batch = config.batches
        # Validation fixes all other dtypes and layouts. Build symbolic specs
        # only on a cache miss, keeping T, B, cache pitches and grid dynamic.
        canonical = replace(config, tokens=16, batches=1)
        key = (
            "dynamic",
            self.heads,
            strategy,
            canonical.signature,
            len(args),
            consistency,
        )
        compiled = self._compiled_launches.get(key)
        if compiled is None:
            dtype_map = {
                torch.float32: dtypes.float32,
                torch.bfloat16: dtypes.bfloat16,
                torch.uint8: dtypes.uint8,
                torch.int32: dtypes.int32,
                torch.float8_e4m3fn: dtypes.float8_e4m3fn,
                torch.float8_e8m0fnu: dtypes.float8_e8m0,
            }
            descriptors = [
                (
                    tuple(value.shape),
                    dtype_map[value.dtype],
                    tuple(value.stride()),
                    "nz" if index in (3, 4, 5) else "nd",
                )
                for index, value in enumerate(args)
            ]
            canonical, specs = _mla_dynamic_contract(descriptors, config)
            layout = AttentionWorkspaceLayout(
                16,
                self.heads,
                640,
                1,
                128,
                strategy,
                grid=32,
                dynamic_shapes=True,
            )
            owner = MegaMlaOp(heads=self.heads, grid=32, dynamic_shapes=False)
            owner.kernel = MegaMlaKernel(
                640,
                128,
                128,
                tokens=16,
                heads=self.heads,
                grid=32,
                cmp_decode_strategy=strategy,
                workspace_layout=layout,
                mla_batch_consistency=consistency,
                dynamic_shapes=True,
            )
            owner.kernel.sequence_filter = AttentionSequenceFilter(
                canonical, 128, 128, 512
            )
            owner.kernel.sequence_filter.dynamic_shapes = True
            self.kernel = owner.kernel
            entry = (
                owner._launch_mega_mla_with_metadata
                if canonical.extended_abi
                else owner._launch_mega_mla_with_seqlens
                if len(args) >= 31
                else owner._launch_mega_mla
            )
            compiled = _dsl.compile(entry, *specs)
            self._compiled_launches[key] = compiled
        return compiled(*args, batch, self.grid)

    @host
    def _launch_mega_mla(
        self,
        hidden_states,
        query_norm_weight,
        kv_norm_weight,
        query_down_proj_weight,
        kv_proj_weight,
        query_up_proj_weight,
        query_down_proj_scale,
        kv_proj_scale,
        query_up_proj_scale,
        k_cache,
        extra_k_cache,
        indices_in_kvcache,
        extra_indices_in_kvcache,
        attn_sink,
        rope_cos,
        rope_sin,
        window_cache_slots,
        block_table,
        extra_block_table,
        topk_length,
        extra_topk_length,
        out,
        workspace,
        workspace_bf16,
        workspace_fp8,
        workspace_e8m0,
        workspace_int32,
        hidden_states_scale: Tensor = None,
        batch_count=1,
        aic_cores=32,
    ):
        self.kernel.mega_mla[aic_cores if self.kernel.dynamic_shapes else self.grid](
            hidden_states,
            query_norm_weight,
            kv_norm_weight,
            query_down_proj_weight,
            kv_proj_weight,
            query_up_proj_weight,
            query_down_proj_scale,
            kv_proj_scale,
            query_up_proj_scale,
            k_cache,
            extra_k_cache,
            indices_in_kvcache,
            extra_indices_in_kvcache,
            attn_sink,
            rope_cos,
            rope_sin,
            window_cache_slots,
            block_table,
            extra_block_table,
            topk_length,
            extra_topk_length,
            out,
            workspace,
            workspace_bf16,
            workspace_fp8,
            workspace_e8m0,
            workspace_int32,
            hidden_states_scale,
            batch_count,
        )

    @host
    def _launch_mega_mla_with_seqlens(
        self,
        hidden_states,
        query_norm_weight,
        kv_norm_weight,
        query_down_proj_weight,
        kv_proj_weight,
        query_up_proj_weight,
        query_down_proj_scale,
        kv_proj_scale,
        query_up_proj_scale,
        k_cache,
        extra_k_cache,
        indices_in_kvcache,
        extra_indices_in_kvcache,
        attn_sink,
        rope_cos,
        rope_sin,
        window_cache_slots,
        block_table,
        extra_block_table,
        topk_length,
        extra_topk_length,
        out,
        workspace,
        workspace_bf16,
        workspace_fp8,
        workspace_e8m0,
        workspace_int32,
        cu_seqlens_qo,
        seqused_q,
        cache_seqlens,
        extra_cache_seqlens,
        hidden_states_scale: Tensor = None,
        batch_count=1,
        aic_cores=32,
    ):
        self.kernel.mega_mla_with_seqlens[
            aic_cores if self.kernel.dynamic_shapes else self.grid
        ](
            hidden_states,
            query_norm_weight,
            kv_norm_weight,
            query_down_proj_weight,
            kv_proj_weight,
            query_up_proj_weight,
            query_down_proj_scale,
            kv_proj_scale,
            query_up_proj_scale,
            k_cache,
            extra_k_cache,
            indices_in_kvcache,
            extra_indices_in_kvcache,
            attn_sink,
            rope_cos,
            rope_sin,
            window_cache_slots,
            block_table,
            extra_block_table,
            topk_length,
            extra_topk_length,
            out,
            workspace,
            workspace_bf16,
            workspace_fp8,
            workspace_e8m0,
            workspace_int32,
            cu_seqlens_qo,
            seqused_q,
            cache_seqlens,
            extra_cache_seqlens,
            hidden_states_scale,
            batch_count,
        )

    @host
    def _launch_mega_mla_with_metadata(
        self,
        hidden_states,
        query_norm_weight,
        kv_norm_weight,
        query_down_proj_weight,
        kv_proj_weight,
        query_up_proj_weight,
        query_down_proj_scale,
        kv_proj_scale,
        query_up_proj_scale,
        k_cache,
        extra_k_cache,
        indices_in_kvcache,
        extra_indices_in_kvcache,
        attn_sink,
        rope_cos,
        rope_sin,
        window_cache_slots,
        block_table,
        extra_block_table,
        topk_length,
        extra_topk_length,
        out,
        workspace,
        workspace_bf16,
        workspace_fp8,
        workspace_e8m0,
        workspace_int32,
        cu_seqlens_qo,
        seqused_q,
        cache_seqlens,
        extra_cache_seqlens,
        query_metadata,
        hidden_states_scale: Tensor = None,
        batch_count=1,
        aic_cores=32,
    ):
        self.kernel.mega_mla_with_metadata[
            aic_cores if self.kernel.dynamic_shapes else self.grid
        ](
            hidden_states,
            query_norm_weight,
            kv_norm_weight,
            query_down_proj_weight,
            kv_proj_weight,
            query_up_proj_weight,
            query_down_proj_scale,
            kv_proj_scale,
            query_up_proj_scale,
            k_cache,
            extra_k_cache,
            indices_in_kvcache,
            extra_indices_in_kvcache,
            attn_sink,
            rope_cos,
            rope_sin,
            window_cache_slots,
            block_table,
            extra_block_table,
            topk_length,
            extra_topk_length,
            out,
            workspace,
            workspace_bf16,
            workspace_fp8,
            workspace_e8m0,
            workspace_int32,
            cu_seqlens_qo,
            seqused_q,
            cache_seqlens,
            extra_cache_seqlens,
            query_metadata,
            hidden_states_scale,
            batch_count,
        )


# Compatibility alias for existing four-operator wheel callers.
MegaL4CubeOp = MegaMlaOp


_FUNCTION_STATE = threading.local()


def _function_context(hidden_states, grid):
    import torch

    if hidden_states.device.type != "npu":
        raise ValueError("mega_mla requires NPU tensors")
    stream = torch.npu.current_stream(hidden_states.device)
    if grid is None:
        grid = available_aic_count(hidden_states.device)
    return hidden_states.device, stream, grid


def clear_caches():
    """Release this thread's compiled launchers after their streams finish.

    Dispose captured graphs using these launchers before clearing the cache.
    """
    launchers = getattr(_FUNCTION_STATE, "launchers", None)
    if launchers:
        streams = {key[:2]: stream for key, (stream, _) in launchers.items()}
        for stream in streams.values():
            stream.synchronize()
        launchers.clear()
    programs = getattr(_FUNCTION_STATE, "programs", None)
    if programs is not None:
        programs.clear()


def mega_mla(
    hidden_states,
    query_norm_weight,
    kv_norm_weight,
    query_down_proj_weight,
    kv_proj_weight,
    query_up_proj_weight,
    query_down_proj_scale,
    kv_proj_scale,
    query_up_proj_scale,
    k_cache,
    extra_k_cache,
    indices_in_kvcache,
    extra_indices_in_kvcache,
    attn_sink,
    rope_cos,
    rope_sin,
    window_cache_slots,
    *,
    out=None,
    workspace=None,
    topk_length=None,
    extra_topk_length=None,
    block_table=None,
    extra_block_table=None,
    cu_seqlens_qo=None,
    seqused_q=None,
    cache_seqlens=None,
    extra_cache_seqlens=None,
    sequence_metadata=None,
    return_sequence_metadata=False,
    hidden_states_scale=None,
    grid=None,
    cmp_decode_strategy="auto",
    dynamic_shapes=True,
):
    """Return BF16 [T,H,512] attention and update the window cache in place.

    Infer H, page size and index widths from the input tensors. An omitted grid
    uses the current stream's AIC/AIV pairing limit. Other input/metadata contracts match
    MegaMlaOp.run. Only compiled launchers are cached; workspace storage is
    caller-owned or temporary and is not retained after the call. Values and
    addresses are read anew. Each call without out returns independent storage.
    Warm up fixed schemas before graph capture or device profiling.
    """
    import torch

    inputs = (
        hidden_states,
        query_norm_weight,
        kv_norm_weight,
        query_down_proj_weight,
        kv_proj_weight,
        query_up_proj_weight,
        query_down_proj_scale,
        kv_proj_scale,
        query_up_proj_scale,
        k_cache,
        extra_k_cache,
        indices_in_kvcache,
        extra_indices_in_kvcache,
        attn_sink,
        rope_cos,
        rope_sin,
        window_cache_slots,
    )
    if any(not isinstance(value, torch.Tensor) for value in inputs):
        raise ValueError("all business inputs must be torch tensors")
    for name, value, rank in (
        ("hidden_states", hidden_states, 2),
        ("k_cache", k_cache, 4),
        ("extra_k_cache", extra_k_cache, 4),
        ("indices_in_kvcache", indices_in_kvcache, 2),
        ("extra_indices_in_kvcache", extra_indices_in_kvcache, 2),
        ("attn_sink", attn_sink, 2),
    ):
        if value.ndim != rank:
            raise ValueError(f"{name} must have rank {rank}")
    heads = validate_query_heads(int(attn_sink.shape[1]))
    if cmp_decode_strategy not in COMPRESSED_DECODE_STRATEGIES:
        raise ValueError("cmp_decode_strategy must be auto, predecode or indexed")
    if not isinstance(dynamic_shapes, bool):
        raise ValueError("dynamic_shapes must be bool")
    if not isinstance(return_sequence_metadata, bool):
        raise ValueError("return_sequence_metadata must be bool")
    if sequence_metadata is not None and not isinstance(
        sequence_metadata, AttentionSequenceMetadata
    ):
        raise ValueError(
            "sequence_metadata must be an AttentionSequenceMetadata result"
        )
    options = dict(
        out=out,
        workspace=workspace,
        topk_length=topk_length,
        extra_topk_length=extra_topk_length,
        block_table=block_table,
        extra_block_table=extra_block_table,
        cu_seqlens_qo=cu_seqlens_qo,
        seqused_q=seqused_q,
        cache_seqlens=cache_seqlens,
        extra_cache_seqlens=extra_cache_seqlens,
        hidden_states_scale=hidden_states_scale,
    )
    for name, value in options.items():
        if value is not None and not isinstance(value, torch.Tensor):
            raise ValueError(f"{name} must be a torch tensor or None")
    device, stream, grid = _function_context(hidden_states, grid)
    page_size, win_len = int(k_cache.shape[1]), int(indices_in_kvcache.shape[1])
    validate_attention_geometry(
        k=win_len + int(extra_indices_in_kvcache.shape[1]),
        page_size=page_size,
        win_len=win_len,
        grid=grid,
        tokens=int(hidden_states.shape[0]),
    )
    key = (
        device,
        int(stream.npu_stream),
        grid,
        cmp_decode_strategy,
        dynamic_shapes,
        heads,
        # Dynamic launchers refresh these fields from the current inputs.
        None if dynamic_shapes else (page_size, win_len),
    )
    launchers = getattr(_FUNCTION_STATE, "launchers", None)
    if launchers is None:
        launchers = _FUNCTION_STATE.launchers = {}
    cached = launchers.get(key)
    launcher = (
        cached[1]
        if cached is not None
        else MegaMlaOp(
            page_size=page_size,
            win_len=win_len,
            grid=grid,
            heads=heads,
            cmp_decode_strategy=cmp_decode_strategy,
            dynamic_shapes=dynamic_shapes,
        )
    )
    if cached is None:
        programs = getattr(_FUNCTION_STATE, "programs", None)
        if programs is None:
            programs = _FUNCTION_STATE.programs = {}
        # Programs bind runtime tensor arguments. A warmed specialization can launch during capture
        # on another stream without compiling inside the capture region.
        launcher._compiled_launches = programs.setdefault(device, {})
    with torch.npu.device(device):
        result = launcher.run(
            *inputs,
            **options,
            sequence_metadata=sequence_metadata,
            return_sequence_metadata=return_sequence_metadata,
        )
    if cached is None:
        # Keep the stream alive for safe compiled-program cache cleanup.
        launchers[key] = (stream, launcher)
    return result
