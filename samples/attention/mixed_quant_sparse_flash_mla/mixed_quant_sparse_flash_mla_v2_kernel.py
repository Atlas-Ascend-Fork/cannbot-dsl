# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Gather FA for Decode source layers. Reuse the Mega MLA online softmax pipeline."""

import cannbotdsl as cbd
from cannbotdsl import Tensor, dtypes, host, is_aic, jit, kernel
from cannbotdsl.ops.memcpy import mem_copy

if not __package__:
    from sparse_mla_attention import MqsmlaKernel, SparseMlaAttention
elif __package__.endswith(".mixed_quant_sparse_flash_mla"):
    from ..mega_mla.impl.sparse_mla_attention import MqsmlaKernel, SparseMlaAttention
elif __package__ == "mixed_quant_sparse_flash_mla":
    from mega_mla.impl.sparse_mla_attention import MqsmlaKernel, SparseMlaAttention
else:
    # Standalone Native exports stage the shared pipeline alongside this module.
    from .sparse_mla_attention import MqsmlaKernel, SparseMlaAttention


class GatherAttention(SparseMlaAttention):
    @jit
    def _ori_valid_w(self, token):
        return dtypes.int64(self._win_lengths[token])

    @jit
    def _cmp_topk_len(self, token):
        return dtypes.int64(self._cmp_lengths[token])

    @jit
    def _load_rows(self, slot, cache, indices, token, start, first, valid, width):
        # Fill masked lanes from the last real row, never from a padding index.
        for row in range(32):
            col = start + min(first + row, valid - 1)
            physical = dtypes.int64(indices[token, col])
            page = physical // cache.shape[1]
            offset = physical % cache.shape[1]
            row_end = row + 1
            page_end = page + 1
            offset_end = offset + 1
            mem_copy(
                slot[row:row_end, 0:width],
                cache[page:page_end, offset:offset_end, 0:width].view(1, width),
            )

    @jit
    def gather_quantized(self, m_seq, n, half, actual_n, ori_tiles):
        slot = self.ch_batch_bytes.next_write()
        token = self._m_idx(m_seq)
        first = (half * 2 + self.subblock_idx) * 32
        if n >= ori_tiles:
            start = (n - ori_tiles) * 128
            self._load_rows(
                slot, self._cmp, self._ci, token, start, first, actual_n, 320
            )
            # Publish the original packed record (including its BF16 scales)
            # from the same UB slot used by the following FP4 decode.
            if cbd.const_expr(self._gathered is not None):
                if first < actual_n:
                    count = min(32, actual_n - first)
                    col = start + first
                    token_end = token + 1
                    col_end = col + count
                    mem_copy(
                        self._gathered[token:token_end, col:col_end, 0:320].view(
                            count, 320
                        ),
                        slot[0:count, 0:320],
                    )
        else:
            self._load_rows(
                slot, self._win, self._wi, token, n * 128, first, actual_n, 544
            )

    @jit
    def stage_softmax(
        self, tick, m_seq, n, is_first, job, is_last, score, p_l1_write, actual_n
    ):
        # Both routes have been compacted. Only the last tile needs a tail mask.
        MqsmlaKernel.stage_softmax(
            self,
            tick,
            m_seq,
            n,
            is_first,
            job,
            is_last,
            score,
            p_l1_write,
            actual_n,
            None,
        )

    @jit
    def run_source(self, q, win, cmp, wi, ci, wl, cl, sink, out, gathered, scale):
        tokens, grid = q.shape[0], cbd.get_block_num()
        heads = self.tile_cube_m
        self._q = q.view(tokens * heads, 512)
        self._out = out.view(tokens * heads, 512)
        self._win, self._cmp = win, cmp
        self._wi, self._ci = wi, ci
        self._win_lengths, self._cmp_lengths = wl, cl
        self._gathered, self._sinks = gathered, sink.view(1, heads)
        self._scale = scale
        self._s2_start = dtypes.int64(0)
        rows, tail = tokens // grid, tokens % grid
        self._m_start = self.block_idx * rows + min(self.block_idx, tail)
        count = dtypes.int64(rows + (1 if self.block_idx < tail else 0))
        self._setup_main_ub()
        if is_aic():
            self.pipeline_cube(count, dtypes.int64(0))
        else:
            self.pipeline_vector(count, dtypes.int64(0))


class GatherProgram:
    def __init__(self, heads):
        self.heads = heads

    @kernel
    def gather_fa(
        self,
        q: Tensor,
        win: Tensor,
        cmp: Tensor,
        wi: Tensor,
        ci: Tensor,
        wl: Tensor,
        cl: Tensor,
        sink: Tensor,
        out: Tensor,
        gathered: Tensor,
        scale: dtypes.float32,
    ):
        attention = GatherAttention(self.heads, self.heads // 2, 128, True)
        attention.run_source(q, win, cmp, wi, ci, wl, cl, sink, out, gathered, scale)

    @host
    def run(
        self, q, win, cmp, wi, ci, wl, cl, sink, out, gathered: Tensor, scale, grid
    ):
        self.gather_fa[grid](q, win, cmp, wi, ci, wl, cl, sink, out, gathered, scale)


def compile_gather(heads, export_gathered=True):
    """Specialize the dynamic signature by head count and optional KV output."""
    t = cbd.Dim("T", min=1)
    kw, kc = cbd.Dim("Kw", min=1), cbd.Dim("Kc", min=1)

    def cache(name, width):
        pages = cbd.Dim(name + "Pages", min=1)
        rows = cbd.Dim(name + "Rows", min=1)
        stride = cbd.Dim(name + "Stride", min=1)
        return cbd.TensorSpec(
            (pages, rows, width), dtypes.uint8, stride=(stride, width, 1)
        )

    query = cbd.TensorSpec((t, heads, 512), dtypes.bfloat16)
    lengths = cbd.TensorSpec((t,), dtypes.int32)
    return cbd.compile(
        GatherProgram(heads).run,
        query,
        cache("Win", 544),
        cache("Cmp", 320),
        cbd.TensorSpec((t, kw), dtypes.int32),
        cbd.TensorSpec((t, kc), dtypes.int32),
        lengths,
        lengths,
        cbd.TensorSpec((heads,), dtypes.float32),
        query,
        cbd.TensorSpec((t, kc, 320), dtypes.uint8) if export_gathered else None,
        dtypes.float32,
        dtypes.int32,
    )


@cbd.aot.export("mqsmla_v2")
def export_mqsmla_v2():
    for heads in (8, 16, 64):
        for export_gathered in (True, False):
            compile_gather(heads, export_gathered).close()
