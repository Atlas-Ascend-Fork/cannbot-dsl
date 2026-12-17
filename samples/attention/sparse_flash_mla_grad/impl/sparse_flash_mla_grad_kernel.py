# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Sparse Flash MLA backward 的设备实现与 host 启动器。

每个 Cube block 处理一个 token 的 64-head 分组。KV 和 L0 操作数使用双槽 RingBuffer，
当前 tile 的 softmax 反传与 dQ/dKV 和下一 tile 的 KV 加载、QK/dOutK 重叠执行。
P/dS 经 GM 交换区在 Vector 与 Cube 之间传递，dQ、dKV 和 dSinks 使用 FP32 工作区保存累加结果。
"""

# fmt: off

import cannbotdsl as cbd
import cannbotdsl.reg as reg

from .._constants import D, KV_TILE, MASK_BAND, MASK_CAUSAL, METADATA_CORE_MAX_NUM, METADATA_FIELDS, QUERY_TILE

D_TILE = 128
D_TILES = D // D_TILE
F32_VL = 64


@cbd.kernel
class SparseFlashMlaGradKernel:
    """按 token/head-group 调度 SWA、CFA 和稀疏注意力的反向流水。"""

    def __init__(self, n1, has_ori, has_cmp, ori_sparse, cmp_sparse, use_sinks, dtype):
        self.n1 = n1
        # 每次设备启动只处理一个 64-head group；n128 由 Python Host 调用两次。
        # SDK 0.8.5 下直接以 token 为循环变量会使部分稀疏模板触发 EZ6303，保留任务到分组的映射。
        self.head_groups = 1
        self.has_ori = has_ori
        self.has_cmp = has_cmp
        self.ori_sparse = ori_sparse
        self.cmp_sparse = cmp_sparse
        self.use_sinks = use_sinks
        self.dtype = dtype

        self.l1_q = cbd.Buffer(cbd.MemLoc.L1, dtype, cbd.make_layout((QUERY_TILE, D)))
        self.l1_dy = cbd.Buffer(cbd.MemLoc.L1, dtype, cbd.make_layout((QUERY_TILE, D)))
        self.l1_kv = cbd.RingBuffer(cbd.MemLoc.L1, dtype, cbd.make_layout((KV_TILE, D)), depth=2)
        self.l1_ds = cbd.Buffer(cbd.MemLoc.L1, dtype, cbd.make_layout((QUERY_TILE, KV_TILE)))
        self.l1_p_t = cbd.Buffer(cbd.MemLoc.L1, dtype, cbd.make_layout((KV_TILE, QUERY_TILE)))
        self.l1_ds_t = cbd.Buffer(cbd.MemLoc.L1, dtype, cbd.make_layout((KV_TILE, QUERY_TILE)))

        self.l0a = cbd.RingBuffer(cbd.MemLoc.L0A, dtype, cbd.make_layout((QUERY_TILE, D_TILE)), depth=2)
        self.l0b = cbd.RingBuffer(cbd.MemLoc.L0B, dtype, cbd.make_layout((QUERY_TILE, D_TILE)), depth=2)
        self.l0c_score = cbd.Buffer(cbd.MemLoc.L0C, cbd.dtypes.float32, cbd.make_layout((QUERY_TILE, KV_TILE)))
        self.l0c_dp = cbd.Buffer(cbd.MemLoc.L0C, cbd.dtypes.float32, cbd.make_layout((QUERY_TILE, KV_TILE)))
        self.l0c_dq = cbd.Buffer(cbd.MemLoc.L0C, cbd.dtypes.float32, cbd.make_layout((QUERY_TILE, D)))
        self.l0c_dk = cbd.RingBuffer(cbd.MemLoc.L0C, cbd.dtypes.float32, cbd.make_layout((KV_TILE, D_TILE)), depth=2)
        self.l0c_dv = cbd.Buffer(cbd.MemLoc.L0C, cbd.dtypes.float32, cbd.make_layout((KV_TILE, D_TILE)))

        self.ub_dy = cbd.Buffer(cbd.MemLoc.UB, dtype, cbd.make_layout((QUERY_TILE, D)))
        self.ub_out = cbd.Buffer(cbd.MemLoc.UB, dtype, cbd.make_layout((QUERY_TILE, D)))
        self.ub_score = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.float32, cbd.make_layout((QUERY_TILE, KV_TILE)))
        self.ub_dp = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.float32, cbd.make_layout((QUERY_TILE, KV_TILE)))
        self.ub_p = cbd.Buffer(cbd.MemLoc.UB, dtype, cbd.make_layout((QUERY_TILE, KV_TILE)))
        self.ub_ds = cbd.Buffer(cbd.MemLoc.UB, dtype, cbd.make_layout((QUERY_TILE, KV_TILE)))
        self.ub_dk = cbd.RingBuffer(cbd.MemLoc.UB, cbd.dtypes.float32, cbd.make_layout((KV_TILE, D_TILE)), depth=1)
        self.ub_dv = cbd.RingBuffer(cbd.MemLoc.UB, cbd.dtypes.float32, cbd.make_layout((KV_TILE, D_TILE)), depth=1)
        self.ub_delta = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.float32, cbd.make_layout((QUERY_TILE,)))
        self.ub_lse = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.float32, cbd.make_layout((QUERY_TILE,)))
        self.ub_sinks = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.float32, cbd.make_layout((QUERY_TILE,)))
        self.ub_dsinks = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.float32, cbd.make_layout((QUERY_TILE,)))
        self.ub_l1norm = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.float32, cbd.make_layout((KV_TILE,)))

    def __call__(self, gm_dq, gm_dori, gm_dcmp, gm_dsinks, gm_ori_l1, gm_cmp_l1, gm_q, gm_dout, gm_out, gm_lse,
                 gm_ori_kv, gm_cmp_kv, gm_ori_indices, gm_cmp_indices, gm_cu_q, gm_cu_ori, gm_cu_cmp, gm_seq_q,
                 gm_seq_ori, gm_seq_cmp, gm_residual, gm_ori_topk, gm_cmp_topk, gm_sinks, gm_metadata, p_work, ds_work,
                 scale: cbd.dtypes.float32, ratio: cbd.dtypes.int64, q_size: cbd.dtypes.int64,
                 s2_capacity: cbd.dtypes.int64, s3_capacity: cbd.dtypes.int64, batch_count: cbd.dtypes.int64,
                 inv_head_count: cbd.dtypes.float32, ori_mask: cbd.dtypes.int64, cmp_mask: cbd.dtypes.int64,
                 win_left: cbd.dtypes.int64, win_right: cbd.dtypes.int64, has_seq_q: cbd.dtypes.int64,
                 has_seq_ori: cbd.dtypes.int64, has_seq_cmp: cbd.dtypes.int64,
                 has_ori_topk: cbd.dtypes.int64, has_cmp_topk: cbd.dtypes.int64):
        """执行完整反向流水，对外张量均为一维或二维展开后的 GM 视图。"""
        cbd.ops.cube.set_mmad_direction("m")
        cbd.BlockSync("block_cube_to_vec0", flag_id=10).arrive(cbd.PIPE.MTE2)
        cbd.BlockSync("block_cube_to_vec1", flag_id=12).arrive(cbd.PIPE.MTE2)
        # metadata 的逻辑核数可与当前流配额不同，每个调度槽只归一个实际 block 消费。
        for slot in range(cbd.get_block_idx(), METADATA_CORE_MAX_NUM, cbd.get_block_num()):
            task_begin, task_end = self._task_range(gm_metadata, slot)
            for task in range(task_begin, task_end):
                token = task // self.head_groups
                head_group = task % self.head_groups
                head_start = head_group * QUERY_TILE
                batch, s1_idx, used_q = self._query_info(token, q_size, batch_count, gm_cu_q, gm_seq_q, has_seq_q)
                if s1_idx < used_q:
                    q_offset = self._load_query(token, head_start, gm_q, gm_dout, gm_out, gm_lse, gm_sinks)

                    ori_base, ori_start, ori_count = self._ori_visible_range(
                        batch, token, s1_idx, used_q, q_size, s2_capacity, ori_mask, win_left, win_right,
                        gm_cu_ori, gm_seq_ori, gm_ori_indices, gm_ori_topk, has_seq_ori, has_ori_topk)
                    cmp_base, cmp_count = self._cmp_visible_range(
                        batch, token, s1_idx, used_q, q_size, s3_capacity, ratio, cmp_mask,
                        gm_cu_cmp, gm_seq_cmp, gm_residual, gm_cmp_indices, gm_cmp_topk, has_seq_cmp, has_cmp_topk)
                    self._process_task_tiles(token, q_offset, head_start, ori_base, ori_start, ori_count, cmp_base,
                                             cmp_count, scale, inv_head_count, gm_ori_kv, gm_cmp_kv, gm_ori_indices,
                                             gm_cmp_indices, gm_ori_l1, gm_cmp_l1, p_work, ds_work, gm_dq, gm_dori,
                                             gm_dcmp, gm_dsinks)

    @cbd.jit
    def _mm_qk(self, lhs, dst, actual_n, kv_l1):
        """沿 D 轴分块计算 QK 或 dOutK，L0 操作数双槽轮转以重叠搬运和矩阵乘。"""
        for d_idx in cbd.range_constexpr(D_TILES):
            lhs_part = cbd.tile_slice(lhs, (QUERY_TILE, D_TILE), (0, d_idx))
            kv_part = cbd.tile_slice(kv_l1, (KV_TILE, D_TILE), (0, d_idx))
            kv_valid = cbd.from_tensor(kv_part, layout=cbd.make_layout((actual_n, D_TILE)),
                                       physical_layout=kv_part.physical_layout)
            l0a = self.l0a.next_write()
            l0b = cbd.from_tensor(self.l0b.next_write(), layout=cbd.make_layout((actual_n, D_TILE)))
            cbd.mem_copy(l0a, lhs_part)
            cbd.mem_copy(l0b, kv_valid)
            result = cbd.from_tensor(dst, layout=cbd.make_layout((QUERY_TILE, actual_n)))
            cbd.matmul(result, l0a, l0b, init=(d_idx == 0))

    @cbd.jit
    def _store_scores(self, actual_n):
        """将 score 和 dP 从 L0C 搬到 UB，保留固定物理行跨度并裁剪有效列。"""
        score_view = cbd.from_tensor(self.ub_score, layout=cbd.make_layout((QUERY_TILE, actual_n),
                                                                          stride=(KV_TILE, 1)))
        dp_view = cbd.from_tensor(self.ub_dp, layout=cbd.make_layout((QUERY_TILE, actual_n), stride=(KV_TILE, 1)))
        cbd.mem_copy(score_view, cbd.from_tensor(self.l0c_score, layout=cbd.make_layout((QUERY_TILE, actual_n))))
        cbd.mem_copy(dp_view, cbd.from_tensor(self.l0c_dp, layout=cbd.make_layout((QUERY_TILE, actual_n))))

    @cbd.jit
    def _compute_delta(self):
        """逐 query head 计算 delta = sum(dOut * out)，全程使用 FP32 累加。"""
        with cbd.vf(mode="simd"):
            full, _ = reg.update_mask(F32_VL, elem_bits=32)
            for row in cbd.range_constexpr(QUERY_TILE):
                acc = reg.vdups(0.0, cbd.dtypes.float32, mask=full)
                for d_offset in cbd.range_constexpr(0, D, F32_VL):
                    dy = reg.vcast(reg.vload_unpack(self.ub_dy, row * D + d_offset,
                                                    unpack_mode=reg.UnpackMode.B16_TO_B32),
                                   cbd.dtypes.float32, mask=full)
                    out = reg.vcast(reg.vload_unpack(self.ub_out, row * D + d_offset,
                                                     unpack_mode=reg.UnpackMode.B16_TO_B32),
                                    cbd.dtypes.float32, mask=full)
                    acc = reg.vmadd(dy, out, acc, mask=full)
                reg.vstore_first(self.ub_delta, row, reg.vreduce_sum(acc, mask=full))

    @cbd.jit
    def _init_task(self):
        """清零当前 head-group 的 dSinks 向量累加器。"""
        with cbd.vf(mode="simd"):
            full32, _ = reg.update_mask(F32_VL, elem_bits=32)
            zero = reg.vdups(0.0, cbd.dtypes.float32, mask=full32)
            reg.vstore(self.ub_dsinks, 0, zero, full32)

    @cbd.jit
    def _make_p_ds(self, actual_n, scale, inv_head_count, write_l1, p_work, ds_work):
        """由 score/dP 生成 P 和 dS，并累计 dSinks 与稀疏 softmax L1Norm。

        信号 10 表示配对 Cube 已消费上一轮的 GM 交换槽；P/dS 经 MTE3 完整写出后，
        信号 9 通知 Cube 读取。actual_n 限定有效列，物理行跨度固定为 KV_TILE。
        """
        cbd.BlockSync("block_cube_to_vec0", flag_id=10).wait(cbd.PIPE.MTE3)
        with cbd.vf(mode="simd"):
            full32, _ = reg.update_mask(F32_VL, elem_bits=32)
            valid32, _ = reg.update_mask(actual_n, elem_bits=32)
            l1_acc = reg.vdups(0.0, cbd.dtypes.float32, mask=full32)
            for row in cbd.range_constexpr(QUERY_TILE):
                offset = row * KV_TILE
                lse = reg.vload_broadcast(self.ub_lse, row)
                score = reg.vmuls(reg.vload(self.ub_score, offset), scale, mask=valid32)
                p = reg.vexp_sub(score, lse, mask=valid32)
                dp = reg.vload(self.ub_dp, offset)
                delta = reg.vload_broadcast(self.ub_delta, row)
                ds = reg.vmul(p, reg.vsub(dp, delta, mask=valid32), mask=valid32)
                p16 = reg.vcast(p, self.dtype, mask=valid32)
                ds16 = reg.vcast(ds, self.dtype, mask=valid32)
                reg.vstore_pack(self.ub_p, offset, p16, valid32, pack_mode=reg.PackMode.B32_TO_B16)
                reg.vstore_pack(self.ub_ds, offset, ds16, valid32, pack_mode=reg.PackMode.B32_TO_B16)
                if cbd.const_expr(self.use_sinks):
                    sink = reg.vload_broadcast(self.ub_sinks, row)
                    sink_p = reg.vexp_sub(sink, lse, mask=full32)
                    dp_sum = reg.vreduce_sum(reg.vmul(p, dp, mask=valid32), mask=valid32)
                    contribution = reg.vmul(dp_sum, sink_p, mask=full32)
                    old = reg.vload_broadcast(self.ub_dsinks, row)
                    reg.vstore_first(self.ub_dsinks, row, reg.vsub(old, contribution, mask=full32))
                if cbd.const_expr(write_l1):
                    l1_acc = reg.vadd(l1_acc, p, mask=full32)
            if cbd.const_expr(write_l1):
                reg.vstore(self.ub_l1norm, 0, reg.vmuls(l1_acc, inv_head_count, mask=full32), valid32)
            reg.vmem_bar("vst_vld")
        block = cbd.get_block_idx()
        cbd.mem_copy(p_work[block * QUERY_TILE:(block + 1) * QUERY_TILE, None], self.ub_p)
        cbd.mem_copy(ds_work[block * QUERY_TILE:(block + 1) * QUERY_TILE, None], self.ub_ds)
        cbd.BlockSync("block_vec0_to_cube", flag_id=9).arrive(cbd.PIPE.MTE3)

    @cbd.jit
    def _mm_dq(self, actual_n, d_idx, first_tile, kv_l1):
        """计算 dS * KV 的一个 D 分块，并跨 KV tile 累加到 L0C dQ。"""
        ds = cbd.from_tensor(self.l1_ds, layout=cbd.make_layout((QUERY_TILE, actual_n)),
                             physical_layout=self.l1_ds.physical_layout)
        l0a = cbd.from_tensor(self.l0a.next_write(), layout=cbd.make_layout((QUERY_TILE, actual_n)))
        cbd.mem_copy(l0a, ds)
        kv_part = cbd.tile_slice(kv_l1, (KV_TILE, D_TILE), (0, d_idx))
        kv_valid = cbd.from_tensor(kv_part, layout=cbd.make_layout((actual_n, D_TILE)),
                                   physical_layout=kv_part.physical_layout)
        l0b = cbd.from_tensor(self.l0b.next_write(), layout=cbd.make_layout((actual_n, D_TILE)), data_format="zn")
        cbd.mem_copy(l0b, kv_valid)
        dq_part = cbd.tile_slice(self.l0c_dq, (QUERY_TILE, D_TILE), (0, d_idx))
        cbd.matmul(dq_part, l0a, l0b, init=first_tile)

    @cbd.jit
    def _mm_dkv(self, actual_n, d_idx):
        """计算 dS^T * Q 和 P^T * dOut 的一个 D 分块。"""
        ds = cbd.from_tensor(self.l1_ds_t, layout=cbd.make_layout((actual_n, QUERY_TILE)),
                             physical_layout=self.l1_ds_t.physical_layout)
        p = cbd.from_tensor(self.l1_p_t, layout=cbd.make_layout((actual_n, QUERY_TILE)),
                            physical_layout=self.l1_p_t.physical_layout)
        q_part = cbd.tile_slice(self.l1_q, (QUERY_TILE, D_TILE), (0, d_idx))
        dy_part = cbd.tile_slice(self.l1_dy, (QUERY_TILE, D_TILE), (0, d_idx))
        l0a_dk = cbd.from_tensor(self.l0a.next_write(), layout=cbd.make_layout((actual_n, QUERY_TILE)))
        l0b_dk = cbd.from_tensor(self.l0b.next_write(), layout=cbd.make_layout((D_TILE, QUERY_TILE)))
        l0a_dv = cbd.from_tensor(self.l0a.next_write(), layout=cbd.make_layout((actual_n, QUERY_TILE)))
        l0b_dv = cbd.from_tensor(self.l0b.next_write(), layout=cbd.make_layout((D_TILE, QUERY_TILE)))
        dk = cbd.from_tensor(self.l0c_dk.next_write(), layout=cbd.make_layout((actual_n, D_TILE)))
        dv = cbd.from_tensor(self.l0c_dv, layout=cbd.make_layout((actual_n, D_TILE)))
        cbd.mem_copy(l0a_dk, ds)
        cbd.mem_copy(l0b_dk, q_part.permute(1, 0))
        dk = cbd.matmul(dk, l0a_dk, l0b_dk, init=True)
        cbd.mem_copy(l0a_dv, p)
        cbd.mem_copy(l0b_dv, dy_part.permute(1, 0))
        dv = cbd.matmul(dv, l0a_dv, l0b_dv, init=True)
        return dk, dv

    @cbd.jit
    def _prepare_sparse_dkv(self, actual_n, scale, dk, dv):
        """稀疏路径在 UB RingBuffer 槽合并 scale * dK + dV，再逐行执行原子 scatter。"""
        ub_dk = self.ub_dk.next_write()
        ub_dv = self.ub_dv.next_write()
        score = cbd.from_tensor(ub_dk, layout=cbd.make_layout((actual_n, D_TILE), stride=(D_TILE, 1)))
        dp = cbd.from_tensor(ub_dv, layout=cbd.make_layout((actual_n, D_TILE), stride=(D_TILE, 1)))
        cbd.mem_copy(score, dk)
        cbd.mem_copy(dp, dv)
        with cbd.vf(mode="simd"):
            full, _ = reg.update_mask(F32_VL, elem_bits=32)
            scale_vec = reg.vdups(scale, cbd.dtypes.float32, mask=full)
            for row in range(actual_n):
                for col in cbd.range_constexpr(0, D_TILE, F32_VL):
                    offset = row * D_TILE + col
                    value = reg.vmadd(reg.vload(ub_dk, offset), scale_vec,
                                      reg.vload(ub_dv, offset), mask=full)
                    reg.vstore(ub_dk, offset, value, full)
            reg.vmem_bar("vst_vld")
        return ub_dk

    @cbd.jit
    def _scatter_dense(self, dst, base, start, actual_n, d_idx, source, source_scale):
        """从 L0C 直接原子写 GM，避免 dK/dV 经过 UB 做额外合并。"""
        rows = dst[base + start:base + start + actual_n, None]
        target = cbd.from_tensor(rows, layout=cbd.make_layout((actual_n, D_TILE), stride=(D, 1)),
                                 offset=d_idx * D_TILE * 4)
        source = source.convert(cbd.dtypes.float32, scale=source_scale)
        cbd.mem_copy(target, source, options=cbd.copy_options(atomic_add=True))

    @cbd.jit
    def _scatter_dense_ub(self, dst, base, start, actual_n, d_idx, source):
        """混合稀疏路径从已合并的 UB 槽连续写回稠密 dKV。"""
        rows = dst[base + start:base + start + actual_n, None]
        target = cbd.from_tensor(rows, layout=cbd.make_layout((actual_n, D_TILE), stride=(D, 1)),
                                 offset=d_idx * D_TILE * 4)
        source = cbd.from_tensor(source, layout=cbd.make_layout((actual_n, D_TILE), stride=(D_TILE, 1)))
        cbd.mem_copy(target, source, options=cbd.copy_options(atomic_add=True))

    @cbd.jit
    def _scatter_sparse(self, dst, indices, token, kv_base, selected_start, actual_n, d_idx, ub_dk):
        """稀疏路径使用 UB 中已合并的 dKV 逐行原子写 GM。"""
        for row in range(actual_n):
            index = cbd.dtypes.int64(indices[token, selected_start + row])
            if index >= 0:
                rows = dst[kv_base + index:kv_base + index + 1, None]
                target = cbd.tile_slice(rows, (1, D_TILE), (0, d_idx))
                source = cbd.tile_slice(ub_dk, (1, D_TILE), (row, 0))
                cbd.mem_copy(target, source, options=cbd.copy_options(atomic_add=True))

    @cbd.jit
    def _store_l1norm(self, output, token, selected_start, actual_n):
        """将当前 KV tile 的 softmax L1Norm 原子累加到稀疏输出。"""
        row = output[token, None]
        target = cbd.from_tensor(row, layout=cbd.make_layout((actual_n,)), offset=selected_start * 4)
        source = cbd.from_tensor(self.ub_l1norm, layout=cbd.make_layout((actual_n,)))
        cbd.mem_copy(target, source, options=cbd.copy_options(atomic_add=True))

    @cbd.jit
    def _tile_info(self, tile_idx, ori_tiles, ori_count, cmp_count, ori_start, ori_base, cmp_base,
                   gm_ori_indices, gm_cmp_indices):
        """解析 ori/cmp 联合序列中的一个 tile，返回反向阶段所需的坐标和索引。"""
        is_cmp = tile_idx >= ori_tiles
        segment_tile = tile_idx - ori_tiles if is_cmp else tile_idx
        count = cmp_count if is_cmp else ori_count
        segment_start = segment_tile * KV_TILE
        actual_n = min(KV_TILE, count - segment_start)
        sparse = self.cmp_sparse if is_cmp else self.ori_sparse
        kv_base = cmp_base if is_cmp else ori_base
        indices = gm_cmp_indices if is_cmp else gm_ori_indices
        dense_start = segment_start if is_cmp else ori_start + segment_start
        return is_cmp, segment_start, actual_n, sparse, kv_base, indices, dense_start

    @cbd.jit
    def _prepare_qk_tile(self, tile_idx, ori_tiles, ori_count, cmp_count, ori_start, ori_base, cmp_base, token,
                         gm_ori_kv, gm_cmp_kv, gm_ori_indices, gm_cmp_indices):
        """装载一个 KV ring 槽并计算 QK/dOutK，供当前或下一 tile 使用。"""
        is_cmp, segment_start, actual_n, sparse, kv_base, indices, dense_start = self._tile_info(
            tile_idx, ori_tiles, ori_count, cmp_count, ori_start, ori_base, cmp_base, gm_ori_indices, gm_cmp_indices)
        kv = gm_cmp_kv if is_cmp else gm_ori_kv
        kv_l1 = self.l1_kv.next_write()
        kv_view = cbd.from_tensor(kv_l1, layout=cbd.make_layout((actual_n, D)),
                                  physical_layout=kv_l1.physical_layout)
        if sparse:
            for row in range(actual_n):
                index = cbd.dtypes.int64(indices[token, segment_start + row])
                cbd.mem_copy(cbd.tile_slice(kv_view, (1, D), (row, 0)),
                             kv[kv_base + index:kv_base + index + 1, None])
        else:
            cbd.mem_copy(kv_view, kv[kv_base + dense_start:kv_base + dense_start + actual_n, None])
        self._mm_qk(self.l1_q, self.l0c_score, actual_n, kv_l1)
        self._mm_qk(self.l1_dy, self.l0c_dp, actual_n, kv_l1)
        return kv_l1

    @cbd.jit
    def _make_tile_p_ds(self, actual_n, scale, inv_head_count, is_cmp, sparse, token, segment_start, p_work, ds_work,
                        gm_ori_l1, gm_cmp_l1):
        """发布当前 tile 的 score/dP，并在 Vector 上生成 P/dS 和可选 L1Norm。

        两个 Vector subblock 共用当前 tile：subblock 0 完成计算和 L1Norm 写回，subblock 1
        只参与交换槽握手。信号 12/11 与 subblock 0 的 10/9 分离，由 BlockSync 映射到对应的 AIV 计数器。
        """
        self._store_scores(actual_n)
        if cbd.get_subblock_id() == 0:
            self._make_p_ds(actual_n, scale, inv_head_count, self.ori_sparse or self.cmp_sparse, p_work, ds_work)
            if sparse:
                self._store_l1norm(gm_cmp_l1 if is_cmp else gm_ori_l1, token, segment_start, actual_n)
        else:
            cbd.BlockSync("block_cube_to_vec1", flag_id=12).wait(cbd.PIPE.MTE3)
            cbd.BlockSync("block_vec1_to_cube", flag_id=11).arrive(cbd.PIPE.MTE3)

    @cbd.jit
    def _backward_tile(self, tile_idx, current_kv, actual_n, sparse, is_cmp, kv_base, indices, segment_start,
                       dense_start, token, scale, p_work, ds_work, gm_dori, gm_dcmp):
        """等待当前 P/dS，完成 dQ/dKV 及原子写回，并释放 GM 交换槽。

        Cube 分别等待 vec0/vec1 的 MTE3 逻辑信号 9/11 后读取 P/dS；MTE2 搬运完成后通过
        对应场景以逻辑信号 10/12 通知两个 Vector subblock。current_kv 是已取得的 RingBuffer 视图，本函数
        不再推进 KV 游标，下一槽的预取由调用方独立编排。
        """
        cbd.BlockSync("block_vec0_to_cube", flag_id=9).wait(cbd.PIPE.MTE2)
        cbd.BlockSync("block_vec1_to_cube", flag_id=11).wait(cbd.PIPE.MTE2)
        block = cbd.get_block_idx()
        cbd.mem_copy(self.l1_ds, ds_work[block * QUERY_TILE:(block + 1) * QUERY_TILE, None])
        cbd.mem_copy(self.l1_p_t.permute(1, 0), p_work[block * QUERY_TILE:(block + 1) * QUERY_TILE, None])
        cbd.mem_copy(self.l1_ds_t.permute(1, 0), ds_work[block * QUERY_TILE:(block + 1) * QUERY_TILE, None])
        cbd.BlockSync("block_cube_to_vec0", flag_id=10).arrive(cbd.PIPE.MTE2)
        cbd.BlockSync("block_cube_to_vec1", flag_id=12).arrive(cbd.PIPE.MTE2)
        for d_idx in cbd.range_constexpr(D_TILES):
            self._mm_dq(actual_n, d_idx, tile_idx == 0, current_kv)
            dk, dv = self._mm_dkv(actual_n, d_idx)
            if cbd.get_subblock_id() == 0:
                if cbd.const_expr(self.ori_sparse != self.cmp_sparse):
                    ub_dk = self._prepare_sparse_dkv(actual_n, scale, dk, dv)
                    if sparse:
                        self._scatter_sparse(gm_dcmp if is_cmp else gm_dori, indices, token, kv_base,
                                             segment_start, actual_n, d_idx, ub_dk)
                    else:
                        self._scatter_dense_ub(gm_dcmp if is_cmp else gm_dori, kv_base, dense_start,
                                               actual_n, d_idx, ub_dk)
                else:
                    if sparse:
                        ub_dk = self._prepare_sparse_dkv(actual_n, scale, dk, dv)
                        self._scatter_sparse(gm_dcmp if is_cmp else gm_dori, indices, token, kv_base,
                                             segment_start, actual_n, d_idx, ub_dk)
                    else:
                        self._scatter_dense(gm_dcmp if is_cmp else gm_dori, kv_base, dense_start, actual_n, d_idx,
                                            dk, scale)
                        self._scatter_dense(gm_dcmp if is_cmp else gm_dori, kv_base, dense_start, actual_n, d_idx,
                                            dv, 1.0)

    @cbd.jit
    def _task_range(self, gm_metadata, slot):
        """返回一个逻辑调度槽负责的连续 token 范围。"""
        task_begin = 0
        task_end = 0
        metadata_base = slot * METADATA_FIELDS
        if cbd.dtypes.int32(gm_metadata[metadata_base]) != 0:
            task_begin = cbd.dtypes.int64(gm_metadata[metadata_base + 1])
            task_end = cbd.dtypes.int64(gm_metadata[metadata_base + 2])
        return task_begin, task_end

    @cbd.jit
    def _query_info(self, token, q_size, batch_count, gm_cu_q, gm_seq_q, has_seq_q):
        """恢复 batch、批内 query 索引和有效 Q 长度，同时兼容 BSND 与 TND。"""
        batch = 0
        q_base = 0
        storage_q = q_size
        if q_size == 0:
            for b in range(batch_count):
                if token >= cbd.dtypes.int64(gm_cu_q[b]) and token < cbd.dtypes.int64(gm_cu_q[b + 1]):
                    batch = b
            q_base = cbd.dtypes.int64(gm_cu_q[batch])
            storage_q = cbd.dtypes.int64(gm_cu_q[batch + 1]) - q_base
        else:
            batch = token // q_size
            q_base = batch * q_size
        used_q = storage_q
        if has_seq_q:
            used_q = cbd.dtypes.int64(gm_seq_q[batch])
        return batch, token - q_base, used_q

    @cbd.jit
    def _load_query(self, token, head_start, gm_q, gm_dout, gm_out, gm_lse, gm_sinks):
        """装载当前 head-group 的 Q/dOut/out/LSE 和可选 sinks，并初始化 Vector 累加状态。"""
        q_offset = token * self.n1 + head_start
        q_rows = gm_q[q_offset:q_offset + QUERY_TILE, None]
        dy_rows = gm_dout[q_offset:q_offset + QUERY_TILE, None]
        out_rows = gm_out[q_offset:q_offset + QUERY_TILE, None]
        cbd.mem_copy(self.l1_q, q_rows)
        cbd.mem_copy(self.l1_dy, dy_rows)
        cbd.mem_copy(self.ub_dy, dy_rows)
        cbd.mem_copy(self.ub_out, out_rows)
        cbd.mem_copy(self.ub_lse, gm_lse[q_offset:q_offset + QUERY_TILE])
        if cbd.const_expr(self.use_sinks):
            cbd.mem_copy(self.ub_sinks, gm_sinks[head_start:head_start + QUERY_TILE])
        if cbd.get_subblock_id() == 0:
            self._compute_delta()
            self._init_task()
        return q_offset

    @cbd.jit
    def _valid_sparse_count(self, indices, token, count, capacity):
        """在分 tile 之前截取有效索引前缀，防止补位或越界索引参与 KV 读取和概率归约。"""
        valid = count
        for col in range(count):
            index = cbd.dtypes.int64(indices[token, col])
            if index < 0 or index >= capacity:
                valid = min(valid, col)
        return valid

    @cbd.jit
    def _ori_visible_range(self, batch, token, s1_idx, used_q, q_size, s2_capacity, ori_mask, win_left, win_right,
                           gm_cu_ori, gm_seq_ori, gm_ori_indices, gm_ori_topk, has_seq_ori, has_ori_topk):
        """返回原始 KV 的 GM 基址、可见起点和元素数，包含 causal/band 与 top-K 裁剪。"""
        ori_base = 0
        used_ori = 0
        ori_start = 0
        ori_end = 0
        ori_k = 0
        if cbd.const_expr(self.has_ori):
            if q_size == 0:
                ori_base = cbd.dtypes.int64(gm_cu_ori[batch])
                used_ori = cbd.dtypes.int64(gm_cu_ori[batch + 1]) - ori_base
            else:
                ori_base = batch * s2_capacity
                used_ori = s2_capacity
            if has_seq_ori:
                used_ori = cbd.dtypes.int64(gm_seq_ori[batch])
            ori_k = gm_ori_indices.shape[1] if cbd.const_expr(self.ori_sparse) else 0
            if has_ori_topk:
                ori_k = min(ori_k, max(0, cbd.dtypes.int64(gm_ori_topk[token])))
            ori_end = used_ori
            if ori_mask == MASK_CAUSAL:
                ori_end = min(used_ori, max(0, used_ori - used_q + s1_idx + 1))
            if ori_mask == MASK_BAND:
                if win_left != -1:
                    ori_start = max(0, s1_idx + used_ori - used_q - win_left)
                if win_right != -1:
                    ori_end = min(used_ori, s1_idx + used_ori - used_q + win_right + 1)
                ori_end = max(ori_start, ori_end)
            if cbd.const_expr(self.ori_sparse):
                count = min(ori_k, ori_end - ori_start)
                ori_end = ori_start + self._valid_sparse_count(gm_ori_indices, token, count, used_ori)
        ori_count = max(0, ori_end - ori_start) if cbd.const_expr(self.has_ori) else 0
        return ori_base, ori_start, ori_count

    @cbd.jit
    def _cmp_visible_range(self, batch, token, s1_idx, used_q, q_size, s3_capacity, ratio, cmp_mask,
                           gm_cu_cmp, gm_seq_cmp, gm_residual, gm_cmp_indices, gm_cmp_topk, has_seq_cmp, has_cmp_topk):
        """返回压缩 KV 的 GM 基址和可见元素数，包含 causal 还原与 top-K 裁剪。"""
        cmp_base = 0
        used_cmp = 0
        cmp_end = 0
        cmp_k = 0
        if cbd.const_expr(self.has_cmp):
            if q_size == 0:
                cmp_base = cbd.dtypes.int64(gm_cu_cmp[batch])
                used_cmp = cbd.dtypes.int64(gm_cu_cmp[batch + 1]) - cmp_base
            else:
                cmp_base = batch * s3_capacity
                used_cmp = s3_capacity
            if has_seq_cmp:
                used_cmp = cbd.dtypes.int64(gm_seq_cmp[batch])
            cmp_k = gm_cmp_indices.shape[1] if cbd.const_expr(self.cmp_sparse) else 0
            if has_cmp_topk:
                cmp_k = min(cmp_k, max(0, cbd.dtypes.int64(gm_cmp_topk[token])))
            cmp_end = used_cmp
            if cmp_mask == MASK_CAUSAL:
                restored = used_cmp * ratio
                if ratio != 1:
                    restored = restored + cbd.dtypes.int64(gm_residual[batch])
                cmp_end = max(0, (restored - used_q + s1_idx + 1) // ratio)
                cmp_end = min(used_cmp, cmp_end)
            if cbd.const_expr(self.cmp_sparse):
                cmp_end = self._valid_sparse_count(gm_cmp_indices, token, min(cmp_end, cmp_k), used_cmp)
        cmp_count = max(0, cmp_end) if cbd.const_expr(self.has_cmp) else 0
        return cmp_base, cmp_count

    @cbd.jit
    def _process_task_tiles(self, token, q_offset, head_start, ori_base, ori_start, ori_count, cmp_base, cmp_count,
                            scale, inv_head_count, gm_ori_kv, gm_cmp_kv, gm_ori_indices, gm_cmp_indices,
                            gm_ori_l1, gm_cmp_l1,
                            p_work, ds_work, gm_dq, gm_dori, gm_dcmp, gm_dsinks):
        """执行当前任务的 KV tile 流水，并在全部 tile 完成后写出 dQ 和可选 dSinks。

        前 N-1 个 tile 无条件预取下一槽，最后一个 tile 单独 drain；该顺序保证 KV/L0
        RingBuffer 游标以及 GM 交换槽逻辑信号 9/10/11/12 的生产消费关系不变。
        """
        ori_tiles = (ori_count + KV_TILE - 1) // KV_TILE
        cmp_tiles = (cmp_count + KV_TILE - 1) // KV_TILE
        total_tiles = ori_tiles + cmp_tiles
        if total_tiles > 0:
            current_kv = self._prepare_qk_tile(0, ori_tiles, ori_count, cmp_count, ori_start, ori_base, cmp_base,
                                               token, gm_ori_kv, gm_cmp_kv, gm_ori_indices, gm_cmp_indices)
            for tile_idx in range(total_tiles - 1):
                is_cmp, segment_start, actual_n, sparse, kv_base, indices, dense_start = self._tile_info(
                    tile_idx, ori_tiles, ori_count, cmp_count, ori_start, ori_base, cmp_base,
                    gm_ori_indices, gm_cmp_indices)
                self._make_tile_p_ds(actual_n, scale, inv_head_count, is_cmp, sparse, token, segment_start,
                                     p_work, ds_work, gm_ori_l1, gm_cmp_l1)
                next_kv = self._prepare_qk_tile(tile_idx + 1, ori_tiles, ori_count, cmp_count, ori_start, ori_base,
                                                cmp_base, token, gm_ori_kv, gm_cmp_kv, gm_ori_indices, gm_cmp_indices)
                self._backward_tile(tile_idx, current_kv, actual_n, sparse, is_cmp, kv_base, indices, segment_start,
                                    dense_start, token, scale, p_work, ds_work, gm_dori, gm_dcmp)
                current_kv = next_kv

            tile_idx = total_tiles - 1
            is_cmp, segment_start, actual_n, sparse, kv_base, indices, dense_start = self._tile_info(
                tile_idx, ori_tiles, ori_count, cmp_count, ori_start, ori_base, cmp_base,
                gm_ori_indices, gm_cmp_indices)
            self._make_tile_p_ds(actual_n, scale, inv_head_count, is_cmp, sparse, token, segment_start, p_work, ds_work,
                                 gm_ori_l1, gm_cmp_l1)
            self._backward_tile(tile_idx, current_kv, actual_n, sparse, is_cmp, kv_base, indices, segment_start,
                                dense_start, token, scale, p_work, ds_work, gm_dori, gm_dcmp)
            cbd.mem_copy(gm_dq[q_offset:q_offset + QUERY_TILE, None],
                         self.l0c_dq.convert(cbd.dtypes.float32, scale=scale))
            if cbd.const_expr(self.use_sinks):
                if cbd.get_subblock_id() == 0:
                    cbd.mem_copy(gm_dsinks[head_start:head_start + QUERY_TILE], self.ub_dsinks,
                                 options=cbd.copy_options(atomic_add=True))


def _create_kernel_launcher(n1, flags, dtype):
    """按静态 head 容量、五位功能标记和输入类型绑定 kernel。

    每次启动只负责一组 64 个 head。调用方按组平移 GM 基址，最后一个参数传入当前流的 Cube 核数。
    """
    kernel_flags = tuple(flag == "1" for flag in flags)

    @cbd.host
    def launch(gm_dq, gm_dori, gm_dcmp, gm_dsinks, gm_ori_l1, gm_cmp_l1, gm_q, gm_dout, gm_out, gm_lse, gm_ori_kv,
               gm_cmp_kv, gm_ori_indices, gm_cmp_indices, gm_cu_q, gm_cu_ori, gm_cu_cmp, gm_seq_q, gm_seq_ori,
               gm_seq_cmp, gm_residual, gm_ori_topk, gm_cmp_topk, gm_sinks, gm_metadata, p_work, ds_work,
               scale: cbd.dtypes.float32, ratio: cbd.dtypes.int64, q_size: cbd.dtypes.int64,
               s2_capacity: cbd.dtypes.int64, s3_capacity: cbd.dtypes.int64, batch_count: cbd.dtypes.int64,
               inv_head_count: cbd.dtypes.float32, ori_mask: cbd.dtypes.int64, cmp_mask: cbd.dtypes.int64,
               win_left: cbd.dtypes.int64, win_right: cbd.dtypes.int64, has_seq_q: cbd.dtypes.int64,
               has_seq_ori: cbd.dtypes.int64, has_seq_cmp: cbd.dtypes.int64,
               has_ori_topk: cbd.dtypes.int64, has_cmp_topk: cbd.dtypes.int64, launch_blocks: cbd.dtypes.int64):
        """按当前流的有效 Cube 核数启动 SparseFlashMlaGradKernel。"""
        op = SparseFlashMlaGradKernel(n1, *kernel_flags, dtype)
        op[launch_blocks](gm_dq, gm_dori, gm_dcmp, gm_dsinks, gm_ori_l1, gm_cmp_l1, gm_q, gm_dout, gm_out, gm_lse,
                          gm_ori_kv, gm_cmp_kv, gm_ori_indices, gm_cmp_indices, gm_cu_q, gm_cu_ori, gm_cu_cmp, gm_seq_q,
                          gm_seq_ori, gm_seq_cmp, gm_residual, gm_ori_topk, gm_cmp_topk, gm_sinks, gm_metadata, p_work,
                          ds_work, scale, ratio, q_size, s2_capacity, s3_capacity, batch_count, inv_head_count,
                          ori_mask, cmp_mask, win_left, win_right, has_seq_q, has_seq_ori, has_seq_cmp,
                          has_ori_topk, has_cmp_topk)

    return launch
