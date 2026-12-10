# Qwen Sparse Attention

本样例实现稀疏注意力，固定 `block_size=128`。算子在 NPU 上执行；AICPU metadata 算子先过滤稀疏块、映射物理页并分配多核任务，主算子只消费其输出。当前采用单 Query metadata ABI。

## 文件说明

- `qwen_sparse_attn.py`：BF16、FP16、FP8 E4M3 主算子；公开入口为 `qwen_sparse_attn`。
- `qwen_sparse_attn_metadata.py`：AICPU metadata 规划器。
- `qwen_sparse_attn_check.py`：输入、属性及 metadata 校验。
- `../../../test/attention/qwen_sparse_attn/test_qwen_sparse_attn.py`：统一保存 88 个功能、典型场景与性能 case、输入构造及 CPU golden。

主 kernel 的 profiler `name` 和 `op_type` 均为 `Qwen_Sparse_Attn`。

## 算子约束

| 参数 | 格式或要求 |
| --- | --- |
| Q | 连续 TND `[T,N1,128]`，`T <= 16384`；`T=sum(S_Q)` 是总 Query token 数 |
| K/V | PA_BBND `[P,128,N2,128]`，二者形状与 dtype 相同 |
| 稀疏索引 | `sparse_block_idx`：INT32 `[N2,T,topK]`；`sparse_block_count`：INT32 `[N2,T]` |
| GQA | `N1 % N2 == 0`，group 不超过 128 |
| `block_shape` | `[1,128]` |
| `mask_mode` | `3`（right-down causal）；需要连续 INT8 `[2048,2048]` mask 模板 |
| 量化 | BF16/FP16 输入输出类型相同；FP8 E4M3 输入需指定 FP16 或 BF16 输出 |
| 输出 | `(attention_out, softmax_lse)`；当前 `softmax_lse` 为空 FP32 NPU 张量 |

Q 的 `softmax_scale=0` 对应 `1/sqrt(128)`。无效、越界或未来位置的稀疏块被跳过；重复块保留重数。当前不支持 window attention、dequant/P scale 或 LSE 输出。

## Metadata 接口与 ABI

先调用 metadata，再将完整返回值传给主算子：

```python
from qwen_sparse_attn_metadata import qwen_sparse_attn_metadata
from qwen_sparse_attn import qwen_sparse_attn

metadata = qwen_sparse_attn_metadata(
    sparse_block_idx, sparse_block_count, cu_seqlens_q,
    seqused_kv, q, block_table, seqused_q=seqused_q,
)
out, lse = qwen_sparse_attn(
    q, k, v, sparse_block_idx, sparse_block_count, [1, 128],
    attn_mask=attn_mask, cu_seqlens_q=cu_seqlens_q,
    seqused_q=seqused_q, seqused_kv=seqused_kv,
    block_table=block_table, metadata=metadata,
)
```

返回值为 `(core_spans, tasks, pages, counts, status)`：

| 张量 | dtype / shape | 内容 |
| --- | --- | --- |
| `core_spans` | INT64 `[2,core_capacity]` | 每个 Cube core 的任务起止下标 |
| `tasks` | INT64 `[5,task_capacity]` | Query 下标、KV head、GQA chunk、页偏移、页数 |
| `pages` | INT32 `[2,page_capacity]` | 物理页号、causal 有效行数 |
| `counts` | INT32 `[4]` | 已用核数、任务数、页数等诊断信息 |
| `status` | int | `0` 表示成功 |

每个任务处理一个 Query token 和一个 KV head；`pages` 始终有两行，因此主算子使用 `queries_per_tile=1`。`pack_queries` 参数不改变任务或张量形状。FP8 单 Query 导入只写有效 Q 行，后续 Vector 与输出也只消费这些行，因此不清零未写入的暂存行；打包路径仍保留清零。

规划器先按有效性与 causal 位置过滤逻辑页，再通过 `block_table` 映射物理页。任务权重为 `2 + page_count`；按 96 MiB K/V page visit 预算分 section，在 section 内按预计代价降序分配给当前负载最小的核，负载跨 section 累计。`counts[0]` 决定主 kernel 启动的 Cube core 数。默认 `task_capacity = T * N2 * ceil(G/32) + 1`，`page_capacity = sum(clamp(sparse_block_count, max=topK)) + 1`。

## Case 分层设计

### 大 batch 与长序列矩阵

当前只保留已经实际通过精度验证的大规模 case，覆盖 B=128/256、单请求 Query 长度 S_Q=2K/16K，以及 KV 长度 S_KV=1K/2K/16K；S_Q=1K 的基础 prefill 也保留。B、S_Q、S_KV 和总 token 数 T 分别记录。每个请求独立分配物理 KV 页，不共享页面来缩小内存。

| 类别 | Case | B | 每请求 S_Q | 每请求 S_KV | T | N1 / N2 | topK | dtype 数 |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| 典型 | batch128_decode_sq1_skv1024 | 128 | 1 | 1024 | 128 | 32 / 4 | 8 | 4 |
| 典型 | batch256_decode_sq1_skv2048 | 256 | 1 | 2048 | 256 | 32 / 4 | 16 | 4 |
| 典型 | batch128_decode_sq1_skv16384 | 128 | 1 | 16384 | 128 | 32 / 4 | 32 | 4 |
| 典型 | prefill_sq2048_skv2048 | 1 | 2048 | 2048 | 2048 | 32 / 4 | 16 | 4 |
| 典型 | prefill_sq16384_skv16384 | 1 | 16384 | 16384 | 16384 | 32 / 4 | 32 | 4 |
| 性能 | batch256_decode_sq1_skv16384 | 256 | 1 | 16384 | 256 | 32 / 4 | 32 | 2 |

大规模典型 5×4=20 例，覆盖 BF16、FP16、FP8→FP16、FP8→BF16；大规模性能 1×2=2 例，覆盖 BF16、FP8→BF16。上述 22 例已全部通过。

### 功能回归与基础场景

保留原有 22 个小规模回归，覆盖单 key dtype、乱序、重复、物理页重排、自定义 scale、Q 长于 KV 和 13 种 GQA group。新增 case 不缩小业务规模。以下均为合成推理负载，头数配置不宣称来自某一具体 Qwen 模型。

| 类别 | Case | Q 长度 / batch | KV 长度 | N1 / N2 | topK | 设计目的 |
| --- | --- | --- | --- | --- | --- | --- |
| 功能 | ragged_empty_tail | 9、5、1 / 3 | 129、257、0 | 24 / 2 | 5 | 变长、空 KV、零 count、重复/无效块、尾页、非默认 scale |
| 功能 | gqa_multichunk | 17 / 1 | 1025 | 130 / 2 | 8 | G=65 跨 M32 chunk，尾行与尾页 |
| 功能 | causal_full_prefill | 128 / 1 | 128 | 8 / 2 | 1 | 完整 prefill 因果三角，首尾 token |
| 功能 | topk256_boundary | 1 / 1 | 32768 | 32 / 1 | 256 | topK 上限及长页循环 |
| 典型场景 | batched_decode_8k | 1 / 8 | 8192 | 32 / 4 | 16 | 多请求 decode |
| 典型场景 | long_decode_64k | 1 / 4 | 65536 | 32 / 4 | 64 | 长上下文稀疏 decode |
| 典型场景 | ragged_mixed_serving | 1、16、64、128 / 4 | 1024、4097、16384、8192 | 32 / 4 | 16 | decode 与 chunk 混合、任务负载不均 |
| 典型场景 | chunked_prefill_512 | 512 / 1 | 8192 | 32 / 4 | 16 | 长 KV 增量 prefill |
| 典型场景 | prompt_prefill_1024 | 1024 / 1 | 1024 | 32 / 4 | 8 | 真实 prefill 规模与跨页 causal |
| 性能 | throughput_batch32 | 1 / 32 | 8192 | 32 / 4 | 32 | batch 吞吐与任务调度 |
| 性能 | context_128k | 1 / 1 | 131072 | 64 / 8 | 64 | 大 KV cache，稀疏访存 |
| 性能 | sparse_topk256 | 1 / 4 | 65536 | 32 / 4 | 256 | 大稀疏访问量、多核负载 |
| 性能 | prefill_512_topk32 | 512 / 1 | 16384 | 32 / 4 | 32 | 多 token、多 head、长页循环 |

基础矩阵包含功能 4×4=16 例、典型场景 5×4=20 例、性能 4×2=8 例。连同原有 22 例及大规模矩阵 22 例，当前保留 88 例：功能 38、典型场景 40、性能 10。新增的 66 个 case 使用非零随机 Q/K/V；固定 seed=1963，随机物理页映射，稀疏选择兼顾全局块和近期块，KV cache 按声明长度完整分配。

## 历史性能图

下图为历史 FP8 长 KV decode 对比，不是本次 case 整改的实测结论。原历史输入与 msprof 脚本不在本样例内；本次可复现输入和 Event 计时入口见上述测试文件。

![FP8 长 KV decode 历史性能对比](../../../figures/qwen_sparse_attn.png)
