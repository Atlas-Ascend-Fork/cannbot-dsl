<!-- changelog-cursor: ba3d3b5e58ebcc072f14d32e00dc6d403eb1c8cb -->

## 🔥 Changelog

### [2026-10-28]
#### Feature Enhancement
- [matmul / matmul_streamk / grouped_matmul / batch_matmul] Migrates on-chip staging APIs: `Channel` and `make_copy_engine` are replaced by `RingBuffer` + `copy_options`; nd2nz and L1→L0A/L0B transposition (`src.permute(1, 0)`) is derived from operand layouts; batch_matmul also fixes K/M/N tail block correctness (K tail blocks are cropped with 16 alignment, and C output is padded according to the tile grid). All precision test cases pass (20/10/20/18, Ascend950DT).
- [quant_batch_matmul_mx / mxa8w4 / hif8_tt] Migrates quantized matmul sample APIs (`RingBuffer`/`copy_options`/`permute`/`convert`); mx includes a tiling refactoring, and the mxa8w4 K tail model is changed to wrapper pad + L1 zeroing; tests are extended (mx adds new large shapes, and mxa8w4 is extended to the full 25-shape matrix). All precision test cases pass (39/51/16, Ascend950DT).

### [2026-10-13]
#### Feature Enhancement
- [indexer_prologue_qw / indexer_prologue_k] Integrates `net/native_package` native packaging: the samples use `cannbotdsl.aot.export` to declare export entries and register in the `ds41` group of `operator_groups.toml`, and you can compile them into a native operator package with `./run-build.sh --operator indexer_prologue_qw indexer_prologue_k`. `indexer_prologue_k` adds default export profiles (H=5120/512 × mode0 with/without scale, mode1 G=8, 6 binaries in total), which you can override through the `indexer_prologue_k` key of `CANNBOTDSL_DS41_PROFILES`. The update also removes the `_CompatChannel` and `matmul`/`mem_copy` wrapper layers of `indexer_prologue_qw` and directly uses `Channel.produce()/consume()` of 0.7; the compiled binaries remain byte-by-byte identical.
- [engram_gate] Integrates `net/native_package` native packaging: adds `@export("engram_gate")`, where `T`, the mask ABI, and the core quota participate in compilation; by default, 4 configurations are exported (56/64 core quota × `T=72` × with/without `image_mask`; `eps`/`clamp_value` are fixed to `1e-6`, and other values fall back to JIT). The sample is registered in the `ds41` group of `operator_groups.toml`, and you can override profiles through the `engram_gate` key of `CANNBOTDSL_DS41_PROFILES`. The update also fixes two existing failures in `net/native_package/test_build.py` (property-style detection of `@aot.export(...)` and the `test_ds41_selection` assertion that was not updated with the operator set).

### [2026-10-08]
#### New Features
- [block_attn_res_update_rms_norm] Migrates in the fused Block Attention Residual Update and RMSNorm operator: the operator adds the layer increment `delta` to the current residual block, merges the `pseudo_query` score with the accumulated online-softmax result, performs RMSNorm along the hidden dimension, and multiplies the result by the scaling weight `gamma`; it also registers the profiling identity (`op_type=BlockAttnResUpdateRMSNorm`).
- [fused_recurrent_kda_snapshot] Migrates in the KDA decode operator `fused_recurrent_kda()`: the operator performs KDA decode for 1 to 8 tokens and writes the recurrent state of each token into a state-pool slot for the Snapshot protocol that saves complete states for candidate branches.
- [mega_recurrent_kda] Migrates in the multi-batch decode fused operator: the operator fuses QKV, decay, beta, and output-gate projections, causal Conv1D + SiLU, Q/K normalization, recurrent KDA, RMSNorm, output gating, and the output projection into a single mixed AIC/AIV kernel call.
- [mega_recurrent_kda_replayssm] Migrates in the ReplaySSM verify operator: the operator fuses QKV, decay, beta, gating, and the output projection into a single mixed AIC/AIV kernel call.
- [commit_recurrent_kda_replayssm] Migrates in the ReplaySSM commit operator: based on the replay record saved by Mega ReplaySSM, the operator commits the accepted tokens of each batch to the recurrent state in sequence.
- [quant_mla_prolog] Migrates in the AW1 MLA Prolog operator, which supports BF16 non-quantized output (C0) and MXFP8 quantized output.

#### Feature Enhancement
- [flash_kda] Synchronizes the latest implementation: adapts to the CANNBotDSL 0.7 forward path, refactors packed32 `_cube_raw_l1_to_l0b` into reinterpret+mem_copy, and adds the `cube_raw_l1_to_l0a/b` auxiliary paths.

### [2026-09-30]
#### New Features
- [attn_epilogue] Adds the Attention output projection fused operator `attn_epilogue()`: the operator fuses inverse RoPE, two OCP MXFP8 activation quantizations, and the two-level WoA/WoB matrix multiplications, supports BF16 input/output, E4M3FN weights, and E8M0 scales, performs adaptive tiling based on the platform core count and input size, and manages the workspace internally. Tests cover the API contract, tiling boundaries, intermediate quantization results, output independence, and graph replay consistency; the sample documentation adds records of precision verification and the performance comparison of small operator concatenation under the L2-cleared condition.

### [2026-09-29]
#### New Features
- [attn_prologue] Migrates in the MXFP8 attention prologue fused operator based on CANNBotDSL, which includes QA/KV projections, RMSNorm, QR dynamic quantization, the QB projection, tail RoPE, and in-place KV cache updates; the update also migrates in the independent CPU golden, FP64 precision recheck, and complete test runner, adds 4 decode/prefill NPU smoke test cases and 6 CPU precision criterion test cases, and integrates them into the CI operator list.

### [2026-09-23]
#### New Features
- [batch_matmul] Adds the non-quantized batch matmul operator `batch_matmul()`: $C[c\_batch, M, N] = A[a\_batch, M, K] @ B[b\_batch, N, K]^T + bias$. The batch dimension is broadcast with right alignment following numpy/torch.matmul semantics (size-1 dimension repetition, simultaneous multi-dimension broadcasting, and mixed ranks), and rank 2~6 is supported (dual 2-D inputs are automatically promoted and compressed back to 2-D); the operator supports fp16/bf16/fp32 (in-kernel fp32 accumulation), and fp32 supports the optional HF32 fast mode (TF32 level). Transposition is automatically derived from strides: the canonical `transpose(-1,-2)` view (K-major storage) is flipped to the corresponding kernel path with zero copy, and other non-contiguous layouts are rejected; bias is folded into the init MMAD through BT, supporting `[N]` sharing and `[*c_batch, N]` per batch. The operator targets NPU ARCH 3510 (Ascend 950PR / Ascend 950DT); host tiling aligns with the mainline `batch_mat_mul_v3` (ResetBaseDav3510 + CalL1TilingDefault + GetBaseK), and performance is compared with `torch.bmm/baddbmm` (msprof Task Duration). Tests cover fp16/bf16/fp32/HF32, bias (shared/per-batch), K-major transposed views, multi-dimension batch broadcasting (rank 2~6), unaligned tail blocks, 2-D inputs, and non-broadcastable rejection, with 18 NPU test cases in total.

- [matmul_streamk] Adds the Stream-K (DPSK) matmul operator `matmul_streamk()`: $C[M,N] = A[M,K] \times B[K,N]$. The operator adopts hybrid DP + SK scheduling — DP tiles independently compute the full K dimension on each core and directly write the output GM, SK tiles split along the K dimension and write into the workspace, and AIVs perform fp32 accumulation reduce from the workspace; the pure DP path enables slide window + row reversal to improve the L2 hit rate. A/B/C support float16 and bfloat16 (in-kernel supports only transpose_a=False and transpose_b=False), and the host side derives the tile/buffer depth/L2 cache parameters through tiling. The operator targets NPU ARCH 3510 (Ascend 950PR / 950DT), with 5 groups of representative shapes × 2 dtypes, 10 precision test cases in total, and performance compared with the torch_npu matmul built into the CANN package (100 pure SK test cases).

- [quant_batch_matmul_mxa8w4] Adds the mixed-precision quantized matmul operator `matmul_mix_quant()` (MXA8W4): $C[M,N] = (A \cdot sa)[M,K] \times (B \cdot sb)[N,K]^T + bias$. The activation is MXFP8 (float8_e4m3fn + E8M0 paired-scale), the weight is MXFP4 (uint8-packed float4_e2m1 + E8M0 paired-scale), and the output is float16; the AIV weight prologue performs a pure position-shift conversion from fp4 to fp8 (the 2^-6 factor is compensated by fixpipe `deq_scale=64` and host-side `bias/64`) and hands over to the AIC MX matmul through the CrossCore channel. K is a multiple of 32 with no upper limit (all on-chip K states are windowed), and M/N/K tail blocks are zero-padded by the engine during data movement. The operator targets NPU ARCH 3510 (Ascend 950PR / 950DT), with 11 precision test cases (5 groups of representative shapes × including bias + input validation), and performance is compared with the CANN built-in `aclnnQuantMatmulV5`.

### [2026-09-21]
#### Documentation
- [API Documentation] Expands device-side API documentation and reorganizes Kernel API categories: Host APIs add platform information (`get_platform_info`, `get_mem_size`); Kernel APIs are divided into three categories — data movement, system variable access, and synchronization and cache control — with 9 new system variable access API pages and 4 new synchronization and cache control API pages; the original API pages under `api/operations/` are moved to `api/kernel/`, and the sidebar is updated accordingly.

### [2026-09-15]
#### New Features
- [flash_kda_metadata] Adds the independent AICPU scheduling operator `flash_kda_metadata()` that accompanies FlashKDA: the operator divides tokens into chunks of 64 and generates scheduling information such as per-round batches, task prefix sums, inter-core task ranges, and valid sequence lengths for `flash_kda` to consume; it does not read Q/V/state values or compute the attention output, and it returns a one-dimensional int32 tensor. The operator supports BNSD / BSND / TND layouts (TND requires `cu_seqlens`), with the constraints D = 128, Nv % Nqk == 0, and Nv <= WORKSPACE_SLOTS (currently 861); when the scheduling configuration is unchanged, metadata can be reused across layers. There are 8 NPU test cases in total, covering the three layouts, variable-length tail blocks, and the 858/861/864 capacity boundaries.

- [fused_recurrent_kda_snapshot] Adds the KDA decode operator `fused_recurrent_kda()`: the operator performs KDA decode for 1 to 8 tokens and writes the recurrent state of each token into a specified state-pool slot for the Snapshot protocol that saves complete states for candidate branches. The operator supports BSND / BNSD / packed TND, with D = 128, N <= 96, and a single sequence length of no more than 8; `state` is `[pool_slots, N, 128, 128]` (BF16 or FP32), the return value is `(state, out)`, and **the state is updated in place**. Tests cover the three layouts and BF16/FP32 states, and results are compared with the PyTorch golden.

#### Feature Enhancement
- [flash_kda] Upgrades the API to "decoupled scheduling and computation": adds the required parameter `metadata` and the `TND` layout; `flash_kda()` no longer generates scheduling information or launches the AICPU, and instead consumes the output of the accompanying `flash_kda_metadata`, allowing reuse across layers with the same scheduling configuration; the sequence length no longer needs to be aligned to 64, and tail blocks are handled by the kernel. **Note: `metadata` is a required parameter. This is a breaking API change, and the old calling method is no longer available.**

#### Test Framework
- [Testing] Adds the `test/_samples_path.py` shared loader, which assigns a private package prefix to each sample and loads it by path, avoiding conflicts with external modules of the same name installed in the environment; the flash_kda tests are rewritten as 12 NPU test cases (layout precision, unaligned tail blocks, cross-round scheduling, and K snapshot zero-padding regression, with tolerance atol=rtol=5e-3), and the PyTorch golden is inlined for three-way comparison of outputs and the final state.

### [2026-09-14]
#### Documentation
- [Documentation Site] Advances the documentation site from a framework to external release: adds 5 content sections (Getting Started / Samples / API Documentation / Contributing / About), covering the project positioning and support scope (NPU ARCH 3510 / Ascend 950PR / 950DT), sample navigation, testing and contribution processes, and the batched documentation release method; the homepage is changed to Hero + feature cards, with light/dark brand themes and Chinese full-text search implemented.

- [API Documentation] Establishes the categorization and writing template for public API documentation: APIs are divided into Host APIs, Kernel APIs, and AI CPU APIs by call location and execution model; adds the general API documentation template `docs/api/api-template.md` (which requires that public APIs and verification results prevail, and unverified products must not be marked as "Supported"), and implements the first batch of API pages according to the template — data movement `api/operations/data-movement/mem-copy` and system variable access `api/operations/system/get-core-id`.

### [2026-09-11]
#### Documentation
- [Documentation Site] Builds the VitePress-based documentation site framework (`docs/`), configures the site title, description, base path, `cleanUrls`, `lastUpdated`, footer, and sitemap, and declares the `package.json` / `package-lock.json` dependencies.

### [2026-09-10]
#### New Features
- [grouped_matmul] Adds the non-quantized grouped matmul operator `group_matmul()`: $y_i[m_i,n_i] = x_i[m_i,k_i] \times weight_i[k_i,n_i]$. The operator covers the six scenarios S1–S6 and supports group_type=-1 (no grouping) / 0 (M-axis grouping SPLIT_M) / 2 (K-axis grouping SPLIT_K); group_list_type supports 0 (cumsum cumulative sum) and 1 (count), grouping is implicit by the first dimension of each group tensor when group_list is None, and zero-size groups are supported; x/weight/y support float16 and bfloat16, and the return value is always `List[Tensor]`. The operator targets NPU ARCH 3510 (Ascend 950PR / Ascend 950DT), and performance is compared with the GroupedMatmul built into the 9.1.0 CANN package.

- [quant_batch_matmul_mxfp8] Adds the MXFP8 fully quantized matmul operator `npu_quant_matmul()` (QBMM MXFP8): $C[M,N] = Dequant(A)[M,K] \times Dequant(B)[N,K]^T$. MXFP8 uses one E8M0 scale per 32 data points along the K axis, and the public Scale API groups every two adjacent scales into a pair (the grouping axis length is `ceil(K/64)` and the last dimension is 2); a/b support float8_e4m3fn and float8_e5m2, and the output supports float16, bfloat16, and float32; the four transposeA/transposeB combinations are derived from the view shapes of A/B and the scales. The operator targets NPU ARCH 3510, and performance is compared with the `npu_quant_matmul` built into the CANN package.

#### Architecture Refactoring
- [matmul] Splits `samples/matmul/` into two subdirectories, `matmul/` (non-quantized A16W16) and `quant_matmul/` (MXFP8 fully quantized), and migrates the tests to `test/matmul/matmul/` and `test/matmul/quant_matmul/` accordingly.

### [2026-09-09]
#### New Features
- [kv_compress_epilog] Adds the KV Cache compression update operator `kv_compress_epilog()`: the operator quantizes and compresses bfloat16 activations, scatters them into the corresponding cache rows according to slotMapping, and **updates the cache in place**; the output row layout is `[rope bf16 128B][nope fp8 (d-64)B][scale][pad]`; the nope segment independently computes a scale for every 64 elements and quantizes them into FP8(e4m3), and the rope segment keeps bfloat16; the scale segment supports bf16 (quant_mode=0) and e8m0 (quant_mode=1); the constraints are 64 < d ≤ 8192 and d % 64 == 0. The operator targets NPU ARCH 3510, and tests cover quant_mode × round_scale × 2 shapes, with 8 test cases in total that compare byte-by-byte with the golden.

### [2026-09-04]
#### Bug Fixes
- [Compatibility] Adapts to cannbotdsl 0.0.3: the `from_torch_npu` of the flash_attn, flash_kda, matmul, pointnet_sa, rms_norm, and voxel_conv samples is now provided by `from torch import as_tensor`, and the related test cases are updated accordingly.

### [2026-08-07]
#### Feature Enhancement
- [rms_norm] Changes the UB buffer depth from fixed double buffering to adaptive computation based on the UB capacity (choosing the better option between `DOUBLE_BUFFER_NUM` and single buffering), and updates the sample diagram and test cases accordingly.

### [2026-08-05]
#### New Features
- [flash_attn] Adds the Flash Attention operator `flash_attn()`: $O = softmax(QK^T \cdot scale)V$, D=128; Q/K/V/O support float16 and bfloat16; the operator supports mask_mode 0 (full attention) and 3 (right-context causal), supports GQA (N1 must be an integer multiple of N2), and layout_q / layout_kv / layout_out can be specified as BNSD / BSND respectively. The operator targets NPU ARCH 3510 (Ascend 950PR / Ascend 950DT), and tests cover 12 representative test cases in total, including prefill, decode (S1=1), MTP (1<S1≤4), and causal scenarios, with msprof performance comparison against the CANN built-in FIA.

- [matmul] Adds the non-quantized matmul operator `matmul()` (A16W16): $C[M,N] = A[M,K] \times B[N,K]^T$; A/B/C support float16 and bfloat16, and inputs are two-dimensional contiguous matrices; the L2 cache is adaptively enabled or disabled based on matrix reuse; in-kernel supports only transpose_a=False and transpose_b=True. The operator targets NPU ARCH 3510 (Ascend 950PR / Ascend 950DT), and performance is compared with the basic template of the matmul operator built into the CANN package.

- [rms_norm] Adds the RmsNorm normalization operator `rms_norm()`: $rstd = 1/\sqrt{mean(x^2)+\epsilon}$, $y = x \cdot rstd \cdot \gamma$; x/gamma/y support bfloat16, float16, and float32, rstd is always float32, the normalization axis is the last K dimensions of x and must match the gamma shape, epsilon defaults to 1e-6, and the return value is `(y, rstd)`; in-kernel adaptively chooses between loading all data into the UB and splitting along columns of the normalization axis based on the UB capacity and data type. The operator targets NPU ARCH 3510 (Ascend 950PR / Ascend 950DT), and performance is compared with the CANN BuiltIn implementation.

- [flash_kda] Adds the Kimi Delta Attention prefill fused operator `flash_kda()`: the operator fuses the activation of the original gate and beta, the L2 normalize of Q/K, and the complete Chunk KDA computation, splits data into 64-token chunks and recurses the state across chunks, and returns `(out, final_state)`; q/k/v/g are BF16, initial_state / A_log / dt_bias are FP32, Dk = Dv = 128, S is an integer multiple of 64, and the operator supports GQA (Nv % Nk == 0) and BNSD/BSND layouts. The operator targets Ascend 950, and performance is compared with the FlashKDA code on H800.

- [voxel_conv] Adds the VoxelConv convolution operator `voxel_conv()`: $C[N,Co,Ho,Wo] = \text{Conv2D}(x[N,Ci,Hi,Wi], filter[Co,CiG,Kh,Kw])$, which comes from the Convolutional Middle Layers of VoxelNet 3D object detection for point clouds; the data formats are NCHW input/output and OIHW weights, x and weight support float16 and bfloat16, grouped convolution with groups>1 is supported, and stride ∈ [1,63], padding on the four sides independently ∈ [0,255], and dilation ∈ [1,255] are independent for H/W. The operator targets NPU ARCH 3510 (Ascend 950DT / Ascend 950PR), and Conv1D and Conv3D are within the scope of future extensions.

- [pointnet_sa] Adds the PointNet Set Abstraction operator `pointnet_sa()`: $feat[K, D_{out}] = \max_{j} \text{MLP}(points[K,j,D_{in}])$, which corresponds to the shared MLP + max-pool module in the SA layer of PointNet++ hierarchical feature learning for point clouds (excluding Farthest Point Sampling and Ball Query); the inputs are points (K,N_per_group,D_in) and weight (D_out,D_in), the output is feat (K,D_out), and float16 and bfloat16 are supported. The operator targets NPU ARCH 3510 (Ascend 950DT / Ascend 950PR).

#### Architecture Refactoring
- [voxel_conv] Renames the operator from `conv2d` to `voxel_conv`, and renames the sample, test, and documentation reference paths accordingly.
