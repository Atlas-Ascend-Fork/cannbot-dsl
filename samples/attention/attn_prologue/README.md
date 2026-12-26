# attn_prologue

基于 CANNBotDSL 的 MXFP8 attention prologue 融合算子，面向 Ascend 950PR&950DT系列产品。
在一个 MIX kernel 中完成 QA/KV 投影、RMSNorm、QR 动态量化、QB 投影、尾部 RoPE 和 KV cache 写回。
固定生产维度为 `(H,R,D,Dr)=(5120,1280,512,64)`，Q head 数 `N` 支持 16 和 64，支持 decode / prefill 的 `T=batch*sequence` 泛化。

## 功能说明

输入沿 Q 和 KV 两条支路计算。以下 `Deq` 表示结合 E8M0 scale 的逻辑反量化，
`Quant32` 表示沿特征轴每 32 个元素共享 scale 的动态量化，`@` 表示矩阵乘：

```text
X = Deq(x, descale_x)
qa = X @ Deq(wqa, descale_wqa).T                         # [T,R]
kv = X @ Deq(wkv, descale_wkv).T                         # [T,D]

qr_norm = RMSNorm(qa, norm_weight_qr)                   # FP32
qr_bf16 = BF16(qr_norm)                                 # [T,R]
qr_fp8, descale_qr = Quant32(qr_norm)                   # 供 QB 和下游复用
q_proj = Deq(qr_fp8, descale_qr) @ Deq(wqb, descale_wqb).T    # [T,N*D]
q = BF16(TailRoPE(reshape(q_proj, [T,N,D])))

kv_rope = TailRoPE(RMSNorm(kv, norm_weight_kv))
kv_payload, kv_scale = QuantKV32(kv_rope)              # 每 32 元素一个 BF16 scale
kv_cache[cache_index[t] // BS, cache_index[t] % BS, 0, :] =
    concat(ByteView_uint8(kv_payload[t]), ByteView_uint8(kv_scale[t]))
```

三个矩阵乘由 Cube 执行，归约、归一化、量化和 RoPE 由 Vector 执行。
设备矩阵乘直接消费 FP8 payload 和 scale，使用 FP32 中间累加。
QB 的输入是量化后的 QR；KV 使用每 32 元素一个 BF16 scale，payload 与 scale 一起写入 cache。
算子返回 `(q, qr_bf16, qr_fp8, descale_qr)`，后续 attention 计算由其他算子完成。

### RMSNorm 与动态量化

RMSNorm 对每个 token 的完整特征行独立计算，不减均值。QA 的行宽为 R，KV 的行宽为 D：

```text
RMSNorm(v, gamma)[j] = v[j] * gamma[j] / sqrt(mean(v^2) + norm_eps)
```

QR 每 32 个元素共享一个 scale，按组内绝对值最大值确定缩放因子。

```text
amax = max(abs(group))
a = max(amax, 1e-4)
s0 = a * (1/448)
scale = ceil_pow2(s0)                 # 不小于 s0 的最小 2 的幂
payload = E4M3FN(clamp(group / scale, -448, 448))
scale 的编码字节 = exponent(scale) + 127
```

`ceil_pow2` 使用 FP32 指数和尾数位向上取整。全零组的 `a` 取下限 `1e-4`，
因此 scale 为 `2^-22`（E8M0 编码为 105），payload 全 0。E4M3FN 转换采用最近偶数舍入。
相邻两个 scale 成对存储，因此每行 R 个元素对应 `[R/64,2]` 的 scale。

### KV cache 量化与行布局

KV 的每个 token 向量沿 D 轴每 32 个元素一组（D=512 共 16 组），每组使用独立 BF16 scale：

```text
a = max(amax, 1e-4)                          # amax=max(abs(group))，FP32
s0 = a * (1/448)                             # FP32
s_bf16 = ceil_pow2(s0)                       # 不小于 s0 的最小 2 的幂，BF16 存储
s_used = bf16_to_fp32(s_bf16)
payload = E4M3FN(clamp(group / s_used, -448, 448))
```

`ceil_pow2` 由 FP32 指数/尾数位实现（向上取整），不依赖 log2 边界。全零组的
`amax` 被下限抬到 `1e-4`，因此 scale 不为 0、payload 全 0；这是网络原有
`round_scale=True` 口径。

cache 每行固定 544 字节：

```text
字节 0..511    : E4M3FN payload，按 group=32 顺序
字节 512..543  : 16 个 BF16 scale（小端 2 字节），按 group 顺序
```

RoPE 之前量化第 0..13 组；第 14、15 组（元素 448..511）在尾部 RoPE 之后量化。

### 尾部 RoPE

Q 的每个 head 和 KV 向量均保留前 `D-Dr` 维，仅变换最后 Dr 维。位置表为全宽
`[T,Dr]`（输入可为 `[T,1,1,Dr]`），按相邻对 `(2i, 2i+1)` 取 cos/sin，输出保持
interleave 排列：

```text
out[2*i]   = z[2*i] * cos[t,2*i]   - z[2*i+1] * sin[t,2*i]
out[2*i+1] = z[2*i+1] * cos[t,2*i+1] + z[2*i] * sin[t,2*i+1]
```

接口直接接收正常 sin 表，不需要调用方预先加负号；同一 token 的位置表在全部 Q head
上广播。滑窗层使用 `cos_sin["win"]`，压缩注意力层使用 `cos_sin["comp"]`。

## 函数原型

```python
from samples.attention.attn_prologue import attn_prologue, pack_attn_prologue_weights

# 权重加载期完成，直接捕图时传 packed_wqb；wqb 可设为 None。
packed_wqb = pack_attn_prologue_weights(wqb)
q, qr_bf16, qr_fp8, descale_qr = attn_prologue(
    x, wqa, wqb, wkv,
    descale_x, descale_wqa, descale_wqb, descale_wkv,
    norm_weight_qr, norm_weight_kv,
    rope_sin, rope_cos, cache_index, kv_cache,
    norm_eps=1e-6, packed_wqb=packed_wqb,
)
```

仓库内从 `samples.attention.attn_prologue` 导入。单独使用此算子时，将 `samples/attention`
加入 `PYTHONPATH`，使用 `from attn_prologue import attn_prologue`。同一进程固定使用一种源码包名，
以便复用 Torch 注册和编译缓存。安装 Native wheel 后，从 `ops.attn_prologue` 导入。
三个包入口导出 `attn_prologue`、`export_attn_prologue`、`pack_attn_prologue_weights` 和 `NetworkAttnPrologue`。前者执行算子，后者供 Native 构建收集 AOT 编译请求。
加载权重时，可用 `torch_npu.npu_format_cast(weight, 29)` 将 NPU 上的 `wqa`、`wqb`、`wkv` 转换为 FRACTAL_NZ。

## 参数与约束

`T=batch*sequence` 为展平后的 token 数，`H=5120`、`R=1280`、`D=512`、`Dr=64`，
Q head 数 `N` 仅支持 16 和 64，由 QB 权重或 `descale_wqb` 的输出宽度推导。
`P` 是 cache 页数，`BS` 是每页的 token slot 数，两者由调用方指定。
下表均为逻辑形状；NZ 只改变物理布局，不改变权重的逻辑矩阵方向。

| 输入 | 形状 | dtype / 布局 | 含义 |
|---|---|---|---|
| `x` | `[T,H]` | E4M3FN 或 BF16 / ND | token 输入特征；BF16 使用 `descale_x=None` |
| `wqa` | `[R,H]` | E4M3FN / NZ | Q 第一次投影权重 |
| `wqb` | `[N*D,R]` | E4M3FN / NZ 或 `None` | 提供 `packed_wqb` 时可省略 |
| `wkv` | `[D,H]` | E4M3FN / NZ | KV 投影权重 |
| `descale_x` | `[T,H/64,2]` | E8M0 / ND | 输入的分组 scale |
| `descale_wqa` | `[R,H/64,2]` | E8M0 / ND | QA 权重的分组 scale |
| `descale_wqb` | `[N*D,R/64,2]` | E8M0 / ND | QB 权重的分组 scale |
| `descale_wkv` | `[D,H/64,2]` | E8M0 / ND | KV 权重的分组 scale |
| `norm_weight_qr` | `[R]` | FP32 / ND | QR 的 RMSNorm 权重 |
| `norm_weight_kv` | `[D]` | FP32 / ND | KV 的 RMSNorm 权重 |
| `rope_sin`、`rope_cos` | 各 `[T,Dr]` | FP32 / ND | 每个 token 的位置变换系数 |
| `cache_index` | `[T]` | INT64 / ND | 要更新的扁平 cache slot |
| `kv_cache` | `[P,BS,1,544]` | UINT8 / ND | 原地更新的缓存，行宽 544 |
| `norm_eps` | 标量 | host 实数 | 有限正数，默认 `1e-6`，两条支路共用 |

E4M3FN 和 E8M0 分别为 `torch.float8_e4m3fn`、`torch.float8_e8m0fnu`。
输入和权重沿最后一维每 32 个 payload 共享一个 scale；有限 E8M0 编码字节 b 对应 `2^(b-127)`，
其中 `b=0..254`。旧 `int8`/`uint8` 编码载体应通过 `.view(...)` 恢复 FP8 dtype，不能用数值转换替代字节重解释。

| 输出 | 形状 | dtype | 含义 |
|---|---|---|---|
| `q` | `[T,N,D]` | `torch.bfloat16` | QB 投影并完成尾部 RoPE 的最终 Q |
| `qr_bf16` | `[T,R]` | `torch.bfloat16` | RMSNorm 结果的 BF16 表示 |
| `qr_fp8` | `[T,R]` | `torch.int8` | QB 使用的 E4M3FN 编码字节 |
| `descale_qr` | `[T,R/64,2]` | `torch.int8` | 内部 MXFP8 量化的 E8M0 编码字节 |
| 原地更新 `kv_cache` | `[P,BS,1,544]` | `torch.uint8` | payload 512B + 16×BF16 scale，仅改写命中的 slot |

`attn_prologue` 和 `prepared.run` 均返回四项。只需 BF16 QR 的调用方可用
`q, qr_bf16, _, descale_qr = attn_prologue(...)` 解包。第三、四项直接复用 QB 使用的缓冲区，
只返回有效的 T 行。BF16 与 MXFP8 均从 FP32 的 RMSNorm 结果得到，重新量化 `qr_bf16`
可能产生不同的舍入结果。下游采用相同量化规则时，可直接按所需 dtype 解释字节。

```python
qr_pair = (qr_fp8.view(torch.uint8), descale_qr.view(torch.float8_e8m0fnu))
```

需要 E4M3FN dtype 时使用 `qr_fp8.view(torch.float8_e4m3fn)`。

KV 不额外返回 scale，也不返回独立的 K、V 张量。

- 所有输入张量须逻辑连续且位于同一 NPU；调用前设置对应的当前设备。ND 对应 format 0 或 2，NZ 对应 format 29。
- H、R、D 须为 64 的倍数；N 必须为 16 或 64；Dr 为正数且是 16 的倍数，满足 `Dr <= 64`、`Dr <= D/2`。完整验收范围为上述固定生产维度的 T 泛化。
- `kv_cache` 最后一维必须等于 `D + (D/32)*2`（D=512 时为 544）；未命中的 slot 必须逐字节保持不变。
- `x[t]`、位置表和 `cache_index[t]` 须对应同一个 token；算子不从 T 推断位置或所属序列。
- 调用方须保证 `0 <= cache_index[t] < P*BS`，且一次调用内没有重复 slot。host 侧只校验元数据，不读取设备索引值；未命中的 slot 保持原始字节不变。
- 公共入口自动选择分块并查询平台核数，接受可选关键字 `norm_eps` 和 `packed_wqb`。

## 实现说明

### 首次调用直接捕图与 Native AOT

默认 `@export("attn_prologue")` 覆盖 N∈{16,64}、FP8/BF16 两种输入，以及
上界为 `(16,32,48,64,80,96,192,256)` 的动态 T 模板。模板内实际 T 使用同一个 `TOKENS` 符号，
KV cache 的扁平行数 `P*BS` 使用无固定上界的 `CACHE_ROWS` 符号，因此
`T=1,6,8,12,16,24,32` 和不同 cache 页数无需现场生成新变体。
生产 decode 路径在加载权重时预打包 QB。每次函数式调用仅启动一次 MIX kernel，导出与运行共享 TensorSpec。
AIV 在核内量化 BF16 或搬运已有 FP8 和 scale，并处理尾行与 RoPE 表。全部 AIV 的写回完成后，各组 AIC 开始投影。
输入阶段复用后续 QA、KV 归约的 UB 单槽，GM 临时张量仍在调用期分配。旧 Native 产物需重新构建。

在仓库根目录构建并安装包含该算子的 Native wheel：

```bash
python packaging/native/build.py --operator=attn_prologue --no-partial
python -m pip install --no-deps packaging/native/output/cannbot_dsl_ops-*.whl
```

部署时从 `ops.attn_prologue` 导入入口，`ops` 会注册包内 Native 产物。
在模型权重加载期构造 `NetworkAttnPrologue`。随后可以直接调用
`torch.compile(net.compute_win_cache, backend="npugraph_ex", fullgraph=True, dynamic=False)`
返回的函数执行首次 decode，也可以在 `torch.npu.graph(...)` 中首次调用 `compute_win_cache`。
两种方式都无需提前执行 eager decode。网络实例只保存静态权重、预打包 QB 和 gamma。
输入准备、临时空间和输出均在调用期分配，捕图分配由图内存池管理。

首次直接捕图的支持范围是通过容量检查的固定生产几何、`1 <= T <= 256` 的 L1 复用路径。
若输入不满足上述条件或片上容量不足，普通 eager 调用使用可用的通用分块，直接捕图会明确报错。Native 产物须匹配目标芯片；启动核数按本次 stream 配额传入，同一程序可跨配额复用。
可设置 `CANNBOTDSL_NATIVE_BINARY_MODE=require` 验证部署覆盖，缺少匹配产物时直接报错。

下面的回归在没有算子 eager 调用的情况下捕获，检查两种 head 数、FP8/BF16、全部上述常用 T、
不同 cache 页数/地址、交错多图回放、输入刷新，以及网络实例没有新增临时状态：

```bash
python -m pytest test/attention/attn_prologue/test_attn_prologue_capture.py -m npu -v
```

测试默认构建 Native 产物；也可用 `ATTN_PROLOGUE_NATIVE_DIR` 指定已有 Native 目录，
在新的 Python 进程中运行。测试强制 `require` 模式并核对 Native 命中报告。

### 网络适配与 KV 显存预算

模型加载时用原有的 `[K,N]` QB 权重和 scale 构造 `NetworkAttnPrologue`。构造函数从
模型权重直接生成 panel，将 NZ 的物理 padding 和逻辑切片在 CPU 上处理。每层只额外持有
QA/KV 的 NZ 权重、三组 scale、一个 QB panel，以及按需转换的 FP32 gamma。
模型自己的 QB 权重仍可供混合批次、private-circle 或 tail-window 的逐算子回退使用。
若直接对该封装执行通用 eager 路径，封装会从 panel 临时恢复所需的 NZ 权重。

KV 定尺寸之前先构造 window 层。其 `memory_bytes()` 返回相对于模型入参新增的持久
storage 字节数，相同 storage 只计一次。对于 N=64 且 gamma 复用已有 FP32 张量，
每层为 52,715,520 B（50.2734 MiB），其中 QB panel 为 40 MiB。NPU 分配器的对齐开销
可能使 `torch.npu.memory_allocated()` 的实测增量略高。临时工作区由运行时峰值覆盖。

```python
# available_bytes 来自已构造 window 层之后的可用显存测量。
# candidate_layers 仅含尚未构造且与 window 层规格一致的候选层。
per_layer = max(backend.memory_bytes() for backend in window_backends)
count = min(len(candidate_layers), max(0, available_bytes - required_kv_bytes) // per_layer)
reserved_bytes = count * per_layer
kv_budget_bytes = available_bytes - reserved_bytes
```

例如有 2 个已建 window 层、38 个候选层、2263 MiB 可用且 KV 需保底 665 MiB，
可以再接入 31 层，合计 33 层。随后仅为选中的候选层构造封装，每层预打包一次；
decode 直接调用 `compute_win_cache`，适配侧无需 dummy prepare 或替换 `args[4]`。

### 显式 prepared 接口与编译复用

显式 prepared 接口在 capture 外绑定静态权重和规格；每次 `run` 显式传入当前输入，
复用 QA/KV 工作区并返回独立输出。动态模板允许 `1 <= T <= plan.token_count`，静态模板要求 T 一致。
`qb_operand` 可以注入加载期打包的 QB，`wqb=None` 时从 `descale_wqb` 推导输出宽度。
注入 panel 不要求模型 QB 是无 padding 的整块 NZ；panel 的 shape、dtype、device 仍须通过校验。

```python
from samples.attention.attn_prologue.attn_prologue import prepare_attn_prologue

prepared = prepare_attn_prologue(
    **net.projection_inputs(), token_count=16, rope_width=64, qb_operand=net.packed_wqb,
)
q, qr_bf16, qr_fp8, descale_qr = prepared.run(
    x_fp8, descale_x, rope_sin, rope_cos, cache_index, kv_cache, norm_eps=1e-6,
)
```

传入全部逐步输入的兼容形式 `prepare_attn_prologue(x=..., ...).run()` 仍可使用。
两种显式准备形式均拥有持久缓冲，创建时禁止处于 capture 中；直接捕图使用函数式入口。
编译缓存仅持有绑定规格和程序，不保存输入、cache 或临时空间。运行期核数为 launch 的最后一个整数参数。
公开 Torch 算子声明 `kv_cache` 原地修改，提供 Fake/Meta 推导；scale 在 dispatcher 边界以
UINT8 零拷贝视图传递，支持 `npugraph_ex` 的可变参数功能化。

直接把 NZ 权重作为 `torch.compile(..., backend="npugraph_ex")` 的实参时，设置
`options={"clone_input": False}`，或在加载时使用内部 `to_nz` 标记静态地址，避免输入克隆改变
NZ 物理布局。首次捕图前完成 QB 打包，并通过 `packed_wqb` 传入。

### 分块与数据复用

所有路径在每次启动时读取当前 NPU stream 的 Cube 核数配额，并将它作为 host launch 的最后一个整数参数。相同模板可在不同配额下复用已编译程序；设备侧按实际启动块数分配任务。已有 L1 Native 产物需随此签名重新构建。

规划器优先尝试 L1 复用，条件不满足或容量不足时回退通用路径。通用路径在编译时按 KV 投影和 QR 后处理的分块选择 A 阶段流水，按 `tiling.b_resident` 选择 B 阶段驻留或流式策略。每份 tiling 只生成一个设备入口，启动时按当前 stream 配额设置块数。

| 路径 | 选择条件 | 分块与复用方式 |
|---|---|---|
| L1 复用 | 固定生产维度、`1 <= T <= 256`，QB 由预打包 panel 或可打包的 NZ 权重提供，并通过容量检查 | 使用 4 个 K 分区（`split_k=4`），token 块按 16 行对齐，候选不超过 96 行。QA/KV 共享驻留 X 与 L0A，A1/B 复用 L1/L0 通道，QB 使用预打包面板和权重预取。 |
| 通用 split-K | `T <= 256` 且未采用 L1 复用 | 根据形状与容量选择 K 分区数，包含 4 分区优化；各 Cube 输出 FP32 部分和，由 Vector 合并。 |
| 通用 split-T | `T > 256` | 主要沿 token 轴分配任务；大 prefill 在容量允许时采用单个 K 分区，减少工作区与归约开销。 |

通用路径中的 `a1_window` 在容量允许时将更宽的 X/scale 窗口驻留 L1。
`b_resident` 按 token 块复用 QR/scale 和 RoPE 表，跨 head 使用双槽权重预取。
所有候选均检查容量、对齐和 NZ 网格；内部补齐行只服务物理搬运，公开输出仍为 T 行。

### Cube / Vector 流水与同步

通用路径的 `branch` 先发布 QA，再让 Cube 计算 KV 投影，同时让 Vector 归约和量化 QR。
这两段分别有 `tiles_a1_kv` 个投影任务和 `ceil(token_count / bm_a2)` 个 QR 任务。编译时，若两侧都能分给多个任务执行，则选 `branch`；任一侧只有一个任务则选 `shared`，将 QA/KV 投影合在一个队列中。这一策略反映分块结构，实际耗时还取决于启动配额。
例如 H=1024、R=512、16 heads、D=128、Dr=32 时，T=1 与 T=128 都有 16 个 QA 和 4 个 KV 任务。T=1 只有一个 QR 块，选 `shared`。T=128 的 `bm_a2=2`，有 64 个 QR 块，选 `branch`。
QR 就绪后 Cube 进入 QB，Vector 将 KV 后处理穿插在 QB 结果的消费之间，并在末尾补齐剩余 KV 任务。
L1 复用路径同样在 QR 发布后允许 QB 与 KV 后处理重叠。

同步按数据依赖设置：Cube 发布投影工作区，Vector 发布 QR/scale，使用生产者流水排空、同类核汇合和定向通知保证可见性。
Channel 管理 L1/L0/UB 缓冲槽的生产与消费。RoPE 尾块拼装后保留 `vmem_bar("vst_vld")`，
确保同一 VF 内先写入 UB、再读取的顺序。实际重叠程度取决于 shape。

QA/KV 部分和通过 FP32 GM 工作区传递。令 `work_rows=ceil(T/bm_a1)*bm_a1`，则：

```text
ws_qa.shape = [work_rows * split_k, R]
ws_kv.shape = [work_rows * split_k, D]
workspace_bytes = 4 * work_rows * split_k * (R + D)
```

`prepared.workspace_bytes` 只统计这两个交换区，不包含输出、补齐缓冲和预打包权重。
通用 QA split-K 使用补偿求和，降低抵消误差对 RMSNorm 和 FP8 量化的影响；L1 复用路径使用顺序求和。

### 代码定位

| 模块 | 主要实现 |
|---|---|
| 分块规划与路径选择 | [`make_tiling`](impl/attn_prologue_tiling.py) 和 [`run`](impl/attn_prologue_kernel.py)；`prepared.plan` 保留为兼容诊断视图 |
| 物理参数定义 | [缓冲区准备与编译规格](attn_prologue.py)。运行时读取实际张量的形状、dtype 和 ND/NZ 格式；AOT 根据发布模板声明权重规格 |
| 设备入口类 | 函数式 [`FunctionalL1ReuseAttnPrologueKernel`](impl/attn_prologue_kernel_l1_reuse.py)、预绑定 [`L1ReuseAttnPrologueKernel`](impl/attn_prologue_kernel_l1_reuse.py)；[NonL1Reuse](impl/attn_prologue_kernel_non_l1_reuse.py) 的 `GenericBResident`、`GenericBStreaming`（shared）和 `BranchBResident`、`BranchBStreaming`（branch）入口 |
| QA/KV 投影 | 非驻留路径 [`_a1_tile`](impl/attn_prologue_kernel_non_l1_reuse.py) → `_mm_a`；L1 复用路径 [`_resident_a_project`](impl/attn_prologue_kernel_l1_reuse.py) |
| QR 部分和归约 | 非驻留路径 `_acc_partial_qa`；L1 复用路径 [`_acc_all_partials`](impl/attn_prologue_kernel_common.py) |
| QR RMSNorm 与动态量化 | [`_quantize_qr` 和 `_pack_scale`](impl/attn_prologue_kernel_common.py) |
| QB 投影与 Q 写回 | 非驻留路径 [`_stage_b`](impl/attn_prologue_kernel_non_l1_reuse.py)；L1 复用路径 [`_resident_b_cube`](impl/attn_prologue_kernel_l1_reuse.py) |
| KV 归约、后处理与写回 | 非驻留路径 `_service_kv`；L1 复用路径 [`_reduce_normalize_a`](impl/attn_prologue_kernel_l1_reuse.py)；公共 [`_finish_kv_row`](impl/attn_prologue_kernel_common.py) |
| 尾部 RoPE 与跨阶段发布 | 公共 [`_rope_pair` 和 `_publish_qr`](impl/attn_prologue_kernel_common.py)；非驻留 [`_publish_a1`](impl/attn_prologue_kernel_non_l1_reuse.py) |
| 公共入口、编译缓存与 Native 导出 | [`attn_prologue`、`compile_cached` 和 `export_attn_prologue`](attn_prologue.py) |

## 网络侧封装（替换现有 prolog）

`NetworkAttnPrologue` 对现有 `Attention.compute_win_cache(self, x, kv_cache, attn_metadata)`
提供等价入口，网络侧只替换调用：

```python
net = NetworkAttnPrologue(
    wqa, wkv, wqb, descale_wqa, descale_wkv, descale_wqb,
    norm_weight_qr, norm_weight_kv,
    attention_type="win", weight_nz=True, norm_eps=1e-6,
)
win_kv, qr, q = net.compute_win_cache(
    x_bf16, kv_cache, attn_metadata,
    attention_type="win", norm_eps=1e-20,
)
```

- 保持默认的 `weight_nz=True`。构造时将 WQA 和 WKV 转为算子要求的 FRACTAL_NZ 格式，传入 `weight_nz=False` 会触发 `ValueError`。
- `kv_cache` 可以是 `KVCache` 对象，封装层取 `kv_cache.win_kv`。
- `attention_type` 必须按当前层显式传入（`"win"` 取 `cos_sin["win"]`，否则取 `"comp"`）；
  `norm_eps` 使用网络值（通常 `1e-20`），不要沿用默认。
- `cos_sin[key]` 是 `(cos, sin)` 元组；封装层按 `rope_sin=sin, rope_cos=cos` 传给 kernel。

- `x`：BF16 `[T,H]`；生产 decode 的输入量化与尾行填充在投影所在的同一个 MIX kernel 内完成。
- 权重：逻辑 `[K,N]` E4M3，weight_scale `[K/64,N,2]` uint8 E8M0；构造时识别 ND/NZ，
  一次性转置为内部 `[N,K]` 并预打包；gamma 为 BF16，构造时转 FP32。
- `attn_metadata["cos_sin"]`：`{"win": (cos, sin), "comp": (cos, sin)}`，均为
  FP32 `[T,1,1,Dr]`；`attention_type=="win"` 取 `"win"`，否则取 `"comp"`。
- `attn_metadata["cache_slot_mapping"]["win_kv"]`：INT64 展平索引，允许 `-1`/越界；
  无效 slot 只跳过 cache 写回，Q/QR 仍计算。
- 网络包装器仍返回 `(win_kv, qr, q)`，其中 `qr` 为 BF16，`win_kv` 是原地更新的 `kv_cache`。

网络封装每次传入当前 x、位置表、索引和 cache，不持有 prepared 对象。图回放前，
调用方应保留捕图输入和静态权重直到最后一次回放结束，并原地刷新输入张量；新的 cache 地址须重新捕图。
显式 prepared 接口在每次 `run(...)` 传入本次输入。

## 调用示例

安装与当前 Python 版本匹配的 CANNBotDSL 包，并加载 CANN、PyTorch 与 torch_npu 环境。
在仓库根目录运行以下示例；输入构造复用测试工具，生成 `batch=12, sequence=6, T=72` 的数据：

```python
import sys
import torch
import torch_npu
from samples.attention.attn_prologue import attn_prologue

sys.path.insert(0, "test/attention/attn_prologue")
from test_attn_prologue import Case, SharedWeights, make_case_inputs, device_input

torch.npu.set_device(0)
case = Case("decode", 12, 6)
weights = SharedWeights()

def weight_to_nz(weight):
    return torch_npu.npu_format_cast(weight, 29)

inputs = make_case_inputs(case, weights)
step = {
    name: device_input(name, getattr(inputs, name), "npu:0", weight_to_nz)
    for name in ("x", "descale_x", "rope_sin", "rope_cos", "cache_index", "kv_cache")
}
q, qr_bf16, qr_fp8, descale_qr = attn_prologue(**weights.device_fields("npu:0", weight_to_nz), **step, norm_eps=1e-6)
torch.npu.synchronize()
# q 和 qr_bf16 为 BF16 输出，qr_fp8 和 descale_qr 为 MXFP8 字节。step["kv_cache"] 已被更新。
```

## 精度验证

测试实现集中在 [test_attn_prologue.py](../../../test/attention/attn_prologue/test_attn_prologue.py)：
输入构造、独立 CPU golden、FP8 判据、FP64 复核、pytest 用例及批量命令行入口均在此文件。
pytest 直接调用算子，批量运行复用相同的完整输出校验逻辑；每个用例独立生成输入和 cache，同一批次共享权重。
CPU 测试与 `--list` 不加载 NPU 运行时。

在仓库根目录运行：

```bash
# CPU 检查覆盖 FP8 判据及 Q、两种 QR、scale、KV 和未命中 cache 的损坏检测。
bash scripts/ci/run_tests.sh --ops=attention/attn_prologue --mode=cpu
# CI 冒烟包含 64 头 decode 的 T=1、30、72、192。
bash scripts/ci/run_tests.sh --ops=attention/attn_prologue --mode=npu
# 或直接调用 pytest；非默认设备可设置 ATTN_PROLOGUE_TEST_DEVICE=npu:1。
python3 -m pytest test/attention/attn_prologue -m npu -v
# 查看标准矩阵（不需要 NPU）。
python3 test/attention/attn_prologue/test_attn_prologue.py --list
# 单个 decode 用例。
python3 test/attention/attn_prologue/test_attn_prologue.py --case-id decode-b12-s6-t72 --device npu:0 --output results/attn_prologue_smoke.jsonl
# 完整的 17 个 decode 和 21 个 prefill 用例。
python3 test/attention/attn_prologue/test_attn_prologue.py --device npu:0 --output results/attn_prologue_accuracy.jsonl
```

标准矩阵为 decode 的 `batch∈{1,4,8,12,16,32}`、`sequence∈{1,6}`，以及 prefill 的
`batch∈{1,4,8,16,32}`、`sequence∈{1024,2048,4096,8192}`，最大 T 为 262144。
runner 使用当前平台核数，不自动限制为 32 核。

Q 须全部有限，且 `abs(got-ref) > 0.02 + 0.02*abs(ref)` 的元素比例不超过 0.1%。
BF16 QR 须全部有限，逐元素绝对误差不超过 `abs(ref)/128 + 1e-6`。QR scale 须逐字节一致。
FP8 QR 和 KV 与 FP32 参考存在字节差异时，使用独立 FP64 参考进行整行值域复核，最终硬失配须为 0。
未命中的 cache slot 须逐字节保持不变。

源仓库在 2026-09-29 使用 Ascend950PR、32 Cube / 64 Vector完成以下验证（非本次迁移的重跑范围）：
32/32 标准用例、14 个边界用例、35 项输入契约检查全部通过。
另通过 12 次缓冲区预填异常值后的重复运行检查，用于确认计算不依赖缓冲区初始值；
编译缓存复用和 3 个运行时 `norm_eps` 值也通过验证。
Q 最大超差比例为 0.009741%，QR/KV 值域硬失配和未命中 cache 改写均为 0。

## 性能

以下为融合输入准备前在 32 Cube / 64 Vector 环境的历史记录，不含输入准备。当前函数式单核计时应包含输入准备。
每次调用前使用 256 MiB FP16 缓冲区执行 ArgMax 读操作驱逐 L2，并同步；每例采集 10 次目标 kernel 设备耗时，取中位数。
编译、输入准备和驱逐操作均排除在计时之外。`torch.npu.empty_cache()` 不能替代 L2 驱逐。

| T | 耗时中位数（µs） | 极差 / 中位数 |
|---:|---:|---:|
| 1 | 40.61 | 16.68% |
| 72 | 45.45 | 8.94% |
| 192 | 59.05 | 6.55% |
| 1024 | 241.05 | 1.80% |
| 2048 | 445.29 | 1.23% |
| 4096 | 882.45 | 1.06% |
| 262144 | 53604.47 | 1.66% |

采集时未锁定频率；T=1 在复测与独立采集中仍有较大波动，仅作参考。
这些数据为当前版本绝对耗时，不用于推断相对历史版本的稳定收益。
以上为源仓库历史性能记录，不代表本次 CI 验证进行了性能复测。
