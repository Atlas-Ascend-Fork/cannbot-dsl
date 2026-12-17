# mega_compressor

基于 CANNBotDSL 的压缩算子，融合 KV/gate 投影、softmax pooling、RMSNorm 和 ring-cache 写回。

## 算子介绍

对每个完整压缩组，沿 token 维度计算：

```text
kv = x @ wkv.T
score = x @ wgate.T
pooled = sum(softmax(score) * kv)
output = RMSNorm(pooled, norm_weight, norm_eps)
```

| 特性与约束 | 说明 |
| :--- | :--- |
| 优化 shape | H=5120、D=512、B=1/4，以及 B=2/3、S=6/8 和 BSH S=8192；cmp_ratio=1/2 |
| Decode / MTP | S=1/6/8，验收 start_pos=8192 |
| Prefill | S=8192，验收 start_pos=0 |
| 数据类型 | 快路径使用 BF16；投影和 state_cache 使用 FP32 |
| Layout | BSH `[B,S,H]`、压紧 TH `[T,H]`；TH 的 T 为动态维，覆盖 Decode/MTP 和 Prefill |
| state_cache | FP32 `[blocks,slots,1024]`，按 block table 原地更新 |
| 支持架构 | NPU ARCH 3510；Decode 按当前 stream 的 Mix 核容量分派，BSH 专用 Prefill 至少需要 28 个 Mix block |

实现全部位于 `mega_compressor.py`。Decode 使用独占 partial 和固定顺序归约，不使用 atomicAdd；prefill 也使用固定归约顺序。

普通入口的输入整理、设备权重打包和缺省元数据初始化均使用 DSL。通用 Decode 直接读取有效输入行；流式路径在同一个 Kernel 内准备尾块并直接写最终输出，不通过 PyTorch 补零或复制输出。传入连续的 NPU 元数据可以复用已有 Tensor；图模式仍在捕获前完成准备。

当前实现面向新版 CANNBotDSL 0.8 的显式 Layout 接口：
`Buffer(mem_loc, dtype, make_layout(shape))` 和
`RingBuffer(mem_loc, dtype, make_layout(shape), depth=...)`，
`reinterpret` 通过 `layout=make_layout(shape)` 声明视图。
使用 `RingBuffer.next_write/next_read`，拷贝格式由 Tensor layout 推导，
L0C 到 UB 的双 Vector 分片通过 `partition(dim=0)` 表达。
Cache 行显式 reshape 为二维，部分输出拷贝使用与目标大小一致的源视图。
旧版 `0.8.0+g905abe8` 的 shape 参数接口不再适用；更换 wheel 后需重新编译、预热并捕获图。

## 快速开始

在仓库根目录运行，先加载 CANN 环境并导入 `torch_npu`：

```python
import torch
import torch_npu
from samples.attention.mega_compressor.mega_compressor import mega_compressor, prepare_mega_compressor

B, S, H, D = 1, 8, 5120, 512
x = torch.randn(B, S, H, dtype=torch.bfloat16, device="npu")
wkv = torch.randn(D, H, dtype=x.dtype, device=x.device)
wgate = torch.randn_like(wkv)
gamma = torch.ones(D, dtype=x.dtype, device=x.device)
state = torch.zeros(B, 8, 2 * D, device=x.device)
blocks = torch.arange(B, dtype=torch.int32, device=x.device)
starts = torch.full((B,), 8192, dtype=torch.int32, device=x.device)

output = mega_compressor(
    x, wkv, wgate, state, cmp_ratio=2,
    state_block_table=blocks, start_pos=starts,
    norm_weight=gamma, norm_eps=1e-6,
)
```

重复执行完整 BF16 BSH 输入可使用 `prepare_mega_compressor(...)`：参数同上，但 `gamma` 作为第五个位置参数。准备完成后调用返回对象即可；输入、起点和 cache 可原地更新，形状、权重和 block 映射保持固定。更新权重后重新准备。

Host 构造时查询当前 stream 的核资源，Kernel 从实际 launch 读取 block 数并循环处理逻辑任务。修改设备或 stream 核配额后重新构造 Host／prepared 对象并重新捕获图。

| 参数 | 说明 |
| :--- | :--- |
| `norm_weight` | 可选 `[512]`；不传时只返回 pooling，传入时融合 RMSNorm |
| `norm_eps` | 默认 `1e-20`；整网传入模型实际 epsilon |
| `start_pos` | INT32 `[B]`，随推理更新；prepared prefill 起点须按 ratio 对齐 |
| `seqused` | 可选 INT32 `[B]`，每个请求的有效 token 数 |
| `cu_seqlens` | TH 必传 INT32 `[B+1]`，带前导 0，末项为 T |
| `backend` | `auto` 自动选择；`legacy` 通用调度；`pr221` 强制 BSH 专用路径，必须传入 `norm_weight`，不支持的参数组合会报错 |

省略 `norm_weight` 只做 pooling 时，使用 `backend="auto"` 或 `backend="legacy"`。

每个请求的有效输出数为 `(start_pos + seqused) // ratio - start_pos // ratio`。BSH 输出容量为 `[B,ceil(S/ratio),512]`；TH 有效行连续排列在开头。**S=1、ratio=2、偶数起点没有有效输出，只更新 cache。** Cache 保存未归一化的 KV/gate；ratio=2 的奇数起点会读取上一 token 的历史。

## 整网接入

单文件包使用 `from mega_compressor.mega_compressor import ...`，`mega_compressor`、`prepare_mega_compressor`、`DecodePlan`、`pack_weights`、`THDecodeHost`、`THPrefillHost`、`compile_args` 均从同一文件导入。原 `fused*`、`legacy_execution` 子模块不再保留。

TH 使用 `Dim("T")` 编译：T 是本次输入的总 token 数，即 `cu_seqlens[-1]`，与上下文位置 `start_pos` 无关。B、H=5120、D=512、ratio、slots、epsilon、DecodePlan 和核配额保持静态。连续 BF16 输入及 BF16 `norm_weight` 的普通 `auto` 入口在 T≤256 时使用动态 Decode，T>256 时使用动态 Prefill；BSH 继续使用原有专用路径。

图模式在捕获前调用 `THDecodeHost(...).compile()`，复用同一个 Program 执行不同 T。构造参数 `total` 仅为兼容旧调用保留，不参与特化。工作区为 FP32 `[T,4096]`（默认 DecodePlan），输出容量为 BF16 `[min(T,T//ratio+B),512]`，仅有效输出前缀有定义；cache 容量也可变化，但须至少包含 B 个 block。所有参数须连续，元数据为 NPU INT32。T 改变时重新分配匹配的输入、输出和工作区；改变图内 Tensor 的地址或形状需要重新捕获图，不能直接改变已捕获图的 shape。

```python
from samples.attention.mega_compressor.mega_compressor import DecodePlan, THDecodeHost, pack_weights

# B、gamma、state、wkv、wgate 沿用上面的输入。
plan = DecodePlan()
packed = pack_weights(wkv, wgate, plan)
program = THDecodeHost(B, 0, 2, 8, 1e-6, plan).compile()
try:
    for S in (6, 8, 33):
        T = B * S
        x = torch.randn(T, 5120, dtype=torch.bfloat16, device="npu")
        cu = torch.arange(B + 1, dtype=torch.int32, device="npu") * S
        used = torch.full((B,), S, dtype=torch.int32, device="npu")
        workspace = torch.empty(plan.workspace_shape(T), device="npu")
        output = torch.empty(min(T, T // 2 + B), 512, dtype=x.dtype, device="npu")
        program(x, packed, gamma.view(1, 512), state.view(-1, 1024),
                starts, blocks, workspace, output, cu, used)
finally:
    torch.npu.synchronize()
    program.close()
```

TH 的 B=1/2/3/4/8/16/32 均不再要求 T=B、B×6 或 B×8。支持非对齐 T、空请求、ragged 长度、ratio=1/2 和奇数起点。`cu_seqlens` 须从 0 单调增长至 T，`0 <= seqused[b] <= cu[b+1]-cu[b]`，起点非负，block 映射须指向独立且已分配的 cache block。图内调用由调用方维持这些约束。普通 `mega_compressor` 入口会执行 host 校验，不用于图内调用。

动态 Decode 的 Cube 投影使用 32 行 tile；Vector 后处理使用独立的最多 8 行 tile，整块搬运并归约有效行，合并已完成的输出写回。尾块只读写有效行，跨 tile 的 ratio=2 历史行会保留。`THDecodeHost` 也能运行长 T，但长 T 应使用 `THPrefillHost`，避免小 tile 和逐请求后处理带来的性能损失。

动态 Prefill 的规格为 `Dim("T", min=128)`，沿用 128 行流式投影、L0C→UB 直通及并行后处理。权重保持原始 `[512,5120]` 布局，无须打包；工作区大小与 T 无关，为 BF16 `[256,5120]` 尾块和 FP32 `[B,slots,1024]` cache 暂存。输出及元数据约束与动态 Decode 相同。图模式可在捕获前编译一次，再绑定不同 T 的 Tensor：

```python
from samples.attention.mega_compressor.mega_compressor import THPrefillHost

program = THPrefillHost(B, 2, 8, 1e-6).compile()
tail = torch.empty(256, 5120, dtype=torch.bfloat16, device="npu")
cache_workspace = torch.empty(B, 8, 1024, device="npu")
try:
    for S in (256, 1025, 8192):
        T = B * S
        x = torch.randn(T, 5120, dtype=torch.bfloat16, device="npu")
        cu = torch.arange(B + 1, dtype=torch.int32, device="npu") * S
        used = torch.full((B,), S, dtype=torch.int32, device="npu")
        output = torch.empty(min(T, T // 2 + B), 512, dtype=x.dtype, device="npu")
        program(output, x, tail, wkv, wgate, state, blocks, cu, used,
                starts, cache_workspace, gamma.view(1, 512))
finally:
    torch.npu.synchronize()
    program.close()
```

B=2/3 也支持 BSH S=8192 Prefill，可使用普通入口及 prepared 专用路径，cmp_ratio=1/2；专用路径要求起点按 ratio 对齐。可用 Mix block 为 28～31 时使用 7 组、28 个 block，达到 32 时使用 8 组、32 个 block。每组由 4 个 block 处理一个 256 行 tile，尾轮空闲组仍参与同步。低于 28 时普通 auto 入口走通用路径，prepared Prefill 拒绝启动。

确定性以相同硬件、软件、shape、输入及初始 cache 为前提，不承诺跨编译器版本逐位一致。不同请求须使用独立 cache block，同一工作区/cache 不可重叠写入。

## 精度测试

```bash
pytest test/attention/mega_compressor/test_mega_compressor.py -v
```

覆盖 B1/B4、S1/S6/S8/8192、ratio=1/2，对比 CPU golden，检查输出、完整 cache、未写位置、TH ragged/奇数起点及图重放确定性。性能对照工具与原始记录单独维护，不随算子提交。

B2/B3 的 S6/S8 用例覆盖 BSH 普通入口、prepared、TH 普通入口及图模式，并检查长上下文起点、ragged 长度、空请求与 cache 环绕。
B2/B3 的 BSH S8192 用例覆盖普通入口、prepared、ratio=1/2，以及输出、完整 cache 和图重放确定性。
动态 T 用例在同一个 Program 上顺序运行 Decode、MTP、非对齐长度、S8192 Prefill，再回到 Decode；覆盖 B1/2/3/4、ratio=1/2、空请求、跨 tile pooling、cache 环绕及各 shape 的图重放。
动态 Prefill 模板另验证同一 Program 在 S128/S129/S257/S8192 间切换，检查 ragged、空请求、INT32 边界起点及图重放。

2026-10-28 在 Ascend 950DT 单卡、CANN `9.2.0-beta.2`、Python 3.12.15、
`torch_npu 2.9.0.post8` 下，使用 `dsl-whl.tar` 中的
`cannbot_dsl-0.8.0-cp312-cp312-manylinux_2_28_x86_64.whl` 验证：28 个 NPU 用例全部通过，
28 个验收配置及 4 个 legacy／通用配置全部编译通过。
该 wheel 的 SHA256 为 `f9481b882b7290956cee09dfc3014ad1c62bba77c802288271ecfa0cf5359f99`。

2026-11-03 使用同一 wheel 和 CANN 环境完成检视修复回归：41 个 NPU 用例全部通过。
在原有 28 个用例之外，新增验证 FP16、通用路径奇数起点、默认／CPU 元数据、权重打包布局、
BSH／TH 非连续输入，以及 stream 限制为 28 个 Cube／56 个 Vector 时的专用和通用 Decode。
输出、完整 cache 和未写位置均与 CPU golden 对照，原有图重放确定性检查继续通过。

## Native 打包

`mega_compressor` 已登记到算子清单 `packaging/native/operators.json` 和网络清单
`packaging/net/network.json`，由 Native 构建器直接读取。
打包器通过 `@cbd.aot.export("mega_compressor")` 收集真实的权重打包、BSH Decode、TH Decode 和 Prefill 主计算，使用 CANNBotDSL 0.8.5 及以上版本，导出阶段不分配 NPU Tensor、不执行 Kernel，也不查询当前卡的核配额。

```bash
python packaging/native/build.py --operator mega_compressor
# 构建整组时使用 --group ds41
```

缺省导出 BF16、R2、slots=8、norm_eps=1e-6，共 46 个程序：BSH B1/B4 S1/S6/S8 和 B2/B3 S6/S8 的 28/32 Mix block 变体、BSH B1/2/3/4 S8192 的 28/32 核变体、TH B1/2/3/4 的 28/32 核动态 Decode/Prefill 变体，以及两个权重打包程序。BSH 的 cache_blocks=B；TH 的 T、输出及 cache 容量动态，cu/used/start/table 的内容也在运行时读取。

其他配置可将 `CANNBOTDSL_DS41_PROFILES` 指向 JSON 文件，在 `mega_compressor` 数组中设置 `layout`、`batch`、`seq_len`、`ratio`、`slots`、`cache_blocks`、`norm_eps`、`cube_cores`。TH 不需要 `seq_len` 和 `cache_blocks`；旧 TH profile 中的这两个值兼容接受，但不参与特化。例如只导出 B2、R1 的动态 TH：

```json
{"mega_compressor": [{"layout": "TH", "batch": 2, "ratio": 1, "norm_eps": 1e-6, "cube_cores": 32}]}
```

安装 wheel 后，从 `ops.mega_compressor` 导入同名接口，设置 `CANNBOTDSL_NATIVE_BINARY_MODE=require` 验证必须命中 AOT。动态运行和导出共用 `argument_specs()`；同一 Native 包同时包含 Decode/Prefill 两种动态模板，运行时按 T 选择，无须为每个 T 重新编译。未导出的静态配置在 Native `prefer` 模式下回退 JIT，在 `require` 模式下报错。FP16 通用路径、非连续输入整理、缺省/CPU 元数据初始化目前不属于该 Native 导出目录。旧的 `compile_args(host.run, args)` 按具体 Tensor shape 编译；TH 接入请改为对应 Host 的 `compile()`。

2026-11-03 已完成默认 28 个 Native 变体的实际编译与 wheel 构建；另用 5 个含额外 cache block 的配置验证安装后的 wheel。启用 Native `require` 后，BSH Decode、TH 动态元数据/图重放和 Prefill 在 28/32 核配置下的对应输出与 cache 检查通过，记录到 11 次 Native 命中、0 次回退。
