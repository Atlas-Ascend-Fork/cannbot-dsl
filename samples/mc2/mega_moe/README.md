# HY4 MegaMoE

## 功能说明

本样例实现单机 8 卡专家并行的融合 MoE：路由专家使用 A8W4（FP8 激活、E2M1 权重），
共享专家使用 A8W8（FP8 激活、FP8 权重）。每卡 48 个 token，Top-K 为 16，全局 512 个 expert，
每卡持有 64 个 expert；路由 hidden 为 1536，共享 hidden 为 3072，中间维为 1536。
输入按 MX 格式量化为 E4M3FN 激活与 E8M0 scale，算子输出共享专家 BF16 结果、路由结果 FP8 字节及
对应 scale。

执行链路：

```text
输入激活/权重 -> [dispatch] 路由索引与 token 分发
              -> [GMM1] 路由专家 gate/up
              -> [SwiGLU + MX 量化]
              -> [GMM2] 路由专家 down
              -> [combine] 按原 token 跨 rank 汇总
共享专家路径与路由路径在同一 fusion kernel 内并行执行。
```

当前实现使用固定静态配置：`TOKEN_COUNT=48`、`TOP_K=16`、`WORLD_SIZE=8`、`LOCAL_EXPERTS=64`，
并要求设备提供 32 个 AIC 与 64 个 AIV。AIC/AIV 数由
由 `MegaMoE` / `MegaMoeCommContext` 在运行时通过 `get_platform_info()` 获取；
换用不同规格设备时需同步修改并重新验证布局。

## 函数原型

```python
from samples.mc2.mega_moe.comm_context import MegaMoeCommContext
from samples.mc2.mega_moe.mega_moe.layout import COMPUTE_WORKSPACE_BYTES
from samples.mc2.mega_moe.mega_moe.api import mega_moe

context = MegaMoeCommContext(group, group_name, max_bs=48, top_k=16)
workspace = torch.empty(COMPUTE_WORKSPACE_BYTES, dtype=torch.int8, device="npu")

shared_output, routed_q, routed_sf = mega_moe(
    shared_input_q, shared_input_sf,
    routed_input_q, routed_input_sf,
    topk_ids, topk_weights,
    shared_gate_up, shared_gate_up_sf,
    shared_down, shared_down_sf,
    expert_gate_up, expert_gate_up_sf,
    expert_down, expert_down_sf,
    smooth,
    workspace,
    context,
    clamp=10.0,
    scale_alg=0,
)
```

`MegaMoeCommContext` 负责通信 window、peer 连接和设备 rank 描述符；`workspace` 是调用方持有的
临时计算区，不包含通信状态。所有 rank 必须集体构造 context，并在全部调用和图重放结束后关闭。

## 参数与约束

### `MegaMoeCommContext(group, group_name, *, max_bs=48, top_k=16)`

| 参数 | 说明 |
| --- | --- |
| `group` | 已初始化的 EP8 HCCL `ProcessGroup`，world size 必须为 8 |
| `group_name` | 调用方提供的 HCCL communicator name |
| `max_bs` | 固定为 48 |
| `top_k` | 固定为 16 |

构造要求所有 rank 以相同顺序执行；context 不负责销毁传入的 process group。
设备要求 32 AIC / 64 AIV。

### `mega_moe(...)` 输入

| 参数 | 输入/输出 | 逻辑 shape | dtype |
| --- | --- | --- | --- |
| `shared_input_q` | 输入 | `[48, 3072]` | FP8 E4M3 |
| `shared_input_sf` | 输入 | `[48, 48, 2]` | UINT8 |
| `routed_input_q` | 输入 | `[48, 1536]` | FP8 E4M3 |
| `routed_input_sf` | 输入 | `[48, 24, 2]` | UINT8 |
| `topk_ids` | 输入 | `[48, 16]` | INT32 |
| `topk_weights` | 输入 | `[48, 16]` | FP32 |
| `shared_gate_up` | 输入 | `[12, 256, 3072]` | FP8 E4M3 |
| `shared_gate_up_sf` | 输入 | `[12, 48, 256, 2]` | UINT8 |
| `shared_down` | 输入 | `[12, 256, 1536]` | FP8 E4M3 |
| `shared_down_sf` | 输入 | `[12, 24, 256, 2]` | UINT8 |
| `expert_gate_up` | 输入 | `[64, 12, 256, 768]` | UINT8（FP4 载体） |
| `expert_gate_up_sf` | 输入 | `[64, 12, 24, 256, 2]` | UINT8 |
| `expert_down` | 输入 | `[64, 6, 256, 768]` | UINT8（FP4 载体） |
| `expert_down_sf` | 输入 | `[64, 6, 24, 256, 2]` | UINT8 |
| `smooth` | 可选输入 | `[64, 1536]` | FP32；传 `None` 时使用 workspace 内的临时区 |
| `workspace` | 输入 | 一维，至少 `COMPUTE_WORKSPACE_BYTES` | INT8；512 字节对齐 |
| `comm_context` | 输入 | `MegaMoeCommContext` | - |
| `clamp` | 关键字参数 | 标量，默认 `10.0` | FP32 |
| `scale_alg` | 关键字参数 | `0` 或 `1` | INT |

### `mega_moe(...)` 输出

| 参数 | shape | dtype |
| --- | --- | --- |
| `shared_output` | `[48, 3072]` | BF16 |
| `routed_q` | `[48, 1536]` | UINT8（FP8 字节） |
| `routed_sf` | `[48, 24, 2]` | UINT8 |

约束：

- 所有输入、输出和 workspace 必须位于同一 NPU、连续 ND 布局。
- `workspace` 由调用方分配，不能与输入或通信描述符重叠。
- `comm_context` 在算子调用和图重放期间必须保持打开，所有 rank 完成后才能关闭。
- 权重是 packed 布局，不是逻辑 ND 权重；测试侧由 `test/mc2/mega_moe/cpu_golden.py` 的
  `Golden.get_packed_model()` 生成。
- 固定配置，不支持动态 token 数、动态 Top-K 或动态 expert 数。

## 代码入口

| 路径 | 用途 |
| --- | --- |
| [comm_context/](comm_context/) | 注册通信 window、建立 peer 连接并持有设备 rank 描述符 |
| [mega_moe/](mega_moe/) | 融合 kernel、计算阶段、通信布局与 peer 表 |
| [test/mc2/mega_moe/program_artifact.py](../../../test/mc2/mega_moe/program_artifact.py) | native program 签名缓存：源码摘要校验、保存与复用 |
| [test/mc2/mega_moe/compile.py](../../../test/mc2/mega_moe/compile.py) | CPU 预编译入口；默认只 warm DSL 缓存，指定 `--program-dir` 时生成单个 `mega_moe.so` |
| [test/mc2/mega_moe/precision.py](../../../test/mc2/mega_moe/precision.py) | 8 卡 eager 输出精度校验 |
| [test/mc2/mega_moe/graph.py](../../../test/mc2/mega_moe/graph.py) | 8 卡 torch.compile 图模式精度校验 |
| [test/mc2/mega_moe/perf.py](../../../test/mc2/mega_moe/perf.py) | ACLGraph 性能采集、profiler 审计与可选 program 对比（手动入口） |
| [test/mc2/mega_moe/cpu_golden.py](../../../test/mc2/mega_moe/cpu_golden.py) | `Golden` 类：逻辑模型、packed 权重、参考结果与比较 |
| [test/mc2/mega_moe/test_mega_moe.py](../../../test/mc2/mega_moe/test_mega_moe.py) | pytest 入口：CPU Golden + NPU eager/图模式 |

API 直接按模块导入：

```python
from samples.mc2.mega_moe.comm_context import MegaMoeCommContext
from samples.mc2.mega_moe.mega_moe.api import mega_moe
```

## 实现说明

- `comm_context/`：分配并注册通信 window，建立岛内 UB_MEM 和跨岛 PCIE/UB_MEM 连接，初始化
  peer address table，并生成设备 rank 描述符；不保存模型或计算张量。
- `mega_moe/kernel.py`：`MegaMoE` host 类、kernel 入口和 AIC/AIV 语义调度。
- `mega_moe/routing.py`：路由 metadata、inverse route 和任务划分。
- `mega_moe/dispatch.py`：本地 token/scale 发布与远端拉取。
- `mega_moe/shared_expert.py`：shared expert 的 G1 -> activation -> G2。
- `mega_moe/routed_expert.py`：routed expert 的 GMM1 -> activation -> GMM2 及权重准备。
- `mega_moe/combine.py`：partial 发送、接收和 owner combine。
- `mega_moe/vector_math.py`：量化、SwiGLU 和 combine 的纯向量数学。
- `mega_moe/comm_contract.py`：通信协议的 wire-format、scratch 和调度常量。
- 同步状态（epoch、peer table、inbox）位于通信 window；计算 scratch 位于调用方 workspace，
  生命周期和地址由调用方管理。
- `mega_moe/config.py` 定义 `MegaMoEConfig` 和 `QuantConfig` 等数值配置。
- `mega_moe/tensor_contract.py` 描述与平台无关的 shape、dtype 和 wire-format 常量；
  `mega_moe/layout.py` 在其上派生通信 window 和 compute workspace 布局。
- `mega_moe/peer_sync.py` 提供 peer、epoch、descriptor、credit 和 DMA 同步原语。

## 环境准备

以下命令从仓库根目录运行，使用本机 Conda 环境和 CANN 安装路径。

```bash
source /data/shared/miniconda3/etc/profile.d/conda.sh
conda activate hjp_py312
source "$HOME/Ascend/cann/set_env.sh"
export PYTHONPATH="$CONDA_PREFIX/lib/python3.12/site-packages:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export CANNBOTDSL_CACHE_DIR=/tmp/mega_moe_cache
export CANNBOTDSL_NPU_ARCH=dav-3510
export CPATH="$ASCEND_HOME_PATH/python/site-packages/cannbotdsl/include${CPATH:+:$CPATH}"
```

本机 PyPI `cannbot-dsl 0.8.4` wheel 缺少 `_comm_native` 原生通信扩展。启动前把 Toolkit 的
`cannbotdsl` 目录追加到已导入包的搜索路径，使 spawn 子进程同样可见：

```bash
mega_moe_bootstrap_dir=$(mktemp -d /tmp/mega_moe_bootstrap.XXXXXX)
cat > "$mega_moe_bootstrap_dir/sitecustomize.py" <<'PY'
import os
from pathlib import Path
import cannbotdsl

toolkit_package = Path(os.environ["ASCEND_HOME_PATH"]) / "python/site-packages/cannbotdsl"
cannbotdsl.__path__.append(str(toolkit_package))
PY
export PYTHONPATH="$mega_moe_bootstrap_dir:$PYTHONPATH"
```

## 离线编译

离线编译不访问 NPU。默认只把编译结果写入 DSL 缓存；指定 `--program-dir` 时额外生成单个
`mega_moe.so`，所有 rank 共用这份产物。预编译和上板必须使用相同的 `scale_alg`、`smooth`、
`clamp`、CANN/DSL 版本、目标架构和缓存目录。

```bash
# 只 warm DSL 缓存
python test/mc2/mega_moe/compile.py --cache-only

# 生成可复用 program
python test/mc2/mega_moe/compile.py \
  --program-dir /tmp/mega_moe_programs --scale-alg 0 --no-smooth --clamp 10.0
```

`--cache-dir` 或 `CANNBOTDSL_CACHE_DIR` 必须提供。`--aic-count` / `--aiv-count` 用于平台查询
不可用或需要显式核对时；实际值必须与布局要求的 32 AIC / 64 AIV 一致。

## 精度验证

CPU Golden 检查：

```bash
python -m pytest test/mc2/mega_moe/test_mega_moe.py -m "not npu" -q
```

8 卡精度（eager + torch.compile 图模式）：

```bash
python -m pytest test/mc2/mega_moe/test_mega_moe.py -m npu -q
```

`precision.py` 默认运行全部 6 条 standard 路由，`scale_alg=0`、`smooth=false`；可用
`--scale-alg`、`--smooth/--no-smooth`、`--clamp` 和 `--cases` 调整配置。`graph.py` 使用
`torch.compile` 自行编译，不接受离线编译产物。测试侧权重和参考结果全部由 `Golden` 生成，
包括 packed 权重、激活输入和 CPU reference。

已验证：

- CPU：packed 权重 shape、Golden reference 自洽
- NPU：8 卡 eager 6 条路由、8 卡 `torch.compile` 图模式

## 性能

`perf.py` 为手动性能入口，不进入默认 CI：

```bash
python test/mc2/mega_moe/perf.py \
  --output-dir /tmp/mega_moe_perf \
  --profile-dir /tmp/mega_moe_perf_profile \
  --program-dir /tmp/mega_moe_programs
```

采集 ACLGraph batch 执行下的冷 L2 样本，输出 `p50/p95/p99/max`、逐 rank 样本和 profiler
trace；`--profile` 打开 Level1/AIC pipe 指标。`--compare-program-dir` 可对比两份
`mega_moe.so`。性能结果不替代精度结论，当前不纳入 CI。
