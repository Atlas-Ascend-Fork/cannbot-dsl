# attn_epilogue

Ascend 950PR/950DT（ARCH 3510）上的本地 attention 输出投影：将 inverse RoPE、
两次 MXFP8 激活量化和两级 Matmul 融合为一个设备 kernel。接口和编译位于
[attn_epilogue.py](attn_epilogue.py)，切分位于 [attn_epilogue_tiling.py](attn_epilogue_tiling.py)，
设备流水位于 [attn_epilogue_kernel.py](attn_epilogue_kernel.py)。

## 接口

```python
from samples.attention.attn_epilogue.attn_epilogue import attn_epilogue

out = attn_epilogue(x, woa, wob, descale_woa, descale_wob, rope_sin, rope_cos)
```

导入算子会注册 `torch.ops.cannbotdsl.attn_epilogue`，可用同一组参数直接调用。
支持任意 `T >= 1`，受设备内存限制；普通执行返回具有独立存储的 BF16 `[T,5120]`。
NG 表示本算子处理的本地分组数；算子只计算这些分组的输出投影，不执行跨卡通信或结果聚合。

| 场景 | 输入 x | 第二级 K |
| :--- | :--- | ---: |
| NG=8 | `[T,64,512]` | 8192 |
| NG=2 | `[T,16,512]` | 2048 |
| NG=1 | `[T,8,512]` | 1024 |

每组含 8 个 head，固定 `F=4096`、`O_LORA=1024`、`DIM=5120`。

| 参数 | ND 权重时的逻辑 shape | NZ 权重时的逻辑 shape | dtype |
| :--- | :--- | :--- | :--- |
| `x` | `[T,NG*8,512]` | 同左 | BF16 |
| `woa`（FP8） | `[NG,1024,4096]` | `[NG,4096,1024]` | FP8 E4M3FN |
| `woa`（FP4，按字节计） | — | `[NG,1024,2048]` | uint8 打包的 FP4 E2M1 |
| `wob` | `[5120,NG*1024]` | `[NG*1024,5120]` | FP8 E4M3FN |
| `descale_woa` | `[NG,1024,64,2]` | FP8 `[NG,64,1024,2]`，FP4 `[NG,1024,64,2]` | FP8 E8M0FNU |
| `descale_wob` | `[5120,NG*16,2]` | `[NG*16,5120,2]` | FP8 E8M0FNU |
| `rope_sin`、`rope_cos` | `[T,64]` | 同左 | FP32 |

双 FP8 权重同时使用 ND 或同时使用 NZ。FP8 NZ 使用标准 `FRACTAL_NZ`，权重按 `(K,N)` 排列。
FP4 `woa` 使用 `FRACTAL_NZ_C0_16`，搭配 FP8 NZ `wob`。激活和 scale 始终使用 ND，
FP4 的 `descale_woa` 为 `[NG,1024,64,2]`。所有输入须连续、位于同一 NPU，并符合表中的形状和类型。

入口通过 `torch_npu.get_npu_format` 识别权重布局。若从 uint8 文件加载 scale，
使用 `.view(torch.float8_e8m0fnu)` 恢复位模式。

## 计算与调度

inverse RoPE 仅处理每个 head 的最后 64 维，前 448 维保持原值。尾部按相邻元素配对，
在 FP32 中计算 `even'=even*cos+odd*sin`、`odd'=odd*cos-even*sin`，再舍入为 BF16。
sin/cos 表按 `[s0,s0,s1,s1,...]` 重复。MX 量化沿 K 每 32 个元素使用一个 E8M0 scale。

```text
A   = BF16(inverse_rope(x))
Y_g = BF16(MXMatmul(Q32(A_g), WoA_g.T))
out = BF16(MXMatmul(Q32(concat_groups(Y_g)), WoB.T))
```

MM1 在 FP32 中累加，并在 QuantY 前先舍入为 BF16。FP32 tile 通过 Fixpipe 直接交付配对
AIV，省去 BF16 中间 Y 的 GM 缓冲。内部只保留 Aq、A-scale、Yq、Y-scale 四个字节工作区。

实现通过显式 layout、RingBuffer 和 copy_options 管理片上缓冲和数据搬运，并启用 MX Matmul。
Fixpipe 按完整 tile 的两个半帧交付 AIV，每个 AIV 独立裁剪有效行；空分片仍消费接收槽，
完成所有权交接，但不写入 GM。尾块不依赖按 T 或平台枚举的配置。

M/N/K tiling 根据 T、矩阵维度、当前 stream 核配额及 ARCH 3510 的 L0/L1/UB 容量推导，
没有按 T 或设备名称列举配置。MM1 的 N 分块对齐完整 MX scale 字节对；满足生产者覆盖条件时，
QuantA 和 MM1 按 K slab 流水。Cube 缓冲复用和 QuantY → MM2 的数据/scale 就绪依赖保留显式同步。

编译缓存按 T 的容量分段、其余输入 shape、dtype、ND/NZ 布局、设备和当前 stream 的 AIC 核数复用编译句柄。
NCHW 等映射到同一 ND 规格的格式标记共用缓存键。
每次执行为四个工作区和输出分配张量，图捕获时使用图内存池。跨 stream 的依赖由调用方建立。
JIT 首次调用包含编译开销，可先预热。
当前提供前向实现，不提供反向。

## 动态 T

编译规格使用共享的 `cbd.Dim("T", ...)`，设备代码从输入读取实际 T，并据此计算有效行、
工作区组步长和 M tile 数量。调用时传入实际 T 行，返回 `[T,5120]`。

| T 范围 | 编译分段 | 行为 |
| :--- | :--- | :--- |
| 1–256 | 每 16 行一个容量分段，如 1–16、17–32、65–80 | 同段共用一个产物，按容量选择静态片上资源和流水参数 |
| >256 | 一个通用分段 | 共用固定 M/N/K 分块，运行时遍历实际 M tile |

同一 NG、量化模式、布局、设备及核配额下，最多编译 17 个分段。
例如 T=72 与 T=80 共用一个产物；T=96 与 T=120 分属不同分段。
未预编译的分段首次使用时触发 JIT，之后段内改变 T 不再编译。

默认 Native 导出对 NG=8 选择覆盖 T=64–128 的五段：49–64、65–80、81–96、97–112、113–128。
T=64 与 T=49–63 共用首段产物。NG=1、NG=2 各导出 1–16 一段。
每段包含双 FP8 ND、双 FP8 NZ、FP4 WOA/FP8 WOB NZ 三种模式及 28/32 核配置，共 42 个产物。
自定义 `CANNBOTDSL_DS41_PROFILES` 仍可填写具体 T；同段会自动去重。
T>256 不加入默认预编译列表。

动态 T 指设备产物的运行时维度。`NPUGraph` 捕获仍对应当次输入缓冲和 shape；
改变 T 时，图框架可能重新建图，但同段不会重新编译 DSL 设备产物。

## 权重准备

转换只在初始化时执行，不能放进被测 forward。按字节转换可避免部分 CANN 版本对 FP8/E8M0
设备转置的限制，且不会改变量化值。

```python
import torch
import torch_npu


def weight_to_nz(weight):
    """Preserve quantized bytes while converting logical (N,K) to standard NZ (K,N)."""
    kn = weight.view(torch.uint8).cpu().transpose(-2, -1).contiguous()
    return torch_npu.npu_format_cast(kn.npu().view(torch.float8_e4m3fn), 29)


wa_nz = weight_to_nz(wa_nd)
wb_nz = weight_to_nz(wb_nd)
sa_kn = sa_nd.view(torch.uint8).cpu().permute(0, 2, 1, 3).contiguous().npu()
sb_kn = sb_nd.view(torch.uint8).cpu().permute(1, 0, 2).contiguous().npu()
out = attn_epilogue(x, wa_nz, wb_nz,
    sa_kn.view(torch.float8_e8m0fnu), sb_kn.view(torch.float8_e8m0fnu), sin, cos)
```

FP4 `woa` 从行主序的 `[NG,1024,2048]` 权重转换，每字节含两个 FP4 值。
在 NPU 上使用 `uint8` 载体，官方 `npu_format_cast` 返回的实际格式为 `FRACTAL_NZ_C0_16`（50）。
WOA scale 使用原来的 ND 排布，WOB 及其 scale 按上面的 FP8 NZ 示例准备。

```python
wa_nz = torch_npu.npu_format_cast(
    wa_fp4.view(torch.uint8), torch_npu.Format.FRACTAL_NZ,
    customize_dtype=torch.float8_e4m3fn, input_dtype=torch.float4_e2m1fn_x2,
)
out = attn_epilogue(x, wa_nz, wb_nz, sa_fp4, sb_kn.view(torch.float8_e8m0fnu), sin, cos)
```

FP4 NZ 的调用入口通过同址 `[NG,128,16384]` 字节视图搬运 `C0_16` 权重。

## 图模式

支持 `torch.npu.NPUGraph`，也支持 `torch.compile` 的 `npugraph_ex` 后端。
模型中可将量化权重及 scale 注册为固定的 buffer，保留权重的 NZ 存储。

```python
class Projection(torch.nn.Module):
    """Keep quantized weights as fixed graph parameters."""

    def __init__(self, woa, wob, sa, sb):
        """Retain the initialized NPU tensors without converting their formats."""
        super().__init__()
        for name, value in zip(("woa", "wob", "sa", "sb"), (woa, wob, sa, sb)):
            self.register_buffer(name, value)

    def forward(self, x, sin, cos):
        """Project the current activations with the fixed quantized weights."""
        return attn_epilogue(x, self.woa, self.wob, self.sa, self.sb, sin, cos)


model = torch.compile(
    Projection(woa, wob, descale_woa, descale_wob).eval(),
    backend="npugraph_ex", fullgraph=True, dynamic=False,
)
out = model(x, rope_sin, rope_cos)
```

同一模型跨 T 使用时可设 `dynamic=True`。
图回放的输出缓冲遵循后端的静态复用语义；跨回放保留结果时，先用 `out.clone()` 保存。

若直接编译七参数函数，并把 NZ 权重作为调用实参，使用后端的 `clone_input=False`。

```python
compiled_op = torch.compile(
    attn_epilogue, backend="npugraph_ex", fullgraph=True, dynamic=False,
    options={"clone_input": False},
)
out = compiled_op(x, woa, wob, descale_woa, descale_wob, rope_sin, rope_cos)
```

此时使用固定输入缓冲区更新数据，保持 NZ 权重的存储地址不变；替换权重存储后重新建图。
当前 torch_npu 后端默认克隆用户输入时可能把 NZ 转为 ND，随后尝试不支持的 FP8
NZ 格式复制。该过程位于算子外部。
ND 实参可使用后端默认配置。算子不修改全局格式开关，也不在 forward 中重新打包权重。

## 测试

[test_attn_epilogue.py](../../../test/attention/attn_epilogue/test_attn_epilogue.py) 覆盖三种 NG、ND/NZ、尾块、
NPUGraph、npugraph_ex、官方转换的 FP4 WOA `FRACTAL_NZ_C0_16` 以及 Meta 输出推导。

```bash
# 使用仓库公共 marker 选择 CPU / NPU 阶段。
python3 -m pytest -q test/attention/attn_epilogue -m 'not npu'
ASCEND_RT_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 \
  python3 -m pytest -q test/attention/attn_epilogue -m npu
```

当前代码要求 `cannbot-dsl>=0.8.2`，以及匹配的 CANN 和 torch_npu。
完整精度、压力、性能和原始 profiling 由仓外开发验证脚本维护，线上 CI 不收集这些脚本。

## 使能融合前后的性能

在 Ascend 950DT_9582（32 AIC、64 AIV、128 MiB L2）上使用 CANN 9.3.0 和 DSL 0.8.4 测量。
两条路径使用相同的激活、量化权重和布局。双 A8W8 的原生链路依次执行 inverse RoPE、MX 量化、MM1、MX 量化和 MM2。
WOA4/WOB8 的原生链路逐组调用 `aclnnQuantMatmulWeightNz` 完成 MM1，计入组数据重排和结果拼接。使能融合后，每次调用执行一个设备 kernel。

| NG | T | MM1 / MM2 精度 | 权重布局 | 原生链路（µs） | 使能融合（µs） | 加速比 |
| ---: | ---: | :--- | :--- | ---: | ---: | ---: |
| 1 | 16 | A8W8/A8W8 | ND | 39.48 | 26.34 | 1.50× |
| 1 | 16 | A8W8/A8W8 | NZ | 33.40 | 24.34 | 1.37× |
| 2 | 16 | A8W8/A8W8 | ND | 42.49 | 20.46 | 2.08× |
| 2 | 16 | A8W8/A8W8 | NZ | 35.50 | 20.80 | 1.71× |
| 8 | 72 | A8W8/A8W8 | ND | 61.42 | 41.66 | 1.47× |
| 8 | 80 | A8W8/A8W8 | ND | 61.70 | 42.62 | 1.45× |
| 8 | 96 | A8W8/A8W8 | ND | 64.63 | 45.36 | 1.42× |
| 8 | 120 | A8W8/A8W8 | ND | 70.57 | 50.01 | 1.41× |
| 8 | 72 | A8W8/A8W8 | NZ | 58.58 | 39.42 | 1.49× |
| 8 | 80 | A8W8/A8W8 | NZ | 58.21 | 40.14 | 1.45× |
| 8 | 96 | A8W8/A8W8 | NZ | 60.66 | 48.16 | 1.26× |
| 8 | 120 | A8W8/A8W8 | NZ | 65.17 | 55.69 | 1.17× |
| 8 | 72 | A8W4/A8W8 | NZ | 125.34 | 38.09 | 3.29× |
| 8 | 80 | A8W4/A8W8 | NZ | 125.01 | 38.90 | 3.21× |
| 8 | 96 | A8W4/A8W8 | NZ | 129.74 | 45.64 | 2.84× |
| 8 | 120 | A8W4/A8W8 | NZ | 136.84 | 52.57 | 2.60× |

每种场景交替回放两条路径的 NPU 图，各测 10 次。每次回放前以 256 MiB ReduceSum 软件驱逐 L2。
表中耗时为 msprof 采集的设备 kernel 时长之和的均值，驱逐、输入恢复、权重预处理和编译均在计时区间外。
加速比为原生链路耗时除以融合耗时，表中所有场景的 BF16 输出均逐位一致。

## Native 安装包

共享 [Native 构建工程](../../../packaging/README.md) 的源码清单包含接口、切分和 kernel 三个文件。

按打包说明准备环境后，在仓库根目录构建并安装。下例使用 Python 3.12、Linux x86_64，具体文件名以构建输出的 `Wheel:` 路径为准。

```bash
python3 packaging/native/build.py --operator=attn_epilogue
python3 -m pip install --force-reinstall --no-deps packaging/native/output/cannbot_dsl_ops-0.3.0-cp312-cp312-linux_x86_64.whl
```

安装后通过 `from ops.attn_epilogue import attn_epilogue` 导入。默认预编译范围见[动态 T](#动态-t)。
未覆盖的分段默认回退 JIT。可用 `CANNBOTDSL_DS41_PROFILES` 指向一个配置文件，覆盖默认集合。

```json
{"attn_epilogue":[{"block_num":32,"ng":2,"first_fp4":true,"weight_format":"nz","tokens":[1,7,16]}]}
```

`weight_format` 同时指定两级权重的布局。FP4 WOA 只接受 `nz`。
可用 `CANNBOTDSL_NATIVE_BINARY_MODE=require` 检查二进制覆盖，用
`CANNBOTDSL_NATIVE_BINARY_REPORT=/path/to/report.json` 保存命中记录。
Native 产物使用与部署环境匹配的 DSL 构建。
