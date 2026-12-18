# mega_mla 测试

算子接口和输入约束见[样例说明](../../../samples/attention/mega_mla/README.md)。
测试、独立 PyTorch 参考和性能采集位于 [`test_mega_mla.py`](test_mega_mla.py)。
以下命令均从仓库根目录执行。

## 环境要求

主机侧测试需要 CANNBotDSL、pytest 和 PyTorch 2.7 及以上（同时具有 `float8_e4m3fn` 与 `float8_e8m0fnu`）。AOT 编译需要 CANN 与
CANNBotDSL 的 Layout 资源接口（`Buffer/RingBuffer(mem_loc, dtype, layout, ...)`）；
设备测试还需要配套 torch_npu 和 Ascend 950 NPU。发行包从
[PyPI 公开发行页](https://pypi.org/project/cannbot-dsl/) 获取，安装步骤见
[环境准备](../../../docs/zh/guide/getting-started/environment.md)。
设备测试默认使用当前流可用的 Cube/Vector 配对核数；`selected_grid` 用例显式覆盖少核、奇数核和非整除核数，
超过设备物理核数的设备用例会跳过。AOT 与 NPU 分组建议在独立进程执行。

## 运行

```bash
python -m pytest test/attention/mega_mla --collect-only -q
python -m pytest test/attention/mega_mla -m 'not npu and not ascendc_toolchain' -q
python -m pytest test/attention/mega_mla -m ascendc_toolchain -q
ASCEND_RT_VISIBLE_DEVICES=0 python -m pytest test/attention/mega_mla -m npu -q
```

也可通过测试脚本的 `test` 子命令传入 pytest 参数。

```bash
python test/attention/mega_mla/test_mega_mla.py test --collect-only -q
```

## 接口覆盖

| 接口 / 模式 | 场景 |
| :--- | :--- |
| `mega_mla`、`MegaMlaOp.run` | H8/16/64、BF16/预量化输入、显式/默认输出和 workspace、重复调用 |
| Query metadata | 导出、函数/对象跨层复用、packed/空请求、源元数据修改后拒绝旧快照 |
| 页表与有效长度 | 独立页大小/stride、多请求、负索引/全无效行、TopK 长度、同地址更新 |
| `mega_mla_continuous`、`MegaMlaContinuousOp.run` | 主机校验 H=8/16/64、T=8/128 和 `[B]`、`[T]` 两种 CMP 长度形状。设备用例覆盖 H=8/64，包括 H=8、B=4、S=6 的共享窗口、window 投影与写回、连续区间、FP4 CMP 反量化及有效长度、空路和尾块 |
| workspace 查询与绑定 | 大小、512B 对齐、容量、dtype/device/stride、输入输出别名拒绝 |
| Native 动态契约 | H8/16/64、入口模式与 dtype 专用化；原 MLA 的运行时几何共享契约；连续 KV 入口在 T≤128 时按 T 和核数分变体，其余几何动态 |
| 连续 KV 动静态切分 | 在 T=2 至 128 间抽取 15 个偶数，分别以 H=8/64、28/32 核对比 QKV 驻留与分块、epilogue M/N、负载分配、流水深度和 workspace 布局 |
| 连续 KV 动态 T 设备精度 | H=8 时测试 T=2，H=64 时测试 T=16/96/128/160，检查输出和保护区 |
| 连续 KV Native 导出 | 34 个 Tensor 参数及运行时 B 和核数、BF16 与预量化输入、两级输出投影权重的 4 种 ND/NZ 组合 |
| 连续 KV SuperKernel | 主机检查编译配置与缓存隔离、图入口和 scale 位模式。工具链检查二进制入口。NPU 用例对比普通执行与双层图的输出和两份滑窗缓存 |
| 缓存清理 | 编译复用、编译失败后重试、独立输出、临时 workspace 生命周期、关闭入口 |

设备用例保留独立 CPU 数学参考、量化字节和最终输出检查，并覆盖同地址修改/恢复、
只读输入及保护区。主机测试替换设备编译器以验证真实的参数校验和缓存逻辑；
主机通过或缺少依赖时跳过，不代表设备精度通过。

```bash
python -m pytest test/attention/mega_mla -k 'function_entry or continuous' -m 'not npu and not ascendc_toolchain' -q
python -m pytest test/attention/mega_mla -k 'function_entry_device or continuous_kv' -m npu -q
python -m pytest test/attention/mega_mla -k continuous_dynamic_t_device -m npu -q
```

单独验证 SuperKernel 时，在支持 `npugraph_ex` 的 Ascend 950 环境中分组执行以下命令。
设备用例使用 T=16、H=8、BF16 输入和当前流全部可用的配对核，首次捕获图后原地更改输入并回放两次。

```bash
python -m pytest test/attention/mega_mla -k superkernel -m 'not npu and not ascendc_toolchain' -q
python -m pytest test/attention/mega_mla -k superkernel -m ascendc_toolchain -q
TORCH_COMPILE_DEBUG=1 python -m pytest test/attention/mega_mla -k superkernel -m npu -q -s
```

检查图回放结果后，查看调试目录下 `npugraph_ex/model__*/graph_*.json` 中的 `KERNEL_AICORE` 任务。
在 Ascend 950 上，若 `mla_pair` 中的两次调用合并，可看到一个 `sk_entry_mix12` 任务。
精度通过本身不能证明融合。

安装预编译包后，将 `CANNBOTDSL_NATIVE_BINARY_MODE` 设为 `require`，并通过
`CANNBOTDSL_NATIVE_BINARY_REPORT` 保留 `installed_hit` 记录；未命中的配置必须报错。
精度测试的 MLA 中间值快照会改变 kernel，不属于发布二进制。验证安装包命中时须调用
未修改的公开入口，将最终输出与独立精度用例已验证的结果对比；动态 T 复用还须检查
属于同一动态变体的几何变化对应相同 binary key，不能仅检查编译调用次数。
连续 KV 入口在 T≤128 时须按实际 T 和核数分别导出变体。验证 T>128 时，每种所需配置还须用一个大于 128 的偶数 T 导出通用变体。
跨变体的预期 miss 不计入动态复用。

也可使用独立发布目录验证，不必安装测试 wheel：

```bash
export MEGA_MLA_NATIVE_DIRECTORY=/path/to/published/native
python -m pytest test/attention/mega_mla/test_mega_mla.py -m npu -k 'installed_native_dynamic' -q
```

该组复用已有独立参考与用例。原始 MLA 覆盖运行时 T 和核数的变化，连续 KV 入口默认在 T=16、28 核下
检查 B/K、页大小、页数和页间 padding 的变化。比较最终结果、cache、保护区及同一变体的编译句柄；要求出现 `installed_hit`，并拒绝
`installed_miss`、`backend_compile`、`backend_pipeline`。仅主机契约一致不能替代此设备验证。

## 性能采集命令

测试文件提供 `benchmark`、`benchmark-paged` 和 `analyze-profile`；具体参数使用
`--help` 查看。基础 benchmark 不包含连续 KV 入口的输出投影，计时范围须按实际入口区分。

`benchmark` 和 `benchmark-paged` 的 `--source` 指向要测量的算子包目录，其中包含 `__init__.py` 和 `impl/`。
对比历史平铺目录时，请使用该历史提交自带的 benchmark 脚本，并保持测量参数一致。

基础场景使用 `benchmark` 采集，再用 `analyze-profile` 汇总最后 50 次目标任务。

```bash
msprof --output=log/mega_mla --task-time=on --ai-core=on \
  --application="python test/attention/mega_mla/test_mega_mla.py benchmark --tokens 8 --heads 16 --k 640 --warmup 10 --repeat 50 --pressure-mib 256"
python test/attention/mega_mla/test_mega_mla.py analyze-profile log/mega_mla --last 50
```

分页场景使用 `benchmark-paged`。`--logical` 启用 kernel 内页表查找，省略时使用预先计算的物理索引。
每次运行须为 `--output` 指定一个尚不存在的目录。

```bash
python test/attention/mega_mla/test_mega_mla.py benchmark-paged \
  --source samples/attention/mega_mla --output log/mega_mla_paged --logical \
  --tokens 8 --batch 8 --heads 16 --capacities 2048 --warmup 10 --repeat 50
```

首次编译、权重准备和内存分配在正式采集前完成；记录输入规格、软件环境、核数和缓存
处理方式。缓存压力操作不计入目标 kernel 的设备耗时，原始 profiling 目录由调用方保留。
耗时对照与 PMU 分组采集分别记录；PMU 至少保留设备支持的 AIC/AIV MTE2 耗时、
流水利用率、访存带宽和 L2 指标。保留完整 PROF_*、host/device 原始数据、CSV、trace、
采集配置与日志；字段不支持或采集失败时明确记录，不能用 Level0 数据代替。
