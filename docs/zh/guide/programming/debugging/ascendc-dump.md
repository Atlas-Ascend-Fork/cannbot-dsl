# 编译诊断与设备异常定位

<span id="ascend-c源码导出"></span>
<span id="ascendc-dump-s0"></span>
<span id="ascendc-dump-s1"></span>
<span id="ascendc-dump-s2"></span>
<span id="ascendc-dump-s3"></span>
<span id="ascendc-dump-s4"></span>

编译失败时，先看编译器指出的 DSL 语句。算子已经提交到 NPU 并报告 AI Core Error 时，先看本次执行的异常报告。两种情况下可取得的信息不同。

<span id="开启方法"></span>

<span id="文件目录"></span>

## 定位编译失败

从报错的函数和源码位置开始，核对实际传入的参数规格、控制流或片上缓冲区声明。例如，缓冲区容量由分块大小、元素类型和缓冲深度共同决定；若报错指向片上容量，应先检查这几项配置。

需要核对框架生成了哪些搬运、循环或同步操作时，在编译前开启源码导出，再执行原来的编译命令或 JIT 示例。

```bash
export CANNBOTDSL_DUMP_ASCENDC=1
export CANNBOTDSL_DUMP_DIR="$PWD/operator-dump"
```

在 `operator-dump/asc/` 下找到对应算子及输入规格的目录。`metadata.json` 记录入口、参数规格和目标设备，`kernel.asc` 保存生成的 Ascend C 源码。前端报错发生在源码生成之前时，应从 Python 报错位置入手。加载已有二进制时，源码需从构建阶段的归档中查看。

## 定位 AI Core Error

CANNBot-DSL 默认监测 AIC、AIV 执行异常。要在异常报告中直接查看原始 Python DSL 语句，在 **JIT 编译或构建离线产物之前**设置：

```bash
export CANNBOTDSL_AIC_ERROR_DEBUG=1
```

使用带行号信息的产物运行算子。发生异常后，在默认目录 `.dump/aic_error/` 下找到本次进程的 `error-*.log`。如需更换目录，可在运行前设置 `CANNBOTDSL_AIC_ERROR_DEBUG_DIR`。

| 报告中的位置 | 能看到什么 |
| --- | --- |
| `Core`、`Source` | 异常核、设备指令地址及其对应的 Ascend C 源码 |
| `Python DSL source` | 生成该操作的 Python 文件、函数、行列号和编译时源码 |
| `DSL inlined from` | 该语句来自内联函数时，调用它的位置 |

下面是一段报告示例。设备异常对应 `read_value` 的第 12 行，调用位置在 `copy_kernel` 的第 20 行。

```text
Python DSL source (compile-time statement origin; mapped):
  kernel.py:12:12 in read_value
  >    12 |     return x[0]
  DSL inlined from kernel.py:20:45 in copy_kernel
```

看到 `return x[0]` 后，可以从这次读取入手，检查调用方传入的 Tensor 和实际访问范围。报告展示编译时保存的源码，即使部署环境中没有原 Python 文件，也能查看该语句。多条语句对应同一位置时，报告会列出候选；无法确定来源时会说明原因。

::: info 说明
`CANNBOTDSL_AIC_ERROR_DEBUG=1` 控制编译产物中的行号和 Python 来源信息。已有产物缺少这些信息时，需要重新编译。定位 Python 行号无需开启 Ascend C 源码导出。
:::

<span id="使用注意"></span>

<span id="与运行时调试输出的区别"></span>

## 查看本次输入与分块

同一份核函数对部分输入出错时，除了核对源码，还需要知道这次实际传入了什么。创建或加载可调用程序前开启 `CANNBOTDSL_DUMP_ASCENDC=1`，并设置 `CANNBOTDSL_DUMP_DIR`。运行时可在该目录下查看两类记录。

| 目录 | 保存时机 | 适用场景 |
| --- | --- | --- |
| `inputs/` | 算子执行前 | 查看输入 Tensor 快照，以及对应的 shape、dtype 和存储格式，复现本次调用 |
| `tiling/` | 核函数提交前 | 查看启动的 Block 数、参数及能够解析的分块信息，核对各核的任务和尾块范围 |

编译时保存的 `asc/` 与运行时保存的 `inputs/`、`tiling/` 共用这个开关。调试完成后关闭采集，重新创建或加载程序，避免输入回读与文件写入影响性能测量。
