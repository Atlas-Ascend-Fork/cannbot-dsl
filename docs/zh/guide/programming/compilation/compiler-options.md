# 编译配置参考

本文档列出常用的编译、缓存和日志配置项，以及各项配置的生效时机。

## 查看编译结果

| 配置 | 作用 |
| --- | --- |
| [`CANNBOTDSL_DUMP_ASCENDC`](../../appendix/env_vars/CANNBOTDSL_DUMP_ASCENDC.md) | 在编译算子前开启，归档生成的源码。 |
| [`CANNBOTDSL_DUMP_INPUTS`](../../appendix/env_vars/CANNBOTDSL_DUMP_INPUTS.md) | 在创建或加载程序前开启，导出每次调用的输入 Tensor。 |
| [`CANNBOTDSL_DUMP_TILING`](../../appendix/env_vars/CANNBOTDSL_DUMP_TILING.md) | 在编译时开启以保存分块描述，在运行时开启以采集每次提交的 Tiling 结果。 |
| CANNBOTDSL_DUMP_MLIR=1 | 保存中间表示，供编译问题定位 |
| [`CANNBOTDSL_DUMP_DIR`](../../appendix/env_vars/CANNBOTDSL_DUMP_DIR.md) | 指定普通dump保存目录，取值与默认行为见变量说明。 |
| CANNBOTDSL_JIT_TIME_PROFILING=1 | 输出编译阶段耗时 |

```bash
export CANNBOTDSL_DUMP_ASCENDC=1
export CANNBOTDSL_DUMP_DIR="$PWD/operator-dump"
python operator.py
```

三个导出开关默认关闭，可按需组合。如果原脚本用 `CANNBOTDSL_DUMP_ASCENDC=1` 同时保存源码、输入 Tensor 和 Tiling 结果，升级后还需设置 `CANNBOTDSL_DUMP_INPUTS=1` 和 `CANNBOTDSL_DUMP_TILING=1`。源码查找方法见[Ascend C源码归档](../debugging/ascendc-dump.md)。

> [!CAUTION]注意
> 源码和中间表示导出会增加文件写入开销。测量正常调用性能前应关闭诊断配置，重新完成预热。

## 配置异常源码定位

异常监测默认启用。需要在异常报告中查看AscendC源码行及对应的Python DSL语句时，在编译算子包或JIT在线编译前设置：

```bash
export CANNBOTDSL_AIC_ERROR_DEBUG=1
export CANNBOTDSL_AIC_ERROR_DEBUG_DIR="$PWD/aic-reports"
python operator.py
```

| 配置 | 作用 |
| --- | --- |
| [`CANNBOTDSL_AIC_ERROR_DEBUG`](../../appendix/env_vars/CANNBOTDSL_AIC_ERROR_DEBUG.md) | 配置异常源码定位信息，取值、默认行为及编译要求见变量说明。 |
| [`CANNBOTDSL_AIC_ERROR_DEBUG_DIR`](../../appendix/env_vars/CANNBOTDSL_AIC_ERROR_DEBUG_DIR.md) | 指定异常诊断目录，默认路径及目录创建时机见变量说明。 |

[`CANNBOTDSL_AIC_ERROR_DEBUG`](../../appendix/env_vars/CANNBOTDSL_AIC_ERROR_DEBUG.md)不控制异常监测，也不打开手动ASC、Tensor或tiling导出。旧的`CANNBOTDSL_AIC_ERROR_SOURCE`不再参与配置。开启源码定位后，产物会因保存源码及映射而增大；需要恢复轻量产物时，将开关设为`0`后重新编译。

两种编译模式分别匹配JIT缓存及预编译的二进制产物；已生成的`.o`、`.so`不会因运行时修改开关而增加或删除源码。完整配置、报告字段及已有产物的处理方式见[AIC异常诊断](../debugging/aic-error-debug.md#配置方法)。

## 编译缓存

| 配置 | 作用 |
| --- | --- |
| CANNBOTDSL_CACHE_DIR | 指定磁盘缓存目录；设置非空目录且未禁用时启用磁盘缓存 |
| CANNBOTDSL_CACHE_MEM_MAX | 进程内缓存容量，默认128；在模块导入时读取 |
| CANNBOTDSL_CACHE_MEM_DISABLE | 临时禁用进程内缓存 |
| CANNBOTDSL_CACHE_DISK_DISABLE | 默认不禁用；设置为 `1` 后禁用磁盘缓存 |
| CANNBOTDSL_CACHE_FORMAT_TAG | 区分缓存格式标记，变更后不再匹配旧标记 |

程序的复用条件及清理方式见[编译结果复用](./compilation-cache.md)。算子自己维护的Python缓存需另外管理。

## 工具链与目标架构

| 配置 | 作用 |
| --- | --- |
| ASCEND_HOME_PATH | 指定使用的CANN安装环境 |
| CANNBOTDSL_BISHENG_PATH | 显式指定毕昇编译器路径 |
| CANNBOTDSL_NPU_ARCH | 显式指定编译目标，例如dav-3510 |
| CANNBOTDSL_BISHENG_OPT | 设备编译优化等级，接受0、1、2、3，默认3 |

切换工具链后重新启动进程，并重新确认产物匹配当前目标。优化等级用于编译和诊断对照，不能仅凭等级判断执行性能或数值结果。

## 日志

框架侧日志的配置方式、取值和生效时机统一见[环境变量参考](../../appendix/env_vars/README.md)：

| 环境变量 | 配置用途 |
| --- | --- |
| [CANNBOTDSL_LOG_LEVEL](../../appendix/env_vars/CANNBOTDSL_LOG_LEVEL.md) | 设置框架侧日志等级。 |
| [CANNBOTDSL_LOG_TO_CONSOLE](../../appendix/env_vars/CANNBOTDSL_LOG_TO_CONSOLE.md) | 配置终端日志输出。 |
| [CANNBOTDSL_LOG_TO_FILE](../../appendix/env_vars/CANNBOTDSL_LOG_TO_FILE.md) | 配置文件日志输出。 |
| [CANNBOTDSL_LOG_FILE](../../appendix/env_vars/CANNBOTDSL_LOG_FILE.md) | 指定日志文件路径。 |

报告编译问题时保留完整异常、目标架构、参数规格及软件环境。

## 中间源码复用

针对设备源码定位问题时，可以使用已有Ascend C文件替换本次生成结果：

```bash
export CANNBOTDSL_REUSE_ASCENDC=1
export CANNBOTDSL_DUMP_DIR="$PWD/operator-dump"
python operator.py
```

复用文件需满足当前编译请求的ABI和入口要求。此设置与[`CANNBOTDSL_DUMP_ASCENDC=1`](../../appendix/env_vars/CANNBOTDSL_DUMP_ASCENDC.md)互斥；缺失或不匹配的文件会报错。开启EarlyStart时还有相应的源码一致性校验，不能任意修改等待位置后继续复用。

> [!NOTE]说明
> 普通算子开发保持框架默认的缓冲区自动同步。调整内部转换流程或关闭同步不属于常规调优步骤；手动安排核内流水时，可按实际依赖使用[流水事件的通知与等待](../advanced/onchip-memory.md#流水事件的通知与等待)。

## 配置生效时机

日志和部分进程内缓存配置在模块导入时读取，编译配置在发起新的编译请求时生效。对于输入 Tensor 导出，在创建或加载可调用程序前设置开关即可，已有算子包可直接使用。切换已捕获设备图的编译配置后，需要重新构建图。

SuperKernel通过Host入口的`setOpConfig`配置，使用方法集中在[SuperKernel与EarlyStart](../advanced/superkernel.md)，不与环境变量混用。
