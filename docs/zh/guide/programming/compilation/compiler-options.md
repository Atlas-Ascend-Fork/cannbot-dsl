<span id="编译配置与诊断"></span>
<span id="编译选项与产物观察"></span>
<span id="编译流程"></span>
<span id="改写中间产物再编译"></span>
<span id="编译耗时"></span>
<span id="编译配置的验证流程"></span>

# 编译配置参考

本节集中列出开发时常用的编译、缓存和日志配置。配置应在启动编译前设置；已创建的程序对象与已捕获的设备图继续使用原有产物。

<span id="compiler-options-s0"></span>
<span id="compiler-options-s1"></span>
<span id="compiler-options-s2"></span>
<span id="看编译产物"></span>
<span id="在指定阶段停下来"></span>
<span id="覆盖pass-pipeline"></span>
<span id="影响同步与正确性的开关"></span>
<span id="compiler-options-s3"></span>
<span id="数值处理选项"></span>
<span id="compiler-options-s4"></span>
<span id="会静默改变数值结果的开关"></span>
<span id="cce-ftz-非规格化数的处理"></span>
<span id="低精度模式开关"></span>
<span id="aot与native包相关的变量"></span>
<span id="compiler-options-s7"></span>
<span id="结合运行时信息定位问题"></span>
<span id="compiler-options-s9"></span>
<span id="诊断功能的适用范围"></span>
<span id="compiler-options-s10"></span>
<span id="真正还缺的能力"></span>
<span id="下一步"></span>
<span id="compiler-options-s11"></span>

## 查看编译结果

| 配置 | 作用 |
| --- | --- |
| CANNBOTDSL_DUMP_ASCENDC=1 | 保存编译生成的 Ascend C 源码、执行前的输入 Tensor 快照和提交前的 Tiling 信息 |
| CANNBOTDSL_DUMP_MLIR=1 | 保存中间表示，供编译问题定位 |
| CANNBOTDSL_DUMP_DIR | 指定保存目录，默认是当前目录下的.dump |
| CANNBOTDSL_JIT_TIME_PROFILING=1 | 输出编译阶段耗时 |

```bash
export CANNBOTDSL_DUMP_ASCENDC=1
export CANNBOTDSL_DUMP_DIR="$PWD/operator-dump"
python operator.py
```

归档定位方法在[编译诊断与设备异常定位](../debugging/ascendc-dump.md)中说明。

::: warning 注意
源码和中间表示导出会改变编译缓存的使用路径，并增加编译及文件写入开销。测量正常调用性能前应关闭诊断配置，重新完成预热。
:::

## 编译缓存

| 配置 | 作用 |
| --- | --- |
| CANNBOTDSL_CACHE_DIR | 指定磁盘缓存目录；设置后启用对应磁盘缓存路径 |
| CANNBOTDSL_CACHE_MEM_MAX | 进程内缓存容量，默认128；在模块导入时读取 |
| CANNBOTDSL_CACHE_MEM_DISABLE | 临时禁用进程内缓存 |
| CANNBOTDSL_CACHE_DISK_DISABLE | 临时禁用磁盘缓存 |
| CANNBOTDSL_CACHE_FORMAT_TAG | 区分缓存格式标记，变更后不再匹配旧标记 |

程序的复用条件及清理方式见[编译结果复用](./compilation-cache.md)。算子自己维护的Python缓存需另外管理。

<span id="目标架构"></span>

## 工具链与目标架构

| 配置 | 作用 |
| --- | --- |
| ASCEND_HOME_PATH | 指定使用的CANN安装环境 |
| CANNBOTDSL_BISHENG_PATH | 显式指定毕昇编译器路径 |
| CANNBOTDSL_NPU_ARCH | 显式指定编译目标，例如dav-3510 |
| CANNBOTDSL_BISHENG_OPT | 设备编译优化等级，接受0、1、2、3，默认3 |

切换工具链后重新启动进程，并重新确认产物匹配当前目标。优化等级用于编译和诊断对照，不能仅凭等级判断执行性能或数值结果。

## 日志

日志配置在导入模块时读取。以下命令开启DEBUG级别的终端日志：

```bash
export CANNBOTDSL_LOG_LEVEL=10
export CANNBOTDSL_LOG_TO_CONSOLE=1
python operator.py
```

需要保存文件时，可同时设置`CANNBOTDSL_LOG_TO_FILE=1`和`CANNBOTDSL_LOG_FILE`。报告编译问题时保留完整异常、目标架构、参数规格及软件环境。

<span id="转储mlir与ascendc源码"></span>
<span id="转储mlir与ascend-c源码"></span>

## 中间源码复用

针对设备源码定位问题时，可以使用已有Ascend C文件替换本次生成结果：

```bash
export CANNBOTDSL_REUSE_ASCENDC=1
export CANNBOTDSL_DUMP_DIR="$PWD/operator-dump"
python operator.py
```

复用文件需满足当前编译请求的ABI和入口要求。此设置与`CANNBOTDSL_DUMP_ASCENDC=1`互斥；缺失或不匹配的文件会报错。开启EarlyStart时还有相应的源码一致性校验，不能任意修改等待位置后继续复用。

::: info 说明
普通算子开发保持框架默认的缓冲区自动同步。调整内部转换流程或关闭同步不属于常规调优步骤；手动安排核内流水时，可按实际依赖使用[流水事件的通知与等待](../advanced/onchip-memory.md#流水事件的通知与等待)。
:::

<span id="变量的读取时机"></span>

## 配置生效时机

日志和部分进程内缓存配置在模块导入时读取；编译流程配置在形成新的编译请求时使用。修改环境变量后，应确认重新执行了相关编译步骤。更换既有程序对象的策略需要取得新产物，已经捕获的图需要重新构建。

SuperKernel通过Host入口的`setOpConfig`配置，使用方法集中在[SuperKernel与EarlyStart](../advanced/superkernel.md)，不与环境变量混用。
