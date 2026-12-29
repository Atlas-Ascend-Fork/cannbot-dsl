# AIC/AIV异常诊断

默认监测矩阵计算核（AIC）和矢量计算核（AIV）的执行异常，并在异常发生时生成诊断报告。报告可用于识别出错的核函数、查看调用参数和寄存器状态，并在有源码映射时定位异常指令对应的Ascend C代码行或Python DSL语句。

## 开启源码定位

<a id="配置方法"></a>

要在报告中查看Ascend C行号和可映射的Python DSL语句，在**编译算子前**设置`CANNBOTDSL_AIC_ERROR_DEBUG=1`。在线编译（JIT）时，在启动算子脚本前执行：

```bash
export CANNBOTDSL_AIC_ERROR_DEBUG=1
export CANNBOTDSL_AIC_ERROR_DEBUG_DIR="$PWD/aic-reports"
python run_operator.py
```

将`run_operator.py`替换为自己的脚本。使用[离线编译](../compilation/aot-packaging.md)时，在构建环境开启源码定位，在执行环境设置报告目录。已有的`.o`或`.so`如果缺少行号或源码映射，需要重新编译。

## 找到异常报告

发生异常后，在当前工作目录的`.dump/aic_error/`下按故障进程的PID找到`process-<PID>-<后缀>/`。如果设置了`CANNBOTDSL_AIC_ERROR_DEBUG_DIR`，请到指定目录查找。打开`error-*.log`阅读文本报告，同名的`.json`文件可供程序读取。

捕获设备执行异常后，如需立即查看诊断报告，可调用`cbd.flush_aic_error_debug()`，等待框架处理已收到的异常。详见[flush_aic_error_debug调用示例](../../../api/utils/diagnostics/flush-aic-error-debug.md#调用示例)。

以下命令可列出报告目录下的标准文本报告：

```bash
find "${CANNBOTDSL_AIC_ERROR_DEBUG_DIR:-.dump/aic_error}" -type f -name 'error-*.log' ! -name '*.native.log'
```

### 识别核函数执行超时

当CANN通过异常回调上报核函数执行超时时，可在`error-*.log`首行查看错误码。`device error (error 507014)`表示AI Core执行超时，`device error (error 507034)`表示AIV执行超时。

先看`Task binding`。值为`matched`时，可查看`Kernel`和提交时记录的参数。若报告给出`Source`，该行对应超时现场记录的指令位置，超时原因仍需结合核函数的执行流程判断。

> [!NOTE]超时报告可提供的信息
> 核函数执行超时时，`inputs-<sequence>.json`中的`not_aic_or_aiv_error`表示本次异常回调跳过了输入Tensor数值采集，因此超时报告没有配套的`.bin`或`.pt`输入文件。寄存器和程序计数器（PC）以设备实际返回的信息为准。

## 从报告定位异常代码

<a id="阅读报告"></a>

<a id="对照一次rmsnorm异常"></a>

<a id="python源码定位"></a>

打开故障进程的`error-*.log`。`Task binding`为`matched`时，`Kernel`给出本次调用的核函数，`Source`在可用时给出异常指令的位置。若`Python DSL source`为`mapped`，可直接查看对应的Python语句。

如果同一辅助函数在多处被调用，可结合`PC offset`和同次构建的设备二进制，[使用llvm-symbolizer定位Kernel中的Python调用位置](./exception-diagnostics/llvm-symbolizer.md)。

![上半图为RMSNorm的Ascend C搬运指令（kernel.asc第345行）；下半图为独立的copy_kernel示例，Python语句return x[0]在第12行，内联调用在第20行。](../../figures/aic-error-rmsnorm-location.svg)

## 查看当次调用的输入

`Host argument values before launch`记录提交时的参数。按报告的`event sequence`打开同目录的`inputs-<sequence>.metadata.json`，查看各参数的保存状态、shape、dtype和format。

例如，上述RMSNorm报告的事件序号为`1`，参数`0`的状态为`saved_pt`。在该进程目录可读取对应文件：

```python
import torch

x = torch.load("inputs-1-arg-0.pt", map_location="cpu", weights_only=True)
print(list(x.shape), x.dtype)
```

本例输出`[4, 128] torch.float32`。复现其他算子前，先检查元数据中的`pt_representation`：`logical_tensor`可按逻辑形状读取，`physical_tensor`和`raw_storage_bytes`需结合原始存储格式解释。

> [!NOTE]输入Tensor的读取时机
> 框架在异常发生后才读取输入Tensor的数值。从提交核函数到读取数据期间，如果这块内存被改写或复用，导出的数值可能与提交时的原始输入不同。

## 报告不完整时

| 现象 | 检查方法 |
| --- | --- |
| 没有核函数或当次参数 | `Task binding`为`pending`或`ambiguous`时，尚未确定唯一调用。在同一事件的`error-*.native.log`中核对`binding_lookup`和`launch_identity`记录的流号、任务号。 |
| 有核函数，没有源码行 | 查看`Unavailable`说明，核对编译时的源码定位开关、与本次调用匹配的设备二进制及CANN符号化工具。 |
| 缺少输入Tensor | 打开`inputs-<sequence>.json`查看采集状态。若已尝试采集，按参数检查设备内存读取和文件写入状态。 |
| 只有原生日志 | 若已有`snapshot-<sequence>.json`，即使故障进程已退出，仍可能稍后生成标准报告。若报告迟迟未出现，查看同目录下是否有`snapshot-<sequence>.recovery-error`记录失败原因。若原生日志的`stage=checkpoint`显示`notify=no_snapshot`，检查报告目录的路径、写权限和剩余空间。 |
