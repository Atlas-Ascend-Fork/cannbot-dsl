# 概述

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

按不同[日志级别](#接口索引)记录算子参数、分支和执行阶段，用于算子开发与问题定位。支持普通Python、`@host`、`@kernel`及相应执行域的`@jit`调用，需要记录形状、类型或属性等标准错误时，可使用[log错误码接口](./error_message.md)。

## 接口索引

| 接口 | 日志级别 | 定义 |
| --- | --- | --- |
| [event](./event.md) | EVENT | 记录关键事件，可通过`ASCEND_GLOBAL_EVENT_ENABLE`单独开启。 |
| [debug](./debug.md) | 0: DEBUG | 调试级别。该级别的日志记录了调试信息，便于开发人员或维护人员定位问题。 |
| [info](./info.md) | 1: INFO | 正常级别。记录系统正常运行的信息。 |
| [warn](./warn.md) | 2: WARNING | 警告级别。记录系统和预期的状态不一致，但不影响整个系统运行的信息。 |
| [error](./error.md) | 3: ERROR | 一般错误级别，默认为ERROR级别。 |
| [error_without_report](./error_without_report.md) | 3: ERROR | 一般错误级别，发生错误但不上报。 |

## 导入方式

统一使用`import cannbotdsl as cbd`导入，通过`cbd.log.xxx`调用。

## 日志输出配置

运行前先加载所用CANN安装目录的`set_env.sh`，在启动进程前设置日志配置。以下命令开启DEBUG和终端输出：

```bash
export ASCEND_GLOBAL_LOG_LEVEL=0
export ASCEND_LOG_PRINT_TO_STDOUT=1
```

需要将日志写入plog时，关闭终端输出并指定plog根目录。`ASCEND_LOG_PRINT_TO_STDOUT`为`1`时只输出到stdout、不同时写plog，因此落盘配置中须为`0`：

```bash
export ASCEND_GLOBAL_LOG_LEVEL=0
export ASCEND_LOG_PRINT_TO_STDOUT=0
export ASCEND_PROCESS_LOG_PATH=/home/work/demo/log
```

| 环境变量 | 普通Python | CANNBot-DSL + CANN | 无CANN环境 |
| --- | --- | --- | --- |
| `ASCEND_GLOBAL_LOG_LEVEL` | &bull; `0/1/2/3/4`分别为DEBUG/INFO/WARNING/ERROR/关闭普通日志。<br>&bull; 未设置、空值或非法值时默认ERROR。 | 同左 | 同左 |
| `ASCEND_LOG_PRINT_TO_STDOUT` | &bull; `1`：默认Handler输出到stdout。<br>&bull; `0`：关闭默认Handler打屏。<br>&bull; 其他值或未设置：输出到stderr。<br>&bull; 不改变用户Handler。 | &bull; `1`：输出到stdout，该路径不同时写plog。<br>&bull; `0`或未设置：交由CANN写plog。<br>&bull; 空值或非法值：给出配置警告并使用plog路径。 | &bull; `0`：关闭输出。<br>&bull; 其他值或未设置：输出到stdout。<br>&bull; 不创建plog。 |
| `ASCEND_PROCESS_LOG_PATH` | &bull; 不生效。<br>&bull; 普通Python不写plog。 | <br>&bull; 未设置时默认位置为`$HOME/ascend/log/debug/plog`。<br>&bull; 设置后按`<该路径>/debug/plog`组织。<br>&bull; 文件按进程编号和启动时间命名，形如`plog-<pid>_<时间戳>.log`。 | &bull; 不生效。<br>&bull; 无CANN环境不写plog。 |

## 日志格式

```text
[LEVEL] OP(pid,process):YYYY-MM-DD-HH:mm:ss.mmm.uuu [backend_file:line][NNOP][backend_function][tid] errno[561000] OpName:[function] [source_file:line][CANNBOT DSL][tag][@role] message
```

`errno[561000]`仅出现在ERROR。普通Python的角色为`python`，CANNBot-DSL为`host`、`kernel`或`jit`；Device域在角色之后增加`[block=<编号>,subblock=<编号>]`。

## 约束说明

- 暂不支持SIMD VF内部日志、SIMT线程级日志及SIMT算子外层与日志的完整组合。
- 暂不支持普通Python、无CANN环境的plog落盘和错误上报。
- Device日志要求编译期可确定启动block数。每个调用点在每个block/subblock的独立槽中保留最近64条记录，每条最多128个动态标量，超出保留容量时覆盖旧记录并给出提示。
- Device日志按调用点、block/subblock回放，不保证跨核的先后顺序，时间戳为Host输出时间，日志回读会增加同步和数据搬运开销。关闭日志输出不会移除Device端记录和回读流程，不能据此认为调试开销已消除。
- 单个数值格式化参数的渲染结果最多保留1024个字符，超出部分被截断；`%s`字符串参数不受此限制。格式宽度和精度均不得超过1024，超出时直接报错。
- 日志正文由格式串中的固定文本和各参数渲染结果拼接而成，再与[日志格式](#日志格式)所示的封套拼接，这些内容会占用额外字节，因此日志实际保留的正文通常小于1024字符。正文总长度还受CANN对单条日志的处理限制约束。

## 调用示例

以下示例按[日志输出配置](#日志输出配置)设置运行环境，在普通Python、Host和Kernel中记录日志，并在Host侧校验单元素拷贝结果。

```python
import torch
import torch_npu
import cannbotdsl as cbd


@cbd.kernel
def copy_one(x, y):
    # 在当前执行域记录诊断；Host/Kernel日志在执行时输出，普通Python调用立即记录。
    cbd.log.info("copy begins", tag="copy")
    y[0, 0] = x[0, 0]


@cbd.host
def entry(x, y, count: int = 1):
    # 在当前执行域记录诊断；Host/Kernel日志在执行时输出，普通Python调用立即记录。
    cbd.log.debug("count=%d", count, tag="copy")
    # 在当前执行域记录诊断；Host/Kernel日志在执行时输出，普通Python调用立即记录。
    cbd.log.info("host begins", tag="copy")
    # 在当前执行域记录诊断；Host/Kernel日志在执行时输出，普通Python调用立即记录。
    cbd.log.warn("demonstration warning", tag="copy")
    # 在当前执行域记录诊断；Host/Kernel日志在执行时输出，普通Python调用立即记录。
    cbd.log.error("demonstration error", tag="copy")
    # 在当前执行域记录诊断；Host/Kernel日志在执行时输出，普通Python调用立即记录。
    cbd.log.error_without_report("additional diagnostic", tag="copy")
    copy_one[1](x, y)


def main():
    # 在当前执行域记录诊断；Host/Kernel日志在执行时输出，普通Python调用立即记录。
    cbd.log.info("python begins", tag="copy")
    torch.npu.set_device(0)
    x = torch.tensor([[3.0]], device="npu", dtype=torch.float32)
    y = torch.zeros_like(x)
    spec = cbd.TensorSpec((1, 1), cbd.dtypes.float32)
    program = cbd.compile(entry, spec, spec)
    try:
        program(x, y, 1)
        torch.npu.synchronize()
        torch.testing.assert_close(y.cpu(), x.cpu())
    finally:
        program.close()
    print("log example passed")


if __name__ == "__main__":
    main()
```

预期结果（采用上述终端配置；省略的元信息和源码位置使用占位符）：

```text
[INFO] <元信息> OpName:[main] [<位置>][CANNBOT DSL][copy][@python] python begins
[DEBUG] <元信息> OpName:[entry] [<位置>][CANNBOT DSL][copy][@host] count=1
[INFO] <元信息> OpName:[entry] [<位置>][CANNBOT DSL][copy][@host] host begins
[WARNING] <元信息> OpName:[entry] [<位置>][CANNBOT DSL][copy][@host] demonstration warning
[ERROR] <元信息> errno[561000] OpName:[entry] [<位置>][CANNBOT DSL][copy][@host] demonstration error
[ERROR] <元信息> errno[561000] OpName:[entry] [<位置>][CANNBOT DSL][copy][@host] additional diagnostic
[INFO] <元信息> OpName:[copy_one] [<位置>][CANNBOT DSL][copy][@kernel][block=<编号>,subblock=<编号>] copy begins
log example passed
```
