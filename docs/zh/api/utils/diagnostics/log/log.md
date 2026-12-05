# log通用日志接口

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

按不同[日志级别](#接口索引)记录算子参数、分支和执行阶段，用于算子开发与问题定位。支持普通Python、`@host`、`@kernel`及相应执行域的`@jit`调用，需要记录形状、类型或属性等标准错误时，可使用[统一错误模板](./error_message.md)。

## 接口索引

| 接口 | 日志级别 | 定义 |
| --- | --- | --- |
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

| 环境变量 | 普通Python | CANNBot-DSL + CANN | 无CANN环境 |
| --- | --- | --- | --- |
| `ASCEND_GLOBAL_LOG_LEVEL` | `0/1/2/3/4`分别为DEBUG/INFO/WARNING/ERROR/关闭普通日志；未设置、空值或非法值时默认ERROR。 | 由CANN的`CheckLogLevel`判定。 | 使用同样的五档阈值；未设置、空值或非法值时默认ERROR。 |
| `ASCEND_LOG_PRINT_TO_STDOUT` | `1`令默认Handler输出到stdout，`0`关闭默认Handler打屏，其他值或未设置时输出到stderr；不改变用户Handler。 | `1`输出到stdout，该路径不同时写plog；`0`或未设置时交由CANN写plog。空值或非法值会给出配置警告并使用plog路径。 | `0`关闭输出，其他值或未设置时输出到stdout；不创建plog。 |

## 日志格式

```text
[LEVEL] OP(pid,process):YYYY-MM-DD-HH:mm:ss.mmm.uuu [backend_file:line][NNOP][backend_function][tid] errno[561000] OpName:[function] [source_file:line][CANNBOT DSL][tag][@role] message
```

`errno[561000]`仅出现在ERROR。普通Python的角色为`python`，CANNBot-DSL为`host`、`kernel`或`jit`；Device域在角色之后增加`[block=<编号>,subblock=<编号>]`。

## 约束说明

- 支持普通Python、Host及Kernel外层标量控制流，暂不支持SIMD VF内部日志、SIMT线程级日志及SIMT算子外层与日志的完整组合。
- 暂不支持普通Python、无CANN环境的plog落盘和错误上报。
- Device日志要求编译期可确定启动block数。每个调用点在每个block/subblock的独立槽中保留最近64条记录，每条最多128个动态标量，超出保留容量时覆盖旧记录并给出提示。
- Device日志按调用点、block/subblock回放，不保证跨核的先后顺序，时间戳为Host输出时间，日志回读会增加同步和数据搬运开销。关闭日志输出不会移除Device端记录和回读流程，不能据此认为调试开销已消除。

## 调用示例

以下示例按[日志输出配置](#日志输出配置)设置运行环境，在普通Python、Host和Kernel中记录日志，并在Host侧校验单元素拷贝结果。

```python
import torch
import torch_npu
import cannbotdsl as cbd


@cbd.kernel
def copy_one(x, y):
    cbd.log.info("copy begins", tag="copy")
    y[0, 0] = x[0, 0]


@cbd.host
def entry(x, y, count: int = 1):
    cbd.log.debug("count=%d", count, tag="copy")
    cbd.log.info("host begins", tag="copy")
    cbd.log.warn("demonstration warning", tag="copy")
    cbd.log.error("demonstration error", tag="copy")
    cbd.log.error_without_report("additional diagnostic", tag="copy")
    copy_one[1](x, y)


def main():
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

预期结果（除日志外的稳定输出）：

```text
log example passed
```
