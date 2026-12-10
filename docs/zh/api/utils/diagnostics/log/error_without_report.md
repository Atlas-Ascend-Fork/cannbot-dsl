# error_without_report

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

打印算子ERROR级别日志，仅记录日志不上报错误。


查看终端日志时，在启动进程前设置以下环境变量，示例中的接口调用会按DEBUG及以上等级输出：

```bash
export ASCEND_GLOBAL_LOG_LEVEL=0
export ASCEND_LOG_PRINT_TO_STDOUT=1
```

以上配置开启终端输出。需要DSL CANN日志写入plog文件时，将`ASCEND_LOG_PRINT_TO_STDOUT`改为`0`；保存位置及完整配置见[日志输出配置](./log-overview.md#日志输出配置)。普通Python调用不生成CANN plog。
## 函数原型

```python
error_without_report(fmt: str, *args: str | int | float | cbd.ScalarValue, tag: str = "") -> None
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `fmt` | 输入 | 格式字符串，类型为`str`。<br>&bull; 不能含NUL。<br>&bull; 普通Python在调用时读取，在DSL中必须为编译期常量。<br>&bull; 支持`%d %i %u %o %x %X %f %F %e %E %g %G %s %%`，以及`- + 空格 # 0`标志和固定宽度、精度。宽度、精度最大为1024。<br>&bull; 不支持`%p`、`%ld`、动态`*`宽度或精度。<br>&bull; 即使无参数，字面百分号也须写成`%%`。 |
| `args` | 输入 | 按转换项顺序传入，数量和类型须与`fmt`匹配。<br>&bull; 普通Python的整数、浮点、字符串分别使用`int`、`float`、`str`。普通Python的`%s`接受调用时传入的字符串。动态整数最多64位。`cbd.ScalarValue`表示DSL数值标量。<br>&bull; DSL支持编译期常量和运行时数值标量，其中`%s`只接受编译期字符串；<br>&bull; Host动态浮点支持`float32`/`float64`，Device支持`float32`，窄浮点提升到`float32`。 |
| `tag` | 输入 | 可选，诊断标签，类型为`str`，默认值为`""`。<br>&bull; 不能含NUL，在DSL中必须为编译期常量。<br>&bull; 标签写入消息前缀，不改变SDK日志模块或子模块。 |

## 返回值说明

无返回值（Python返回`None`）。诊断信息按[日志输出配置](./log-overview.md#日志输出配置)写入终端、日志文件或用户配置的Handler。

## 约束说明

- 与[error](./error.md)相比，本接口不执行SDK最近错误上报，适用于保留已有错误信息的补充诊断。

## 调用示例

以下示例在普通Python中用`error_without_report`记录不能广播的维度，并通过返回值让调用方判断是否继续计算。

```python
import os
import cannbotdsl as cbd


def can_broadcast(dim1, dim2):
    if dim1 != dim2 and dim1 != 1 and dim2 != 1:
        # 普通Python函数的非法广播分支：记录维度，返回False由调用方处理。
        cbd.log.error_without_report("%d and %d cannot broadcast!", dim1, dim2, tag="broadcast")
        return False
    return True


def main():
    # 开启DEBUG及以上等级的终端日志；此普通Python示例不写CANN plog。
    os.environ["ASCEND_GLOBAL_LOG_LEVEL"] = "0"
    os.environ["ASCEND_LOG_PRINT_TO_STDOUT"] = "1"
    assert not can_broadcast(2, 3)
    assert can_broadcast(1, 3)
    print("error_without_report example passed")


if __name__ == "__main__":
    main()
```

预期结果（按上述配置启用终端输出，动态字段使用占位符）：

```text
[ERROR] OP(<PID>,<进程名>):<时间> [<后端文件>:<后端行号>][NNOP][emit][<线程ID>] errno[561000] OpName:[can_broadcast] [<源文件>:<行号>][CANNBOT DSL][broadcast][@python] 2 and 3 cannot broadcast!
error_without_report example passed
```

时间、进程名、线程ID和源码位置以实际运行结果为准；自定义Python Formatter时，日志前缀可能不同。
