# error_for_invalid_configs_with_reason

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

记录多配置项值无效错误（带原因）。调用方判定错误条件后调用本接口，按ERROR级别记录诊断并上报`EZ0034`。普通Python与无CANN环境执行的行为见[通用日志约束](./log-overview.md#约束说明)。


查看终端日志时，在启动进程前设置以下环境变量，示例中的接口调用会按DEBUG及以上等级输出：

```bash
export ASCEND_GLOBAL_LOG_LEVEL=0
export ASCEND_LOG_PRINT_TO_STDOUT=1
```

以上配置开启终端输出。需要DSL CANN日志写入plog文件时，将`ASCEND_LOG_PRINT_TO_STDOUT`改为`0`；保存位置及完整配置见[日志输出配置](./log-overview.md#日志输出配置)。普通Python调用不生成CANN plog。
### 错误信息

模板正文如下，`%s`依次对应模板字段的格式化结果：

```text
Values %s of configuration items %s in configuration file %s are invalid. Reason: %s.
```

字段顺序为`values`、`items`、`config_file`、`reason`。

### 排查建议

参考用户指南中的规格修改配置文件。

## 函数原型

```python
error_for_invalid_configs_with_reason(
    op_name: str | int | float | cbd.ScalarValue | list | tuple,
    config_file: str | int | float | cbd.ScalarValue | list | tuple,
    items: str | int | float | cbd.ScalarValue | list | tuple,
    values: str | int | float | cbd.ScalarValue | list | tuple,
    reason: str | int | float | cbd.ScalarValue | list | tuple,
    *,
    tag: str = "",
) -> None
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `op_name` | 输入 | 算子名称；为对齐原宏保留该参数，文件和配置类模板正文不使用它，也不会覆盖自动推导的日志OpName。 |
| `config_file` | 输入 | 配置文件名或路径。 |
| `items` | 输入 | 多个配置项名称。 |
| `values` | 输入 | 多个实际配置项值。 |
| `reason` | 输入 | 错误原因，写入模板正文。 |
| `tag` | 输入 | 可选，诊断标签，仅限关键字传入的`str`，默认值为`""`，不能含NUL；在DSL中须为编译期常量。 |

## 返回值说明

无返回值（Python返回`None`）。

## 约束说明

见[通用日志约束](./log-overview.md#约束说明)。

## 调用示例

以下示例在普通Python中记录一次EZ0034错误诊断，日志输出配置见[日志输出配置](./log-overview.md#日志输出配置)。

```python
import cannbotdsl as cbd


def main():
    # 普通Python的main函数中调用错误码接口，记录已由调用方判定的错误。
    # 只输出诊断，不抛出业务异常，也不自动执行参数校验。
    cbd.log.error_for_invalid_configs_with_reason(
        'DemoOp',
        'config.json',
        ['mode', 'size'],
        ['invalid', '-1'],
        'value does not satisfy the operator requirements',
        tag="validation",
    )
    print("error_for_invalid_configs_with_reason example passed")


if __name__ == "__main__":
    main()
```

预期结果（按上述配置启用终端输出，动态字段使用占位符）：

```text
[ERROR] OP(<PID>,<进程名>):<时间> [<后端文件>:<后端行号>][NNOP][emit][<线程ID>] errno[561000] OpName:[main] [<源文件>:<行号>][CANNBOT DSL][validation][@python] Values [invalid, -1] of configuration items [mode, size] in configuration file config.json are invalid. Reason: value does not satisfy the operator requirements.
error_for_invalid_configs_with_reason example passed
```

时间、进程名、线程ID和源码位置以实际运行结果为准；自定义Python Formatter时，日志前缀可能不同。
