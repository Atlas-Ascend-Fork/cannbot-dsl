# error_for_invalid_shapesizes_with_reason

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

记录多个参数形状大小校验错误（附带原因说明）。调用方判定错误条件后调用本接口，按ERROR级别记录诊断并上报`EZ0016`。普通Python与无CANN环境执行的行为见[通用日志约束](./log-overview.md#约束说明)。


查看终端日志时，在启动进程前设置以下环境变量，示例中的接口调用会按DEBUG及以上等级输出：

```bash
export ASCEND_GLOBAL_LOG_LEVEL=0
export ASCEND_LOG_PRINT_TO_STDOUT=1
```

以上配置开启终端输出。需要DSL CANN日志写入plog文件时，将`ASCEND_LOG_PRINT_TO_STDOUT`改为`0`；保存位置及完整配置见[日志输出配置](./log-overview.md#日志输出配置)。普通Python调用不生成CANN plog。
### 错误信息

模板正文如下，`%s`依次对应模板字段的格式化结果：

```text
Parameters %s of %s have incorrect shape sizes %s. Reason: %s.
```

字段顺序为`param_names`、`entity_name`、`incorrect_sizes`、`reason`。

### 排查建议

根据报错原因检查输入或输出Tensor的形状大小是否满足条件。

## 函数原型

```python
error_for_invalid_shapesizes_with_reason(
    entity_name: str | int | float | cbd.ScalarValue | list | tuple,
    param_names: str | int | float | cbd.ScalarValue | list | tuple,
    incorrect_sizes: str | int | float | cbd.ScalarValue | list | tuple,
    reason: str | int | float | cbd.ScalarValue | list | tuple,
    *,
    tag: str = "",
) -> None
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `entity_name` | 输入 | 被诊断的算子或实体名称，写入模板中的`op_name`字段。 |
| `param_names` | 输入 | 多个输入、输出或参数名称。 |
| `incorrect_sizes` | 输入 | 多个实际大小。 |
| `reason` | 输入 | 错误原因，写入模板正文。 |
| `tag` | 输入 | 可选，诊断标签，仅限关键字传入的`str`，默认值为`""`，不能含NUL；在DSL中须为编译期常量。 |

## 返回值说明

无返回值（Python返回`None`）。

## 约束说明

见[通用日志约束](./log-overview.md#约束说明)。

## 调用示例

以下示例在普通Python中记录一次EZ0016错误诊断，日志输出配置见[日志输出配置](./log-overview.md#日志输出配置)。

```python
import cannbotdsl as cbd


def main():
    # 普通Python的main函数中调用错误码接口，记录已由调用方判定的错误。
    # 只输出诊断，不抛出业务异常，也不自动执行参数校验。
    cbd.log.error_for_invalid_shapesizes_with_reason(
        'DemoOp',
        ['x', 'y'],
        [3, 4],
        'value does not satisfy the operator requirements',
        tag="validation",
    )
    print("error_for_invalid_shapesizes_with_reason example passed")


if __name__ == "__main__":
    main()
```

预期结果（按上述配置启用终端输出，动态字段使用占位符）：

```text
[ERROR] OP(<PID>,<进程名>):<时间> [<后端文件>:<后端行号>][NNOP][emit][<线程ID>] errno[561000] OpName:[main] [<源文件>:<行号>][CANNBOT DSL][validation][@python] Parameters [x, y] of DemoOp have incorrect shape sizes [3, 4]. Reason: value does not satisfy the operator requirements.
error_for_invalid_shapesizes_with_reason example passed
```

时间、进程名、线程ID和源码位置以实际运行结果为准；自定义Python Formatter时，日志前缀可能不同。
