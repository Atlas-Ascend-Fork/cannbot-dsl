# error_for_invalid_configs_with_reason

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

记录多配置项值无效错误（带原因）。调用方判定错误条件后调用本接口，按ERROR级别记录诊断并上报`EZ0034`。普通Python与无CANN环境执行的行为见[通用日志约束](./log.md#约束说明)。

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

见[通用日志约束](./log.md#约束说明)。

## 调用示例

以下示例在普通Python中记录一次EZ0034错误诊断，日志输出配置见[日志输出配置](./log.md#日志输出配置)。

```python
import cannbotdsl as cbd


def main():
    # 模拟调用方已判定的错误，仅记录诊断，不执行错误条件检查。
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

预期结果（除日志外的稳定输出）：

```text
error_for_invalid_configs_with_reason example passed
```

ERROR日志正文如下，时间、进程号和源码位置随运行环境变化：

```text
Values [invalid, -1] of configuration items [mode, size] in configuration file config.json are invalid. Reason: value does not satisfy the operator requirements.
```
