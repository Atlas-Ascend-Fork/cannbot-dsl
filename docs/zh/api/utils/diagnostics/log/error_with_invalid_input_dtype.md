# error_with_invalid_input_dtype

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

记录算子输入数据类型校验错误。调用方判定错误条件后调用本接口，按ERROR级别记录诊断并上报`EZ0007`。普通Python与无CANN环境执行的行为见[通用日志约束](./log.md#约束说明)。

### 错误信息

模板正文如下，`%s`依次对应模板字段的格式化结果：

```text
Input parameter %s of %s has incorrect dtype %s. It should be %s.
```

字段顺序为`param_name`、`entity_name`、`data_dtype`、`expected_dtype_list`。

### 排查建议

请按照报错提示修改参数值。

## 函数原型

```python
error_with_invalid_input_dtype(
    entity_name: str | int | float | cbd.ScalarValue | list | tuple,
    param_name: str | int | float | cbd.ScalarValue | list | tuple,
    data_dtype: str | int | float | cbd.ScalarValue | list | tuple,
    expected_dtype_list: str | int | float | cbd.ScalarValue | list | tuple,
    *,
    tag: str = "",
) -> None
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `entity_name` | 输入 | 被诊断的算子或实体名称，写入模板中的`op_name`字段。 |
| `param_name` | 输入 | 被诊断的参数名称。 |
| `data_dtype` | 输入 | 实际输入数据类型。 |
| `expected_dtype_list` | 输入 | 允许的数据类型集合或说明。 |
| `tag` | 输入 | 可选，诊断标签，仅限关键字传入的`str`，默认值为`""`，不能含NUL；在DSL中须为编译期常量。 |

## 返回值说明

无返回值（Python返回`None`）。

## 约束说明

见[通用日志约束](./log.md#约束说明)。

## 调用示例

以下示例在普通Python中记录一次EZ0007错误诊断，日志输出配置见[日志输出配置](./log.md#日志输出配置)。

```python
import cannbotdsl as cbd


def main():
    # 模拟调用方已判定的错误，仅记录诊断，不执行错误条件检查。
    cbd.log.error_with_invalid_input_dtype(
        'DemoOp',
        'x',
        'int8',
        ['float16', 'float32'],
        tag="validation",
    )
    print("error_with_invalid_input_dtype example passed")


if __name__ == "__main__":
    main()
```

预期结果（除日志外的稳定输出）：

```text
error_with_invalid_input_dtype example passed
```

ERROR日志正文如下，时间、进程号和源码位置随运行环境变化：

```text
Input parameter x of DemoOp has incorrect dtype int8. It should be [float16, float32].
```
