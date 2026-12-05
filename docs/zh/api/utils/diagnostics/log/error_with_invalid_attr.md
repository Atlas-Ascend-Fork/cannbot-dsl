# error_with_invalid_attr

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

记录算子属性值校验错误。调用方判定错误条件后调用本接口，按ERROR级别记录诊断并上报`EZ0002`。普通Python与无CANN环境执行的行为见[通用日志约束](./log.md#约束说明)。

### 错误信息

模板正文如下，`%s`依次对应模板字段的格式化结果：

```text
Attribute %s of %s has incorrect value %s. It should be %s.
```

字段顺序为`attr_name`、`entity_name`、`incorrect_val`、`correct_val`。

### 排查建议

检查算子的属性是否正确。

## 函数原型

```python
error_with_invalid_attr(
    entity_name: str | int | float | cbd.ScalarValue | list | tuple,
    attr_name: str | int | float | cbd.ScalarValue | list | tuple,
    incorrect_val: str | int | float | cbd.ScalarValue | list | tuple,
    correct_val: str | int | float | cbd.ScalarValue | list | tuple,
    *,
    tag: str = "",
) -> None
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `entity_name` | 输入 | 被诊断的算子或实体名称，写入模板中的`op_name`字段。 |
| `attr_name` | 输入 | 属性名称。 |
| `incorrect_val` | 输入 | 实际的错误属性值。 |
| `correct_val` | 输入 | 期望或允许的属性值。 |
| `tag` | 输入 | 可选，诊断标签，仅限关键字传入的`str`，默认值为`""`，不能含NUL；在DSL中须为编译期常量。 |

## 返回值说明

无返回值（Python返回`None`）。

## 约束说明

见[通用日志约束](./log.md#约束说明)。

## 调用示例

以下示例在普通Python中记录一次EZ0002错误诊断，日志输出配置见[日志输出配置](./log.md#日志输出配置)。

```python
import cannbotdsl as cbd


def main():
    # 模拟调用方已判定的错误，仅记录诊断，不执行错误条件检查。
    cbd.log.error_with_invalid_attr(
        'DemoOp',
        'axis',
        -1,
        0,
        tag="validation",
    )
    print("error_with_invalid_attr example passed")


if __name__ == "__main__":
    main()
```

预期结果（除日志外的稳定输出）：

```text
error_with_invalid_attr example passed
```

ERROR日志正文如下，时间、进程号和源码位置随运行环境变化：

```text
Attribute axis of DemoOp has incorrect value -1. It should be 0.
```
