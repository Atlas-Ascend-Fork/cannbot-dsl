# CANNBOTDSL_BINARY_MODE

## 功能描述

控制框架是否使用预编译二进制产物。

- **类型**：字符串（枚举值）。
- **默认值**：`prefer`。

## 取值说明

下表适用于保留核函数源码的算子。`force_jit`由算子开发者通过[run.setOpConfig](../../../api/utils/compilation/host/set-op-config.md)为单个Host入口设置，默认值为`False`。

| 环境变量取值 | `force_jit=False` | `force_jit=True` |
| --- | --- | --- |
| `prefer`（默认值） | 优先使用匹配的预编译产物，未命中时在线编译 | 在线编译 |
| `require` | 只使用预编译产物，未命中时报错 | 在线编译 |
| `off` | 在线编译 | 在线编译 |

表中的在线编译会先查找编译缓存。缓存命中时直接复用已有程序，无需重新编译。

## 配置示例

在Linux Bash中执行以下命令，要求使用预编译产物。此设置适用于`force_jit=False`的Host入口。

```bash
export CANNBOTDSL_BINARY_MODE=require
```

## 使用约束

- 环境变量仅支持表中的小写取值。
- 对于保留源码的算子，`force_jit=True`优先于环境变量。该设置仅对指定的Host入口生效，其他入口仍按各自的配置执行。

> [!CAUTION]注意
> [隐藏核函数源码](../../programming/compilation/aot-packaging.md#隐藏核函数源码)（试验）后，算子无法在线编译。在`prefer`和`require`模式下，找不到匹配的预编译产物时会报错。设置`off`或`force_jit=True`会跳过预编译产物查找，即使包中有匹配的程序，调用`cbd.compile`也会报错。

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持
