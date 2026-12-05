# log统一错误模板

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

记录形状、类型或属性等标准错误及其公共规则，每个接口的原型、参数、错误信息和调用示例分别在对应接口页维护。

## 接口索引

| 错误码 | 接口 | 场景 |
| --- | --- | --- |
| EZ0001 | [error_with_invalid_input_shape](./error_with_invalid_input_shape.md) | 记录算子输入形状校验错误。 |
| EZ0002 | [error_with_invalid_attr](./error_with_invalid_attr.md) | 记录算子属性值校验错误。 |
| EZ0003 | [error_with_invalid_attr_size](./error_with_invalid_attr_size.md) | 记录算子属性大小校验错误。 |
| EZ0004 | [error_with_invalid_input](./error_with_invalid_input.md) | 记录算子输入参数为空校验错误。 |
| EZ0005 | [error_with_invalid_input_shapesize](./error_with_invalid_input_shapesize.md) | 记录算子输入形状大小校验错误。 |
| EZ0006 | [error_with_invalid_input_format](./error_with_invalid_input_format.md) | 记录算子输入格式校验错误。 |
| EZ0007 | [error_with_invalid_input_dtype](./error_with_invalid_input_dtype.md) | 记录算子输入数据类型校验错误。 |
| EZ0008 | [error_for_invalid_shape](./error_for_invalid_shape.md) | 记录参数形状校验错误。 |
| EZ0009 | [error_for_invalid_shape_with_reason](./error_for_invalid_shape_with_reason.md) | 记录参数形状校验错误（附带原因说明）。 |
| EZ0010 | [error_for_invalid_shapes_with_reason](./error_for_invalid_shapes_with_reason.md) | 记录多个参数形状校验错误（附带原因说明）。 |
| EZ0011 | [error_for_invalid_shapedim](./error_for_invalid_shapedim.md) | 记录参数形状维度校验错误。 |
| EZ0012 | [error_for_invalid_shapedim_with_reason](./error_for_invalid_shapedim_with_reason.md) | 记录参数形状维度校验错误（附带原因说明）。 |
| EZ0013 | [error_for_invalid_shapedims_with_reason](./error_for_invalid_shapedims_with_reason.md) | 记录多个参数形状维度校验错误（附带原因说明）。 |
| EZ0014 | [error_for_invalid_shapesize](./error_for_invalid_shapesize.md) | 记录参数形状大小校验错误。 |
| EZ0015 | [error_for_invalid_shapesize_with_reason](./error_for_invalid_shapesize_with_reason.md) | 记录参数形状大小校验错误（附带原因说明）。 |
| EZ0016 | [error_for_invalid_shapesizes_with_reason](./error_for_invalid_shapesizes_with_reason.md) | 记录多个参数形状大小校验错误（附带原因说明）。 |
| EZ0017 | [error_for_invalid_format](./error_for_invalid_format.md) | 记录参数格式校验错误。 |
| EZ0035 | [error_for_invalid_format_with_reason](./error_for_invalid_format_with_reason.md) | 记录参数格式校验错误（带原因）。 |
| EZ0018 | [error_for_invalid_formats_with_reason](./error_for_invalid_formats_with_reason.md) | 记录多个参数格式校验错误（附带原因说明）。 |
| EZ0019 | [error_for_invalid_dtype](./error_for_invalid_dtype.md) | 记录参数数据类型校验错误。 |
| EZ0020 | [error_for_invalid_dtype_with_reason](./error_for_invalid_dtype_with_reason.md) | 记录参数数据类型校验错误（附带原因说明）。 |
| EZ0021 | [error_for_invalid_dtypes_with_reason](./error_for_invalid_dtypes_with_reason.md) | 记录多个参数数据类型校验错误（附带原因说明）。 |
| EZ0022 | [error_for_invalid_tensornum](./error_for_invalid_tensornum.md) | 记录参数张量数量校验错误。 |
| EZ0023 | [error_for_invalid_tensornums_with_reason](./error_for_invalid_tensornums_with_reason.md) | 记录多个参数张量数量校验错误（附带原因说明）。 |
| EZ0024 | [error_for_invalid_value](./error_for_invalid_value.md) | 记录参数值校验错误。 |
| EZ0025 | [error_for_invalid_listsize](./error_for_invalid_listsize.md) | 记录参数列表大小校验错误。 |
| EZ0026 | [error_for_invalid_value_with_reason](./error_for_invalid_value_with_reason.md) | 记录参数值校验错误（附带原因说明）。 |
| EZ0027 | [error_for_invalid_values_with_reason](./error_for_invalid_values_with_reason.md) | 记录多个参数值校验错误（附带原因说明）。 |
| EZ0028 | [error_for_invalid_stride](./error_for_invalid_stride.md) | 记录参数stride校验错误。 |
| EZ0029 | [error_for_file_path](./error_for_file_path.md) | 记录文件路径无效错误。 |
| EZ0030 | [error_for_file_open](./error_for_file_open.md) | 记录文件打开失败错误。 |
| EZ0031 | [error_for_file_parse](./error_for_file_parse.md) | 记录文件解析失败错误。 |
| EZ0032 | [error_for_invalid_config](./error_for_invalid_config.md) | 记录配置项值无效错误。 |
| EZ0033 | [error_for_invalid_config_with_reason](./error_for_invalid_config_with_reason.md) | 记录配置项值无效错误（带原因）。 |
| EZ0034 | [error_for_invalid_configs_with_reason](./error_for_invalid_configs_with_reason.md) | 记录多配置项值无效错误（带原因）。 |
| EZ0036 | [error_for_invalid_graph_node](./error_for_invalid_graph_node.md) | 记录图节点无效错误。 |
| EZ0037 | [error_for_invalid_argument_with_reason](./error_for_invalid_argument_with_reason.md) | 记录参数无效错误（带原因）。 |
| EZ0038 | [error_for_invalid_listsize_with_reason](./error_for_invalid_listsize_with_reason.md) | 记录参数列表大小校验错误（带原因）。 |

## 导入方式

统一使用`import cannbotdsl as cbd`导入，通过`cbd.log.xxx`调用。自定义格式的诊断信息见[通用日志](./log.md)。

## 返回值说明

无返回值（Python返回`None`）。

## 约束说明

见[通用日志约束](./log.md#约束说明)。

## 调用示例

以下示例按[日志输出配置](./log.md#日志输出配置)设置运行环境，在普通Python和Host中记录输入形状错误，`rows=1`时执行单元素拷贝，`rows=2`时记录错误并跳过Kernel，最后在Host侧校验结果。

```python
import torch
import torch_npu
import cannbotdsl as cbd


@cbd.kernel
def copy_one(x, y):
    y[0, 0] = x[0, 0]


@cbd.host
def entry(x, y, rows: int = 1):
    if rows != 1:
        cbd.log.error_with_invalid_input_shape(
            "ShapeDemo", 0, (rows, 1), (1, 1), tag="validation"
        )
    else:
        copy_one[1](x, y)


def main():
    # 普通 Python 也可使用同一接口；此处只记录诊断，不抛业务异常。
    cbd.log.error_with_invalid_input_shape(
        "ShapeDemo", 0, (2, 1), (1, 1), tag="validation"
    )
    torch.npu.set_device(0)
    x = torch.tensor([[3.0]], device="npu", dtype=torch.float32)
    y = torch.zeros_like(x)
    spec = cbd.TensorSpec((1, 1), cbd.dtypes.float32)
    program = cbd.compile(entry, spec, spec)
    try:
        program(x, y, 1)
        torch.npu.synchronize()
        torch.testing.assert_close(y.cpu(), x.cpu())
        y.zero_()
        program(x, y, 2)
        torch.npu.synchronize()
        # 非法参数的分支没有启动 Kernel，因此输出保持为零。
        torch.testing.assert_close(y.cpu(), torch.zeros((1, 1)))
    finally:
        program.close()
    print("error_message example passed")


if __name__ == "__main__":
    main()
```

预期结果（除日志外的稳定输出）：

```text
error_message example passed
```
