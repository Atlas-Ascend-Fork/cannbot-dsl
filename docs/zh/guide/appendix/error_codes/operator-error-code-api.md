# 算子错误码参考

算子错误码接口使用`EZ0001`～`EZ0038`标识形状、类型、属性、文件和配置等错误。根据报告中的编号查找对应条目，再结合实际参数和错误原因排查；单击错误码可查看对应`cbd.log`接口的原型、参数及完整错误正文。

例如，调用方记录输入形状错误时，模板正文可能为：

```text
The 0th input of DemoOp has incorrect shape [2, 1]. It should be [1, 1].
```

该消息对应`EZ0001`，应检查第0个输入的实际形状与期望形状。

> [!NOTE]说明
> 这些错误模板由调用方在判定错误条件后调用，不自动检查Tensor或文件，也不代替业务错误处理。具体行为见[错误码接口概述](../../../api/utils/diagnostics/log/error-message-overview.md)。

框架编译及执行诊断的`EZ6xxx`见[框架错误码参考](./error-code-reference.md)。

## 输入与属性

| 错误码 | 错误描述 | 可能原因 | 处理方法 |
| --- | --- | --- | --- |
| [`EZ0001`](../../../api/utils/diagnostics/log/error_with_invalid_input_shape.md) | 输入形状不符合要求 | 指定输入Tensor的实际形状与期望形状不一致 | 核对输入序号、实际形状和期望形状，调整输入或算子规格。 |
| [`EZ0002`](../../../api/utils/diagnostics/log/error_with_invalid_attr.md) | 属性值不合法 | 算子属性值不在允许范围内 | 检查报错属性的实际值与允许取值。 |
| [`EZ0003`](../../../api/utils/diagnostics/log/error_with_invalid_attr_size.md) | 属性大小不合法 | 属性的长度或元素个数与期望值不一致 | 按算子要求调整属性大小及对应元素。 |
| [`EZ0004`](../../../api/utils/diagnostics/log/error_with_invalid_input.md) | 缺少必需输入 | 调用方检查发现必需输入或参数为空 | 补齐报错指出的输入或参数。 |
| [`EZ0005`](../../../api/utils/diagnostics/log/error_with_invalid_input_shapesize.md) | 输入形状大小不合法 | 指定输入Tensor的形状大小与期望值不一致 | 检查输入形状及其元素总数。 |
| [`EZ0006`](../../../api/utils/diagnostics/log/error_with_invalid_input_format.md) | 数据格式不合法 | 参数的数据格式不在允许格式中 | 检查实际格式与允许格式，按算子要求准备或转换数据。 |
| [`EZ0007`](../../../api/utils/diagnostics/log/error_with_invalid_input_dtype.md) | 数据类型不合法 | 参数的数据类型不在允许类型中 | 核对实际dtype与允许类型，按算子要求准备输入。 |

## 形状与维度

| 错误码 | 错误描述 | 可能原因 | 处理方法 |
| --- | --- | --- | --- |
| [`EZ0008`](../../../api/utils/diagnostics/log/error_for_invalid_shape.md) | 参数形状不合法 | 参数Tensor的实际形状与期望形状不一致 | 检查报错参数的各维长度与算子规格。 |
| [`EZ0009`](../../../api/utils/diagnostics/log/error_for_invalid_shape_with_reason.md) | 参数形状不合法 | 参数形状不满足报错reason所述条件 | 按错误原因调整参数形状，确认各维长度满足要求。 |
| [`EZ0010`](../../../api/utils/diagnostics/log/error_for_invalid_shapes_with_reason.md) | 多个参数形状不匹配 | 多个参数的形状关系不满足要求 | 结合参数名称和reason，核对各参数形状及其相互关系。 |
| [`EZ0011`](../../../api/utils/diagnostics/log/error_for_invalid_shapedim.md) | 形状维度值不合法 | 报错参数的形状维度值与期望值不一致 | 核对参数的实际维度值与期望维度值。 |
| [`EZ0012`](../../../api/utils/diagnostics/log/error_for_invalid_shapedim_with_reason.md) | 形状维度值不合法 | 参数的形状维度值不满足reason所述条件 | 按错误原因检查并调整对应维度值。 |
| [`EZ0013`](../../../api/utils/diagnostics/log/error_for_invalid_shapedims_with_reason.md) | 多个形状维度值不合法 | 多个参数的形状维度值或关系不满足要求 | 结合参数名称和reason，检查各参数的维度值。 |
| [`EZ0014`](../../../api/utils/diagnostics/log/error_for_invalid_shapesize.md) | 形状大小不合法 | 参数Tensor的形状大小与期望值不一致 | 检查参数形状及其元素总数。 |
| [`EZ0015`](../../../api/utils/diagnostics/log/error_for_invalid_shapesize_with_reason.md) | 形状大小不合法 | 参数的形状大小不满足reason所述条件 | 根据错误原因调整参数形状或元素总数。 |
| [`EZ0016`](../../../api/utils/diagnostics/log/error_for_invalid_shapesizes_with_reason.md) | 多个形状大小不合法 | 多个参数的形状大小或关系不满足要求 | 核对各参数的形状大小及报错指出的关联条件。 |

## 格式与数据类型

| 错误码 | 错误描述 | 可能原因 | 处理方法 |
| --- | --- | --- | --- |
| [`EZ0017`](../../../api/utils/diagnostics/log/error_for_invalid_format.md) | 数据格式不合法 | 参数的数据格式不在允许格式中 | 检查实际格式与允许格式，按算子要求准备或转换数据。 |
| [`EZ0018`](../../../api/utils/diagnostics/log/error_for_invalid_formats_with_reason.md) | 数据格式不合法 | 参数格式或多个参数的格式关系不满足reason所述条件 | 结合参数名称和reason检查格式及其组合。 |
| [`EZ0019`](../../../api/utils/diagnostics/log/error_for_invalid_dtype.md) | 数据类型不合法 | 参数的数据类型不在允许类型中 | 核对实际dtype与允许类型，按算子要求准备输入。 |
| [`EZ0020`](../../../api/utils/diagnostics/log/error_for_invalid_dtype_with_reason.md) | 数据类型不合法 | 参数类型或多个参数的类型组合不满足reason所述条件 | 结合参数名称和reason检查dtype及其组合。 |
| [`EZ0021`](../../../api/utils/diagnostics/log/error_for_invalid_dtypes_with_reason.md) | 数据类型不合法 | 参数类型或多个参数的类型组合不满足reason所述条件 | 结合参数名称和reason检查dtype及其组合。 |
| [`EZ0035`](../../../api/utils/diagnostics/log/error_for_invalid_format_with_reason.md) | 数据格式不合法 | 参数格式或多个参数的格式关系不满足reason所述条件 | 结合参数名称和reason检查格式及其组合。 |

## 数量、取值与步长

| 错误码 | 错误描述 | 可能原因 | 处理方法 |
| --- | --- | --- | --- |
| [`EZ0022`](../../../api/utils/diagnostics/log/error_for_invalid_tensornum.md) | Tensor数量不合法 | 指定Tensor列表的Tensor数量与期望数量不一致 | 调整Tensor列表长度，确认必需Tensor均已提供。 |
| [`EZ0023`](../../../api/utils/diagnostics/log/error_for_invalid_tensornums_with_reason.md) | 多个Tensor列表的数量不合法 | 多个Tensor列表的数量或数量关系不满足要求 | 结合参数名称和reason检查各Tensor列表长度。 |
| [`EZ0024`](../../../api/utils/diagnostics/log/error_for_invalid_value.md) | 参数值不合法 | 参数实际值与期望值或允许范围不一致 | 根据错误消息核对实际值、期望值及允许范围。 |
| [`EZ0025`](../../../api/utils/diagnostics/log/error_for_invalid_listsize.md) | 列表大小不合法 | 参数列表的元素个数与期望值不一致 | 检查列表长度，补齐或移除不符合要求的元素。 |
| [`EZ0026`](../../../api/utils/diagnostics/log/error_for_invalid_value_with_reason.md) | 参数值不合法 | 参数值不满足reason所述条件 | 根据报错原因修正对应参数值。 |
| [`EZ0027`](../../../api/utils/diagnostics/log/error_for_invalid_values_with_reason.md) | 多个参数值不合法 | 多个参数值或参数组合不满足要求 | 结合参数名称和reason检查实际值及其组合。 |
| [`EZ0028`](../../../api/utils/diagnostics/log/error_for_invalid_stride.md) | Tensor步长不合法 | 实际stride与期望步长不一致 | 检查Tensor的shape、stride和布局，按接口要求准备输入或视图。 |
| [`EZ0037`](../../../api/utils/diagnostics/log/error_for_invalid_argument_with_reason.md) | 参数不合法 | 报错参数不满足reason所述条件 | 根据参数名称和报错原因核对参数及关联输入。 |
| [`EZ0038`](../../../api/utils/diagnostics/log/error_for_invalid_listsize_with_reason.md) | 列表大小不合法 | 参数列表的元素个数不满足reason所述条件 | 按错误原因调整列表长度及关联配置。 |

## 文件与配置

| 错误码 | 错误描述 | 可能原因 | 处理方法 |
| --- | --- | --- | --- |
| [`EZ0029`](../../../api/utils/diagnostics/log/error_for_file_path.md) | 文件路径不合法 | 文件路径不满足报错reason所述条件 | 检查路径拼写、路径类型及访问权限。 |
| [`EZ0030`](../../../api/utils/diagnostics/log/error_for_file_open.md) | 文件打开失败 | 文件不存在、路径错误或当前用户无访问权限等 | 按reason检查文件是否存在、路径及访问权限。 |
| [`EZ0031`](../../../api/utils/diagnostics/log/error_for_file_parse.md) | 文件解析失败 | 文件内容或格式不符合解析要求 | 根据reason检查文件格式和内容，修复或重新生成文件。 |
| [`EZ0032`](../../../api/utils/diagnostics/log/error_for_invalid_config.md) | 配置项值不合法 | 配置文件中的某项值不符合expect指定的要求 | 核对配置文件、配置项、实际值与允许取值。 |
| [`EZ0033`](../../../api/utils/diagnostics/log/error_for_invalid_config_with_reason.md) | 配置项值不合法 | 配置文件中的某项值不满足reason所述条件 | 按错误原因修正配置项值。 |
| [`EZ0034`](../../../api/utils/diagnostics/log/error_for_invalid_configs_with_reason.md) | 多个配置项值不合法 | 多个配置项值或配置组合不满足要求 | 结合配置项名称及reason检查各项值和组合。 |

## 图节点

| 错误码 | 错误描述 | 可能原因 | 处理方法 |
| --- | --- | --- | --- |
| [`EZ0036`](../../../api/utils/diagnostics/log/error_for_invalid_graph_node.md) | 图节点不合法 | 输入图包含不满足要求的节点 | 按node_name定位节点，结合reason修正图结构或节点配置。 |
