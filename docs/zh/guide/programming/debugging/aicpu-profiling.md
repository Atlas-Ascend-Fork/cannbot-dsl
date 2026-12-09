# AI CPU性能分析

用`msprof`采集AI CPU核函数，查看每次任务的设备执行耗时，以及输入输出Tensor的shape、dtype和format。

## 准备算子 {#使用前准备}

加载CANN环境，使用支持Tensor性能上报的CANNBot-DSL安装包。将核函数编译为`interface`模式的动态库；已有旧动态库时需重新编译。调用[launch](../../../api/aicpu/launch.md)时，GM字段直接传入NPU Tensor对象。

可以采集自己的算子脚本，也可以将[@aicpu_kernel的调用示例](../../../api/utils/decorators/aicpu-kernel.md#调用示例)保存为`aicpu_copy.py`。下文以该示例为例：核函数`copy_values`将3个`int64`元素从`source`复制到`output`。

## 采集任务数据 {#运行与验证}

在脚本所在目录运行：

```bash
msprof --application="python aicpu_copy.py" --task-time=on --ai-core=on --output=./profile
find ./profile -name 'op_summary_*.csv'
```

示例通过数值校验后打印`[2, 5, 9]`。性能数据保存在`./profile`下。

## 在报告中找到算子 {#采集与查看}

打开`op_summary_*.csv`，按以下顺序查看：

1. **找任务。** 筛选`Task Type`为`AI_CPU`、`Op Name`为`copy_values`的行。`Task Duration(us)`是该次任务在设备上的执行时间，单位为微秒。
2. **核对输入和输出。** 查看该行输入、输出的Shapes、Data Types和Formats。本例两者的shape均为`[3]`，dtype为`INT64`，format为`ND`。

### 自定义报告中的名称 {#自定义名称与参数角色}

默认使用入口函数名，`gm_in`字段作为输入，`gm_out`字段作为输出。要在报告中区分同名算子，通过装饰器的`profile`参数传入[ProfileSpec](../../../api/utils/diagnostics/profiling.md#aicpu-接口配置)。例如，在示例的核函数定义前添加以下配置，并将装饰器改为`@cbd.aicpu.aicpu_kernel(profile=copy_profile)`：

```python
copy_profile = cbd.ProfileSpec(
    name="copy.custom", op_type="Copy", inputs=("source",), outputs=("output",)
)
```

重新编译并采集后，按`Op Name`为`copy.custom`、`OP Type`为`Copy`查找。`inputs`和`outputs`填写参数类中的GM字段名。

## 报告缺少Tensor信息时 {#常见问题}

先确认使用的是新编译的`interface`动态库，再检查`launch`传入的是Tensor对象。若显式设置了`ProfileSpec`，只有列入输入、输出或读写角色的字段才会上报。
