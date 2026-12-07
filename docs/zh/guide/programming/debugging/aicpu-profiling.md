# AICPU Tensor参数与Profiling

独立AICPU Kernel的`interface`模式支持直接传入NPU `torch.Tensor`。
框架在下发时上报实际shape、dtype、storage format和输入输出角色，任务类型为`AI_CPU`。
采集仍由外部工具启动；元数据上报不读取Tensor内容，也不额外同步设备。

## 使用前准备

使用包含AICPU Tensor profiling的安装包，并重新编译`interface`动态库。此路径已在Ascend 950PR&950DT系列产品的一款设备上使用CANN 9.2验证。

接口定义见 [@aicpu_kernel](../../../api/utils/decorators/aicpu-kernel.md)、[launch](../../../api/aicpu/launch.md) 和 [ProfileSpec](../../../api/utils/diagnostics/profiling.md#aicpu-接口配置)。

## 运行与验证

先加载CANN环境，并使用包含CANNBotDSL、PyTorch和TorchNPU的Python环境。
下面的示例面向`dav-3510`，保存为`aicpu_copy.py`后运行：

```python
import torch
import torch_npu  # noqa: F401

import cannbotdsl as cbd
import cannbotdsl.aicpu.toolchain


class Args:
    x: cbd.aicpu.gm_in(cbd.aicpu.I32)
    out: cbd.aicpu.gm_out(cbd.aicpu.I32)
    size: cbd.aicpu.U32


@cbd.aicpu.aicpu_kernel
def copy(a: Args):
    for i in range(a.size):
        a.out[i] = a.x[i]
    return 0


torch.npu.set_device(0)
device = torch.npu.current_device()
compiled = cbd.aicpu.toolchain.compile_aicpu_kernel(
    copy, workdir="./copy_build", launch_mode="interface", npu_arch="dav-3510"
)
x = torch.arange(32, dtype=torch.int32, device=f"npu:{device}")
out = torch.zeros_like(x)
compiled.launch(cbd.aicpu.current_raw_stream(device), x=x, out=out, size=x.numel())
torch.npu.synchronize()
torch.testing.assert_close(out.cpu(), x.cpu())
print("AICPU copy passed")
```

执行`python aicpu_copy.py`，预期打印`AICPU copy passed`。

需要在profiling中解析并上报输入输出shape时，应像上例一样直接传入Tensor对象，
例如`x=x, out=out`，而不是`x=x.data_ptr(), out=out.data_ptr()`。
裸指针只携带内存地址，不包含shape信息，框架无法从地址解析Tensor的实际形状。

`gm_in`字段默认作为输入，`gm_out`字段默认作为输出，名称和算子类型默认使用函数名。
示例中的同步用于等待执行结果并校验数值，不是上报所需操作。

## 自定义名称与参数角色

将上例的`copy`定义替换为以下代码，其他代码保持一致：

```python
import cannbotdsl as cbd
import cannbotdsl.aicpu.toolchain

@cbd.aicpu.aicpu_kernel(
    profile=cbd.ProfileSpec(
        name="copy.custom",
        op_type="Copy",
        inputs=("x",),
        outputs=("out",),
    )
)
def copy(a: Args):
    for i in range(a.size):
        a.out[i] = a.x[i]
    return 0
```

角色列表引用`Args`的GM字段名，例如`x`，不是结构体形参名`a`。
显式角色列表替代默认推导；只填写`name`或`op_type`时不报告Tensor列表。
放入`inouts`的字段同时作为输入和输出上报。

## 采集与查看

```bash
msprof --application="python aicpu_copy.py" --task-time=on --ai-core=on --output="./profile"
```

在`op_summary_*.csv`中查看对应`AI_CPU`任务的名称、类型，以及Input/Output的
Shapes、Data Types、Formats字段。上述默认示例上报shape `32`、dtype `INT32`、format `ND`。
报告字段的展示由采集工具版本决定，通用说明见 [Profiling Tensor信息上报](../../../api/utils/diagnostics/profiling.md)。

## 常见问题

- Tensor必须在同一NPU上且连续，dtype与GM元素类型一致；调用前将该设备设为当前设备。
- `stream_handle`必须来自该设备当前TorchNPU stream的`current_raw_stream()`。
  使用非默认stream时，在对应的`torch.npu.stream(stream)`上下文中获取句柄并调用。
- Tensor描述最多包含8个维度，维度值须能用uint32表示。属性查询失败或描述无法表示时，在下发前报错。
- 裸指针调用仍有效，但裸指针没有Tensor描述；显式角色选择的GM字段必须传入Tensor。
- 旧动态库仍可执行，获得Tensor上报能力需要重新编译。
  `legacy`参数块地址模式保持原有行为，不自动解析参数块中的Tensor。

AICPU编程入口见 [AI CPU编程基础](../model/aicpu.md)。
