# Host.setOpConfig

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

在Python中为指定的Host入口`run`设置编译选项。`run`可以是[@host](../../decorators/host.md)修饰的函数，也可以是[aot.generate_entry_modules](../opkit/generate-entry-modules.md)生成的入口（试验）。

## 函数原型

```python
run.setOpConfig(
    *,
    superkernel: bool | dict | None = None,
    compile: dict | None = None,
) -> None
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `superkernel` | 输入 | 设置是否启用SuperKernel及其相关选项。可传入布尔值或字典。`True`等价于`{"enabled": True}`。 |
| `compile` | 输入 | 编译配置字典，用于控制是否跳过预编译产物的查找。 |

### `superkernel`配置

| 字段 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `enabled` | `bool` | `False` | 设为`True`时，在普通入口之外生成SuperKernel入口。 |
| `early_start` | `bool` | `False` | 设为`True`时，为当前入口请求[EarlyStart](../../../../guide/programming/advanced/superkernel.md#earlystart)优化。 |
| `num_variants` | `int` | `1` | 生成的等价SuperKernel模板实例数，取值为1～4。 |
| `disable_dcci` | `bool` | `False` | 设为`True`时，由算子自行保证缓存一致性。 |
| `disable_batchmode_check` | `bool` | `False` | 仅支持默认值。 |
| `blockdim_scale_up` | `bool` | `False` | 仅支持默认值。 |

### `compile`配置

| 字段 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `force_jit` | `bool` | `False` | 设为`False`时，按[CANNBOTDSL_BINARY_MODE](../../../../guide/appendix/env_vars/CANNBOTDSL_BINARY_MODE.md)决定是否查找预编译产物。设为`True`时，即使环境变量为`require`，该入口也会跳过预编译产物查找，仍可复用编译缓存。 |

## 返回值说明

无返回值。

## 约束说明

- 在调用Host入口或`cbd.compile(run, ...)`前设置。配置在当前Python执行上下文中对该入口持续生效。
- 每次调用`run.setOpConfig`都会替换整份配置，未指定的选项恢复默认值。调用`run.setOpConfig()`可恢复全部默认值。
- 将`early_start`或`disable_dcci`设为`True`，或将`num_variants`设为大于1的值时，须同时将`enabled`设为`True`。
- 按中间表示（IR）或按调用规格查找预编译产物时，`enabled`、`num_variants`、`early_start`和`disable_dcci`均须与目标程序的配置一致。`force_jit`不参与匹配。
- 使用生成的入口时，可在调用`cbd.compile`前设置`superkernel`，选择已发布的程序。生成的入口没有核函数源码，设置`force_jit=True`后调用`cbd.compile`会报错。

## 调用示例

本例为复制算子启用SuperKernel，并将`force_jit`设为`True`，跳过预编译产物的查找。

```python
import torch
import torch_npu
import cannbotdsl as cbd


@cbd.kernel
def copy_kernel(x: cbd.Tensor, out: cbd.Tensor):
    buf = cbd.Buffer(cbd.MemLoc.UB, x.dtype, cbd.make_layout((64,)))
    cbd.mem_copy(buf, x)
    cbd.mem_copy(out, buf)


@cbd.host
def run(x: cbd.Tensor, out: cbd.Tensor):
    copy_kernel[1](x, out)


run.setOpConfig(
    superkernel={"enabled": True},
    compile={"force_jit": True},
)
x = torch.arange(64, dtype=torch.float32, device="npu")
out = torch.empty_like(x)
run(x, out)
torch.testing.assert_close(out.cpu(), x.cpu())
```
