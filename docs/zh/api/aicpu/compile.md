# compile_aicpu_kernel

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

将`@cbd.aicpu.aicpu_kernel`声明的AI CPU核函数编译为设备动态库。

## 函数原型

```python
cbd.aicpu.toolchain.compile_aicpu_kernel(
    kernel: Kernel,
    *,
    workdir: str | PathLike[str] | None = None,
    launch_mode: str = "interface",
    npu_arch: str = "dav-3510",
    enable_host_lib_build: bool = False,
    keep_sources: bool | None = None,
) -> CompiledAicpuKernel
```

该接口位于`cannbotdsl.aicpu.toolchain`。也可直接调用核函数对象的`kernel.compile(workdir=None, *, launch_mode="interface", keep_sources=None)`。该方法使用相同的默认编译配置，三个参数的含义见下表。指定目标架构或生成Host验证库时，使用`compile_aicpu_kernel`。

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `kernel` | 输入 | `@cbd.aicpu.aicpu_kernel`返回的核函数对象。 |
| `workdir` | 输入 | 可选，保存编译结果的目录。默认值为`None`。省略或传入`None`时，框架会创建临时目录。指定目录不存在时会自动创建，调用方需要具有写权限。接受路径字符串或实现`os.PathLike[str]`的对象。 |
| `launch_mode` | 输入 | 参数传递方式。默认值为`"interface"`。常规使用传入`"interface"`，启动时按参数类字段名称传入参数。`"legacy"`为保留模式，启动时通过`param_addr`传入已打包参数结构的设备地址。 |
| `npu_arch` | 输入 | 可选，目标NPU架构，默认值为`"dav-3510"`。应与实际运行设备和编译环境匹配。 |
| `enable_host_lib_build` | 输入 | 可选，默认为`False`，仅生成设备库。设为`True`时，还会使用Host上的C++ 编译器生成验证库。 |
| `keep_sources` | 输入 | 可选。默认值为`None`，保留生成的源文件。设为`False`时，编译完成后删除生成的源文件。 |

## 返回值说明

返回`CompiledAicpuKernel`对象。编译一次后，可以多次调用该对象的`launch`方法，在指定的NPU执行流上启动核函数。

如果编译时设置了`enable_host_lib_build=True`，还可调用该对象的`run_host_lib`方法在Host上运行验证库，见[dbp的调用示例](./dbp.md#调用示例)。

## 约束说明

- 在Host侧编译和启动核函数。编译前安装CANN Toolkit并加载`set_env.sh`，确保`ASCEND_HOME_PATH`指向CANN安装目录。
- 使用默认的`interface`模式时，按参数类的字段名传参。标量字段传入Python整数，GM字段可传入NPU Tensor或整数设备地址。使用`legacy`模式时，仅通过`param_addr`传入已打包参数结构的设备地址。
- 直接传入Tensor时，所有Tensor须在当前NPU上、内存连续且元素类型与GM字段一致。每个Tensor最多8维，各维大小须在`uint32`范围内。启动时使用该设备当前TorchNPU执行流的句柄。
- 传入设备地址时，地址与执行流须对应同一NPU。输入和输出缓冲区须保持有效，直到任务执行完成。

需要在性能报告中查看Tensor的shape、dtype和format时，使用`interface`模式并直接传入Tensor。只传入设备地址时，框架无法获取这些信息。字段配置见[ProfileSpec](../utils/diagnostics/profiling.md#aicpu-接口配置)，采集方法见[AI CPU性能分析](../../guide/programming/debugging/aicpu-profiling.md)。

## 调用示例

下面的核函数将`source`中的`count`个整数复制到`output`。`compiled`是编译返回的对象。调用`compiled.launch`时，第一个参数是[current_raw_stream](./current-raw-stream.md)返回的执行流句柄，其余参数分别对应`CopyArgs`中的三个字段。

```python
import torch
import torch_npu

import cannbotdsl as cbd
import cannbotdsl.aicpu.toolchain


class CopyArgs:
    source: cbd.aicpu.gm_in(cbd.aicpu.I64)
    output: cbd.aicpu.gm_out(cbd.aicpu.I64)
    count: cbd.aicpu.I64


@cbd.aicpu.aicpu_kernel
def copy_values(args: CopyArgs):
    for i in range(args.count):
        args.output[i] = args.source[i]
    return 0


def main():
    torch.npu.set_device(0)
    source = torch.tensor([2, 5, 9], dtype=torch.int64, device="npu:0")
    output = torch.empty_like(source)

    # 编译核函数。
    compiled = cbd.aicpu.toolchain.compile_aicpu_kernel(copy_values)

    # 在当前 NPU 执行流上启动核函数。
    stream = cbd.aicpu.current_raw_stream(0)
    compiled.launch(stream, source=source, output=output, count=source.numel())

    # 将结果复制到 Host 后校验。
    result = output.cpu()
    torch.testing.assert_close(result, source.cpu())
    print(result.tolist())


if __name__ == "__main__":
    main()
```

`launch`返回`0`表示Host侧已完成任务提交。读取结果前需等待设备执行完成。本例通过`output.cpu()`将结果复制到Host，校验通过后输出如下。

```text
[2, 5, 9]
```
