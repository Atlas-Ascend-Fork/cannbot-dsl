# compile_aicpu_kernel

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

`compile_aicpu_kernel`将`@aicpu_kernel`声明的函数编译为可在NPU上执行的AI CPU算子，并返回可用于启动该算子的对象。

## 函数原型

```python
compile_aicpu_kernel(
    kernel: Kernel,
    *,
    workdir: str | PathLike[str] | None = None,
    launch_mode: str = "interface",
    npu_arch: str = "dav-3510",
    enable_host_lib_build: bool = False,
    keep_sources: bool | None = None,
) -> CompiledAicpuKernel
```

从`cannbotdsl.aicpu.toolchain`导入。`Kernel`和`CompiledAicpuKernel`表示框架返回的对象，用户不需要直接构造。

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `kernel` | 输入 | `@aicpu_kernel`返回的函数句柄。 |
| `workdir` | 输入 | 可选，保存编译结果的目录。默认值为`None`。省略或传入`None`时，框架会创建临时目录。指定目录不存在时会自动创建，调用方需要具有写权限。接受路径字符串或实现`os.PathLike[str]`的对象。 |
| `launch_mode` | 输入 | 参数传递方式。默认值为`"interface"`。常规使用传入`"interface"`，启动时按参数类字段名称传入参数。`"legacy"`为保留模式，启动时通过`param_addr`传入已打包参数结构的设备地址。 |
| `npu_arch` | 输入 | 可选，目标NPU架构，默认值为`"dav-3510"`。应与实际运行设备和编译环境匹配。 |
| `enable_host_lib_build` | 输入 | 可选，是否额外生成用于主机CPU验证的动态库。默认值为`False`，只编译设备库。设为`True`时，还会用主机C++ 编译器生成 `<kernel名>_host.so`，可通过返回对象的`run_host_lib(...)` 调用该库。 |
| `keep_sources` | 输入 | 可选。默认值为`None`，保留生成的源文件。设为`False`时，编译完成后删除生成的源文件。 |

## 返回值说明

返回已编译的AI CPU算子对象，可传入stream和参数调用[launch](./launch.md)启动。

## 约束说明

编译前需安装对应版本的CANN Toolkit，并加载该安装目录的`set_env.sh`。
`ASCEND_HOME_PATH`必须指向该CANN安装目录，`compile_aicpu_kernel()` 通过它查找Bisheng和AI CPU交叉编译工具链。

## 调用示例

以下示例编译一个整数数组复制函数，在当前NPU stream上启动并检查结果。

```python
import tempfile

import torch
import torch_npu

import cannbotdsl as cbd
import cannbotdsl.aicpu
from cannbotdsl.aicpu.toolchain import compile_aicpu_kernel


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

    with tempfile.TemporaryDirectory() as workdir:
        compiled = compile_aicpu_kernel(
            copy_values,
            workdir=workdir,
            launch_mode="interface",
        )
        compiled.launch(
            cbd.aicpu.current_raw_stream(0),
            source=source.data_ptr(),
            output=output.data_ptr(),
            count=source.numel(),
        )
        torch.testing.assert_close(output.cpu(), source.cpu())

    print("compile example passed")


if __name__ == "__main__":
    main()
```

预期结果：

```text
compile example passed
```
