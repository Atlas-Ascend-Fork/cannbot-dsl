# dbp

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

在AI CPU核函数中打印标签和整数值，用于检查执行分支和中间结果。

## 函数原型

```python
dbp(label: str, *values: int | ScalarValue) -> None
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `label` | 输入 | 字符串常量，用于标识本次输出。 |
| `values` | 输入 | 需要打印的整数值，按传入顺序输出。 |

## 返回值说明

无返回值。

## 约束说明

在设备上执行时，`dbp`使用设备侧打印功能。在Host上运行编译生成的验证库时，`dbp`将内容写入标准输出。[Kernel.run_host](./run-host.md)不输出`dbp`的打印内容。

## 调用示例

调用[compile_aicpu_kernel](./compile.md)时设置`enable_host_lib_build=True`，同时生成设备库和Host验证库。调用`compiled.run_host_lib`运行验证库，在Host上查看输入值。

```python
import cannbotdsl as cbd
import cannbotdsl.aicpu.toolchain


class Args:
    out: cbd.aicpu.gm_out(cbd.dtypes.int64)
    n: cbd.dtypes.int64


@cbd.aicpu.aicpu_kernel
def add_one(args: Args):
    dbp("input", args.n)
    args.out[0] = args.n + 1
    return 0


compiled = cbd.aicpu.toolchain.compile_aicpu_kernel(add_one, enable_host_lib_build=True)
out = cbd.aicpu.HostBuffer([0], cbd.dtypes.int64)
status = compiled.run_host_lib(out=out, n=7)
assert status == 0
assert out.np[0] == 8
```

输出如下。

```text
input 7
```
