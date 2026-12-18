# flush_aic_error_debug

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

捕获设备执行异常后，等待框架处理已收到的AIC/AIV异常报告。报告位置和源码定位方法见[AIC/AIV异常诊断](../../../guide/programming/debugging/aic-error-debug.md)。

## 函数原型

```python
cbd.flush_aic_error_debug(timeout: int | float = 3.0) -> None
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `timeout` | 输入 | 最长等待时间，单位为秒。可传入非负整数或浮点数，默认为3秒。 |

## 返回值说明

无返回值。

## 约束说明

该接口不执行NPU流同步，也不会主动触发异常采集。尚未收到的设备异常不在此次等待范围内。

## 调用示例

在捕获异常的分支中等待报告处理，再继续抛出原异常。示例正常运行时不会产生异常报告。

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


x = torch.arange(64, dtype=torch.float32, device="npu")
out = torch.empty_like(x)
try:
    run(x, out)
    # 在此处检查异步提交的任务是否执行成功。
    torch.npu.synchronize()
except RuntimeError:
    cbd.flush_aic_error_debug()
    raise
torch.testing.assert_close(out.cpu(), x.cpu())
```
