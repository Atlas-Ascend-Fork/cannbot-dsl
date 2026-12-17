# range_end

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

结束[range_start](./range_start.md)开启的采集区间，将命名区间和其中实际发生的阶段事件写入Chrome Trace文件。

## 函数原型

```python
profiler.range_end(token: object) -> None
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `token` | 输入 | 本次`range_start`返回的区间标识。每个标识只能用于结束该区间一次。 |

## 返回值说明

无返回值。结果写入开始采集时确定的文件。

## 约束说明

须在开始采集的同一进程、同一线程和同一执行上下文中结束区间。算子调用可能抛出异常时，可在`finally`中结束采集，以保存已记录的事件。

## 调用示例

以下示例采集一次算子调用，将结果写入当前目录的`step_trace.json`，并在采集结束后校验算子输出。

<!-- #region range-example -->

```python
import torch
import torch_npu

import cannbotdsl as cbd


@cbd.kernel
def write_value(dst):
    cbd.scalar.cube_store_bypass(dst.ptr(0), 42)


@cbd.host
def run(dst):
    write_value[1](dst)


def main():
    dst = torch.zeros(1, dtype=torch.int32, device="npu")
    token = cbd.profiler.range_start("write_step", output="step_trace.json")
    try:
        run(dst)
    finally:
        cbd.profiler.range_end(token)

    # 在采集区间外等待设备完成写入，再校验结果。
    torch.npu.synchronize()
    assert dst.cpu().item() == 42
    print("step_trace.json saved")


if __name__ == "__main__":
    main()
```

预期输出：

```text
step_trace.json saved
```

<!-- #endregion range-example -->

### 查看Chrome Trace

1. 在Chrome地址栏输入`chrome://tracing`，将`step_trace.json`拖入页面。在服务器上运行示例时，先将文件复制到使用浏览器的电脑。
2. 在时间线上查找`write_step`，点击事件查看开始时间和持续时间。首次编译时可查看`pass.process`（编译Pass）、`codegen`（源码生成）和`compile`（编译与链接）。命中缓存时，跳过的阶段不会出现在时间线上。
3. 查看`host.submit`可了解Host下发耗时。对示例中的算子，计时到最后一次核函数下发返回为止，设备随后执行核函数的时间不计入此事件。

### 判断区间状态

点击命名区间（如`write_step`），查看`args.status`。按示例在`finally`中结束区间时，正常完成记为`ok`。新异常向区间外传播，或通过`raise exc`显式重新抛出原异常时，记为`error`。

例如，加载算子库失败后，在`except`中为重新编译单独开启区间。编译成功时，该区间应为`ok`。部分版本可能受外层异常影响而显示`error`，可查看`compile`事件的状态核对编译结果。

> [!NOTE]重新抛出原异常
> 在同一个`except`块中开启区间并用不带参数的`raise`重新抛出原异常时，区间仍可能显示`ok`。如需记录原操作的失败，请在原操作开始前开启区间，在`finally`中结束区间后再处理异常。
