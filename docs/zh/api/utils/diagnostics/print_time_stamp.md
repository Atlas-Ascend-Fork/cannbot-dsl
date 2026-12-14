# print_time_stamp

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

在Kernel标量代码中标记一个位置，记录设备周期计数、程序计数器（PC）和执行该位置的核。给两个位置分配不同编号，可以比较同一核执行到这两处的周期差。

## 函数原型

```python
print_time_stamp(marker_id: int) -> None
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `marker_id` | 输入 | 必选，打点位置编号，支持位置传参和关键字传参。取0～4294967295的整数常量或`dtypes.uint32`动态标量，不接受布尔值和浮点数。0～65535为Ascend C保留区间，自定义打点推荐使用65536～4294967295，并为不同代码位置分配不同编号。 |

同一位置在循环中可以复用编号，每次执行都会产生一条打点记录。超出范围的常量或类型不符的动态参数会导致编译报错。

## 返回值说明

无返回值。

## 约束说明

- 支持在 Cube、Vector 和 Mix 算子的标量代码中调用，包括核函数及其调用的 `@jit` 辅助函数。不支持在 VF 函数体、纯 SIMT 核函数、CPU 仿真和算子入图场景中使用。
- 打点记录的是标量代码执行到该处的时间。要测量异步搬运或计算的完成时间，应按算子所需的同步关系，在相应同步点之后打点。
- 打点本身有开销，高频打点可能耗尽调试缓冲区。
- 提交核函数后，在 Host 侧调用 `torch.npu.synchronize()` 等待当前设备上的任务完成，也可以只同步该核函数所在的流。打点日志异步输出，同步调用返回时，终端上可能还看不到全部记录。

## 调用示例

下面的示例演示如何在核函数中记录时间戳。核函数先记录打点`71001`，再将输出张量的第一个元素设为`17`，最后记录打点`71002`。将示例保存为`timestamp_demo.py`。

```python
import torch
import torch_npu
import cannbotdsl as cbd


@cbd.kernel
def marked_kernel(output):
    # 标记写入前的位置。
    cbd.print_time_stamp(71001)
    cbd.scalar.cube_store_bypass(output.ptr(0), 17)
    # 标记写入后标量代码执行到的位置。
    cbd.print_time_stamp(71002)


@cbd.host
def run(output):
    marked_kernel[1](output)


def main():
    program = cbd.compile(run, cbd.TensorSpec((1,), cbd.dtypes.int64))
    try:
        output = torch.zeros(1, dtype=torch.int64, device="npu")
        program(output)
        torch.npu.synchronize()
        assert output.cpu().item() == 17
    finally:
        program.close()


if __name__ == "__main__":
    main()
```

### 预期输出

运行示例后，在终端查看CANN输出。每个用户打点包含一条时间戳记录和一条核信息记录。下面按编号列出两组输出；尖括号表示随运行变化的值，实际日志可能交错。

```text
descId is 71001, rsv is 0, timeStamp is <cycle1>, pcPtr is <pc1>, entry is <entry>.
[AIC Block 0/1] [CANNBotDSL][timestamp-core] coreType=AIC coreIndex=<core> blockIdx=0 descId=71001 entry=<entry>
descId is 71002, rsv is 0, timeStamp is <cycle2>, pcPtr is <pc2>, entry is <entry>.
[AIC Block 0/1] [CANNBotDSL][timestamp-core] coreType=AIC coreIndex=<core> blockIdx=0 descId=71002 entry=<entry>
```

`descId`对应代码中的打点编号，`timeStamp`是设备周期计数，`pcPtr`是打点时的PC。核信息行中的`coreType`和`coreIndex`标识执行该打点的核。

需要按核保存打点记录时，可用`show_kernel_debug_data`将原生`.bin`文件解析为CSV，见[按核采集与解析时间戳](../../../guide/programming/debugging/performance-measurement.md#按核采集与解析时间戳)。
