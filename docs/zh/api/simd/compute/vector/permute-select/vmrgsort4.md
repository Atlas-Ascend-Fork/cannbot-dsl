# vmrgsort4

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

按分数降序归并2、3或4路已有序的记录队列，保留每条记录的索引。输入记录格式见[vbitsort](./vbitsort.md)。

## 函数原型

```python
vmrgsort4(
    dst: Tensor,
    sources: list[Tensor] | tuple[Tensor, ...] | Tensor,
    *,
    lengths: list[int | ScalarValue] | tuple[int | ScalarValue, ...],
    repeat: int = 1,
    valid_bit: int = 15,
    if_exhausted_suspension: bool = False,
) -> None
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| dst | 输出 | 连续UB Tensor，起始地址32字节对齐，元素类型与源相同。 |
| sources | 输入 | 通常为四个连续UB视图组成的列表或元组，各自按8字节对齐。元素类型为float16或float32。未启用的队列也须传入有效视图。 |
| lengths | 输入 | 长度为4的列表或元组，依次指定各队列的记录数，每条记录8字节。启用的队列长度为1～4095，可传入设备端整数标量；未启用的队列长度须取0。 |
| repeat | 输入 | 编译期整数，取值1～255，默认1。 |
| valid_bit | 输入 | 有效队列掩码，从最低位起依次对应第一个至第四个输入队列。仅支持3、7和15。3启用前两路，7启用前三路，15启用全部四路，默认15。 |
| if_exhausted_suspension | 输入 | 默认False，归并全部有效记录。设为True时，任一有效队列耗尽即停止，只写入已归并的前缀。 |

## 返回值说明

无返回值。归并后的记录写入`dst`。

## 约束说明

目标与源的访问范围须分离。`repeat > 1`时，四路队列须等长且在同一分配内连续存放，`valid_bit`取15，并关闭提前停止。此时若长度在运行时确定，`sources`须传入一个覆盖全部轮次的打包视图，源和目标均须容纳`4 × 单路长度 × repeat`条记录。

## 调用示例

将四路各含8条记录的降序队列归并，校验全部32条记录。

```python
import torch
import torch_npu
import cannbotdsl as cbd


@cbd.kernel
def example_kernel(src, out):
    layout = cbd.make_layout((64,))
    queues = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.float32, layout)
    result = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.float32, layout)
    cbd.mem_copy(queues, src)
    cbd.vmrgsort4(result, (queues[:16], queues[16:32], queues[32:48], queues[48:]),
                  lengths=(8, 8, 8, 8))
    cbd.mem_copy(out, result)


@cbd.host
def run(src, out):
    example_kernel[1](src, out)


def main():
    scores = torch.arange(31, -1, -1, dtype=torch.float32).reshape(8, 4).T.contiguous()
    ids = scores.to(torch.int32) + 100
    records = torch.empty((4, 8, 2), dtype=torch.float32)
    records[:, :, 0] = scores
    records[:, :, 1] = ids.view(torch.float32)
    out = torch.empty(64, dtype=torch.float32, device="npu")
    run(records.flatten().npu(), out)
    torch.npu.synchronize()
    merged = out.cpu().reshape(32, 2)
    expected = torch.arange(31, -1, -1, dtype=torch.float32)
    torch.testing.assert_close(merged[:, 0], expected)
    torch.testing.assert_close(merged[:, 1].contiguous().view(torch.int32), expected.int() + 100)
    print("vmrgsort4 example passed")


if __name__ == "__main__":
    main()
```

预期结果：

```text
vmrgsort4 example passed
```
