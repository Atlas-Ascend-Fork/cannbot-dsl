# vbitsort

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

将`scores`中的分数每32个分为一组，各组独立降序排序，将分数和对应的原始索引写入`dst`。

## 函数原型

```python
vbitsort(dst: Tensor, scores: Tensor, indices: Tensor, *, repeat: int = 1) -> None
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| dst | 输出 | 连续UB Tensor，与`scores`同类型。每组输出32条记录，每条占8字节。 |
| scores | 输入 | 连续UB Tensor，元素类型为float16或float32，每组32个分数。 |
| indices | 输入 | 连续UB Tensor，元素类型为uint32，与分数逐元素对应。 |
| repeat | 输入 | 编译期整数，取值0～255，默认1。取0时不访问存储。 |

## 返回值说明

无返回值。排序记录写入`dst`，每条记录从字节0开始存放分数，从字节4开始存放索引。float16记录的字节2和3为保留位。

## 约束说明

三个操作数的起始地址均须32字节对齐，目标写入范围须与两个输入的读取范围分离。

## 调用示例

对32个不同分数排序，并校验每条输出记录的分数和索引。

```python
import torch
import torch_npu
import cannbotdsl as cbd


@cbd.kernel
def example_kernel(scores, ids, out):
    s = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.float32, cbd.make_layout((32,)))
    idx = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.uint32, cbd.make_layout((32,)))
    records = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.float32, cbd.make_layout((64,)))
    cbd.mem_copy(s, scores)
    cbd.mem_copy(idx, ids.view(dtype=cbd.dtypes.uint32))
    cbd.vbitsort(records, s, idx)
    cbd.mem_copy(out, records)


@cbd.host
def run(scores, ids, out):
    example_kernel[1](scores, ids, out)


def main():
    scores = torch.arange(32, dtype=torch.float32)
    ids = torch.arange(100, 132, dtype=torch.int32)
    out = torch.empty(64, dtype=torch.float32, device="npu")
    run(scores.npu(), ids.npu(), out)
    torch.npu.synchronize()
    records = out.cpu().reshape(32, 2)
    torch.testing.assert_close(records[:, 0], scores.flip(0))
    torch.testing.assert_close(records[:, 1].contiguous().view(torch.int32), ids.flip(0))
    print("vbitsort example passed")


if __name__ == "__main__":
    main()
```

预期结果：

```text
vbitsort example passed
```
