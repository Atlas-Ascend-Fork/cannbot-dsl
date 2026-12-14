# get_block_idx

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

获取当前执行Kernel的逻辑核索引。

## 函数原型

```python
get_block_idx() -> Int64
```

## 参数说明

无

## 返回值说明

返回当前逻辑核的索引，取值范围为 `[0, get_block_num())`，类型为`Int64`。逻辑核数见 [get_block_num](./get-block-num.md)。

在 Mix 算子中，同一 Block 内的 AIC 和两个 AIV 返回相同的 Block 编号。[get_subblock_id](./get-subblock-id.md) 返回当前核的子核编号，可用于区分这两个 AIV。结合 [get_subblock_dim](./get-subblock-dim.md) 返回的每个 Block 中的 AIV 数量，可为本次启动的所有 AIV 连续编号。

```python
get_block_idx() * get_subblock_dim() + get_subblock_id()
```

## 约束说明

无

## 调用示例

以下示例将Kernel启动的逻辑核数设为4，分别读取各逻辑核的索引，并在Host侧打印结果。

```python
import torch
import torch_npu

import cannbotdsl as cbd

@cbd.kernel
def _get_block_idx_kernel(output):
    index = cbd.get_block_idx()
    cbd.scalar.vec_store_bypass(output.ptr(index), index)

@cbd.host
def run(output):
    _get_block_idx_kernel[4](output)

def main():
    output = torch.full((4,), -1, dtype=torch.int64, device="npu:0")
    run(output)
    torch.npu.synchronize()

    assert output.cpu().tolist() == [0, 1, 2, 3]
    print(f"block_indices={output.cpu().tolist()}")

if __name__ == "__main__":
    main()
```

预期结果：

```text
block_indices=[0, 1, 2, 3]
```
