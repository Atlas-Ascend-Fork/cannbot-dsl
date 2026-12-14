# get_block_num

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

获取本次Kernel启动配置的逻辑核数。

## 函数原型

```python
get_block_num() -> Int64
```

## 参数说明

无

## 返回值说明

返回本次Kernel启动时指定的逻辑核数，类型为`Int64`。

例如，Mix 算子启动 8 个 Block，每个 Block 包含一个 AIC 和两个 AIV。所有 AIC 和 AIV 调用本接口时均返回 `8`。

## 约束说明

无

## 调用示例

以下示例将Kernel启动的逻辑核数设为4，读取并打印该数量。

```python
import torch
import torch_npu

import cannbotdsl as cbd

@cbd.kernel
def _get_block_num_kernel(output):
    cbd.scalar.vec_store_bypass(output.ptr(cbd.get_block_idx()), cbd.get_block_num())

@cbd.host
def run(output):
    _get_block_num_kernel[4](output)

def main():
    output = torch.empty(4, dtype=torch.int64, device="npu:0")
    run(output)
    torch.npu.synchronize()

    assert output.cpu().tolist() == [4, 4, 4, 4]
    print(f"block_num={output.cpu().tolist()[0]}")

if __name__ == "__main__":
    main()
```

预期结果：

```text
block_num=4
```
