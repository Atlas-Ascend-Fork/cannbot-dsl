# get_subblock_dim

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

获取当前 Block 内与当前核类型相同的计算核数量。

## 函数原型

```python
get_subblock_dim() -> Int64
```

## 参数说明

无

## 返回值说明

返回类型为 `Int64`。Cube 算子和 Vector 算子均返回 `1`。Mix 算子的每个 Block 包含一个 AIC 和两个 AIV，因此在 AIC 上返回 `1`，在 AIV 上返回 `2`。

## 约束说明

无

## 调用示例

以下示例读取各子核的数量，并在Host侧打印结果。

```python
import torch
import torch_npu

import cannbotdsl as cbd

@cbd.kernel
def _kernel(output):
    output[cbd.get_subblock_id()] = cbd.get_subblock_dim()

@cbd.host
def run(output):
    _kernel[1](output)

def main():
    output = torch.full((2,), -1, dtype=torch.int64, device="npu")
    run(output)
    torch.npu.synchronize()
    values = [value for value in output.cpu().tolist() if value >= 0]
    assert values and set(values) <= {1, 2}
    print(f"subblock_dims: {sorted(set(values))}")

if __name__ == "__main__":
    main()
```

预期结果：

```text
subblock_dims: <[1]、[2] 或 [1, 2]>
```
