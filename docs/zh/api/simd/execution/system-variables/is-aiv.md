# is_aiv

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

判断当前编译通道是否为Vector（AIV）。

## 函数原型

```python
is_aiv() -> Boolean
```

## 参数说明

无

## 返回值说明

返回`Boolean`值。AIV编译通道返回`True`，AIC或MIX编译通道返回`False`。

## 约束说明

无

## 调用示例

以下示例将is_aiv的判断结果写回GM，并在Host侧打印。

```python
import cannbotdsl as cbd
import torch
import torch_npu


@cbd.kernel
def query_kernel(output):
    if cbd.is_aiv():
        output[0] = 1
    else:
        output[0] = 0


@cbd.host
def run(output):
    query_kernel[1](output)


def main():
    output = torch.full((1,), -1, dtype=torch.int64, device="npu")
    run(output)
    torch.npu.synchronize()
    assert output.item() in (0, 1)
    print("is_aiv:", bool(output.cpu()[0].item()))


if __name__ == "__main__":
    main()
```

预期结果：

```text
is_aiv: <True或False>
```
