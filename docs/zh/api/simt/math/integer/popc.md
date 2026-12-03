# simt.popc

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

统计输入的全部位中值为1的位数。

## 函数原型

```python
simt.popc(x: ScalarValue) -> int32
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `x` | 输入 | 待处理的输入值，`uint32`或`uint64`标量。 |

## 返回值说明

返回`int32`标量。`uint32`输入的结果范围为0～32，`uint64`输入的结果范围为0～64。

## 约束说明

无

## 调用示例

使用一组固定输入调用`simt.popc`，校验并打印结果。

```python
import torch
import torch_npu
import cannbotdsl as cbd


@cbd.kernel
def compute(src, dst):
    with cbd.vf(mode='simt'):
        dst[0] = cbd.simt.popc(src[0])


@cbd.host
def run(src, dst):
    compute[cbd.dim3(1), cbd.dim3(1)](src, dst)


def main():
    src = torch.tensor([0x100000001], dtype=torch.uint64, device='npu')
    dst = torch.empty((1,), dtype=torch.int32, device='npu')
    run(src, dst)
    torch.npu.synchronize()
    expected = torch.tensor([2], dtype=torch.int32)
    torch.testing.assert_close(dst.cpu(), expected, rtol=0, atol=0)
    print(dst.cpu().tolist())


if __name__ == "__main__":
    main()
```

预期结果：

```text
[2]
```
