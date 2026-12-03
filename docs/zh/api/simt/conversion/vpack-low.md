# simt.vpack_low

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

单输入时复制x的低分量到结果的两个分量；双输入时依次取x、y的低分量组成短向量。

## 函数原型

```python
simt.vpack_low(x: ShortVector, y: ShortVector | None = None) -> ShortVector
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| x | 输入 | float16x2或bfloat16x2短向量。 |
| y | 输入 | 可选，同dtype短向量，默认值为`None`。 |

## 返回值说明

返回与x同dtype的两分量短向量。

## 约束说明

- 本页使用`float16x2`或`bfloat16x2`，不扩展到整数或三、四分量短向量。
- 双输入必须同dtype，第一个分量x为低位，第二个分量y为高位；本接口不执行任意字节拼接。

## 调用示例

提取短向量的低分量，并打印结果。

```python
import torch
import torch_npu
import cannbotdsl as cbd


@cbd.kernel
def demo(src, dst, old):
    with cbd.vf(mode='simt'):
        x = cbd.simt.make_short_vector(src[0], src[1])
        y = cbd.simt.make_short_vector(src[2], src[3])
        z = cbd.simt.vpack_low(x, y)
        dst[0] = z.x
        dst[1] = z.y
        r = cbd.simt.vpack_low(x)
        old[0] = r.x
        old[1] = r.y


@cbd.host
def run(src, dst, old):
    demo[cbd.dim3(1), cbd.dim3(1)](src, dst, old)


def main():
    src = torch.tensor([1, 2, 3, 4], device='npu', dtype=torch.float16)
    dst = torch.zeros(2, device='npu', dtype=torch.float16)
    old = torch.zeros(2, device='npu', dtype=torch.float16)
    run(src, dst, old)
    torch.npu.synchronize()
    assert dst.cpu().tolist() == [1, 3]
    assert old.cpu().tolist() == [1, 1]
    print(dst.cpu().tolist())


if __name__ == "__main__":
    main()
```

预期结果：

```text
[1.0, 3.0]
```
