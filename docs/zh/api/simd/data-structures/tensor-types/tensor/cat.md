# cat

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

沿`dim`按输入顺序拼接多个Tensor，生成描述拼接关系的表达式。构造表达式时不读取元素或分配结果存储。

## 函数原型

```python
cat(tensors: list[Tensor] | tuple[Tensor, ...], dim: int = 0)
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| tensors | 输入 | 非空列表或元组。各[Tensor](./overview.md)的元素类型、秩及拼接轴以外各维的长度须相同。 |
| dim | 输入 | 拼接轴，默认0；对秩为N的输入，可取−N到N−1，负数从末轴向前计数。 |

## 返回值说明

返回张量拼接表达式。结果在`dim`上的长度为各输入在该轴上的长度之和，其余维度保持原大小。

## 约束说明

将表达式传给`mem_copy`时，所选搬运通路须支持该组源、目标、拼接轴和存储布局。

## 调用示例

将GM输入沿第0维分成两段，再通过拼接表达式搬入UB，校验写回结果。

```python
import torch
import torch_npu
import cannbotdsl as cbd


@cbd.kernel
def example_kernel(src, out):
    buf = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.float32, cbd.make_layout((4, 8)))
    cbd.mem_copy(buf, cbd.cat((src[:2, None], src[2:, None]), dim=0))
    cbd.mem_copy(out, buf)


@cbd.host
def run(src, out):
    example_kernel[1](src, out)


def main():
    src = torch.arange(32, dtype=torch.float32).reshape(4, 8)
    out = torch.empty_like(src, device="npu")
    run(src.npu(), out)
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu(), src)
    print("cat example passed")


if __name__ == "__main__":
    main()
```

预期结果：

```text
cat example passed
```
