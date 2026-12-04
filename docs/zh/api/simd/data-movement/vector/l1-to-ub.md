# L1 Buffer→UB {#l1→ub}

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

<span id="搬运说明"></span>

从L1 Buffer源视图的起点连续读取一段数据，写入指定AIV的UB。搬运长度由UB目标视图的物理跨度决定，包括行间空隙和末行预留空间。

## 函数原型

```python
mem_copy(
    dst: Tensor | tuple[Tensor, ...] | list[Tensor],
    src: Tensor | tuple[Tensor, ...] | list[Tensor],
    options: CopyOptions | None = None,
) -> None
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `dst` | 输出 | 一个UB目标Tensor，其物理布局决定连续写入的字节数。`dst_subblock`选择该UB所属的AIV。 |
| `src` | 输入 | 一个L1 Buffer源Tensor，与目标元素类型相同。从源视图起点连续读取，物理范围须覆盖目标所需的全部字节。 |
| `options` | 输入 | 可选，默认值为`None`。`dst_subblock`取0或1，分别选择AIV0或AIV1；省略时写入AIV0。该通路一次写入一个AIV，不支持双目标、缩放或填充。配置对象由[copy_options](../basic/copy-options.md#参数说明)创建。 |

## 返回值说明

返回`None`。搬运结果写入`dst`。

## 约束说明

- 两端起点须按32字节对齐，物理布局须能静态确定。
- UB目标物理跨度须是32字节的正整数倍，最多为65535个32字节块。L1 Buffer源视图从起点起须至少提供同样多的连续字节，两端的实际分配均须覆盖本次访问。
- 这条通路只生成一个连续块，行间空隙和末行预留区也会被写入。搬运不进行分形格式转换、数据类型转换或矩阵转置。目标核参数见[copy_options](../basic/copy-options.md#参数说明)。

## 调用示例

以下示例将L1 Buffer中的128字节FP16数据搬到AIV1的UB，通过同一UB存储的连续视图写回GM，校验有效元素及行内预留空间。搬运时，L1 Buffer源视图和UB目标视图均使用逻辑形状`(2, 16)`及行步长32。

```python
import cannbotdsl as cbd
import torch
import torch_npu


@cbd.kernel
def copy_to_aiv1(src, out):
    full = cbd.make_layout((2, 32))
    data = cbd.Buffer(cbd.MemLoc.L1, cbd.dtypes.float16, full, data_format="nd")
    storage = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.float16, full)
    rows = cbd.make_layout((2, 16), stride=(32, 1))
    dst = cbd.from_tensor(storage, layout=rows, physical_layout=rows, data_format="nd")
    cbd.mem_copy(data, src)
    src_view = cbd.from_tensor(data, layout=rows, physical_layout=rows, data_format="nd")
    cbd.mem_copy(dst, src_view, options=cbd.copy_options(dst_subblock=1))
    if cbd.get_subblock_id() == 1:
        cbd.mem_copy(out, storage)

@cbd.host
def launch(src, out):
    copy_to_aiv1[1](src, out)


def main():
    values = torch.arange(64, dtype=torch.float16).reshape(2, 32)
    out = torch.full_like(values, -1, device="npu:0")
    launch(values.to("npu:0"), out)
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu(), values, rtol=0, atol=0)
    print("L1->UB example passed")


if __name__ == "__main__":
    main()
```

预期结果：

```text
L1->UB example passed
```
