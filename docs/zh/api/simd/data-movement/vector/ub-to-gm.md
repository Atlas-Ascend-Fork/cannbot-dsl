# UB→GM

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

<span id="搬运说明"></span>

将UB中的有效数据写回GM。普通写回覆盖目标原值；原子写回将源数据与对应的GM原值执行加法、取小或取大。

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
| `dst` | 输入/输出 | GM目标Tensor。默认覆盖；启用原子写入时先读取原值再更新。源、目标块间距分别由各自布局确定。分区写回时，使用`dst.partition(dim=..., part_id=...)`指定目标分区。 |
| `src` | 输入 | UB源Tensor，元素类型与目标一致。连续存放或具有固定块间距的数据均通过源视图描述。 |
| `options` | 输入 | 可选，默认值为`None`。`l2_cache_ctl`可取0、1、2、4，默认0。`atomic`可取`"none"`、`"add"`、`"min"`、`"max"`；`atomic_add`可用布尔值或运行时布尔标量选择是否累加。两种原子配置互斥。配置对象由[copy_options](../basic/copy-options.md#参数说明)创建。 |

## 返回值说明

返回`None`。默认将搬运结果写入`dst`；启用原子操作时，将结果与`dst`的原值按指定模式合并后写回。

## 约束说明

每块的有效长度可以不是32字节的整数倍。UB源须预留按32字节对齐读取的空间，GM只写入有效元素，块间空隙及目标视图之外的数据保持原值。启用原子更新时，源与GM目标须使用相同的`int8`、`int16`、`int32`、`bfloat16`、`float16`或`float32`类型。

以3行17列FP16为例，UB源行步长为64个元素，GM目标行步长为25个元素。每行有效长度为34字节，两端下一行的起点分别前进128字节和50字节。UB为每行预留64字节对齐读取空间，GM每行只覆盖前17列，余下8列保持原值。

## 调用示例

以下示例将同一组FP32数据从UB写回两个GM目标，在Host侧分别校验覆盖和原子累加的结果。

```python
import cannbotdsl as cbd
import torch
import torch_npu


@cbd.kernel
def write_back(src, out, total):
    values = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.float32, cbd.make_layout((16,)))
    cbd.mem_copy(values, src)
    if cbd.get_subblock_id() == 0:
        cbd.mem_copy(out, values)
        cbd.mem_copy(total, values, options=cbd.copy_options(atomic_add=True))

@cbd.host
def launch(src, out, total):
    write_back[1](src, out, total)


def main():
    values = torch.arange(3, 19, dtype=torch.float32)
    src = values.to("npu:0")
    out = torch.full_like(src, 10)
    total = torch.full_like(src, 10)
    launch(src, out, total)
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu(), values, rtol=0, atol=0)
    torch.testing.assert_close(total.cpu(), values + 10, rtol=0, atol=0)
    print("UB->GM example passed")


if __name__ == "__main__":
    main()
```

预期结果：

```text
UB->GM example passed
```

两个GM目标的首元素初值均为10。源首元素为3，覆盖写回得到3，原子累加得到13。
