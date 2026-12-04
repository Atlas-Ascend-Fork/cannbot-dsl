# mem_copy

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

将`src`指定的数据搬运到`dst`指定的存储区域。源、目标Tensor的存储位置决定搬运通路，逻辑形状决定有效数据范围。布局、步长和视图变换决定读写地址及是否需要格式转换。可通过`options`配置搬运选项。部分搬运通路支持在搬运过程中对数据进行处理，并将结果写入`dst`。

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
| `dst` | 输入/输出 | 目标 [Tensor](../../data-structures/tensor-types/tensor/overview.md)，或非空`Tensor` tuple/list。<br>调用前须声明目标`Tensor`的布局及访问范围，保证内存足够；本接口不分配或扩容目标。启用原子累加时，会读取目标原值作为累加基数。 |
| `src` | 输入 | 源`Tensor`，或非空`Tensor` tuple/list。 <br>调用前须声明源`Tensor`的布局及访问范围，保证内存足够；本接口不分配或扩容目标。|
| `options` | 输入 | 可选，已创建的`CopyOptions`对象，默认值为`None`。`CopyOptions`各选项的含义、取值及适用方向见[copy_options](./copy-options.md)。 |

<span id="随路功能"></span>在支持相应功能的搬运通路上，可通过下列Tensor方法指定处理方式，并将返回的Tensor作为`src`传给`mem_copy`。

| 功能 | 调用形式 | 说明 |
| --- | --- | --- |
| [ReLU](../../data-structures/tensor-types/tensor/relu.md) | `mem_copy(dst, src.relu())` | 在L0C Buffer结果搬出时，对元素执行ReLU。 |
| [类型转换、量化与激活](../../data-structures/tensor-types/tensor/convert.md) | `mem_copy(dst, src.convert(dtype, scale=scale))` | 在L0C Buffer结果搬出时，按目标数据类型、缩放系数和可选激活参数处理数据。 |
| [填充](../../data-structures/tensor-types/tensor/pad.md) | `mem_copy(dst, src.pad((0, 6), value=0))` | 在最后一维的末尾填充6个零，将原数据和填充数据写入目标。 |

各方法的参数和调用示例见表中链接。

搬运分区通过[Tensor.partition](../../data-structures/tensor-types/tensor/partition.md)指定；原子写入和FP32通道拆分通过[copy_options](./copy-options.md)指定。

## 返回值说明

返回`None`，包括目标为tuple/list的情况。搬运不修改已有Tensor的形状或布局；后续继续使用事先声明的目标Tensor，需要访问局部结果时显式取得相应视图。

## 约束说明

- 不支持直接GM→GM搬运；需要经受支持的片上存储中转。
- 对同一存储区域，写入完成后才能读取；读取完成前不得覆盖或释放。跨流水或跨核访问须按数据依赖同步。

各搬运方向对数据类型、布局和功能组合的要求见[搬运方向说明](../overview.md#搬运方向说明)中的对应方向页，地址对齐、存储边界和同步要求见[数据搬运通用约束](../constraints.md)。

## 调用示例

以下Kernel接收两个形状均为 `(16,)`、类型均为`float32`的GM Tensor，经UB将`src`复制到`dst`。

```python
import cannbotdsl as cbd
import torch
import torch_npu


@cbd.kernel
def copy_kernel(src, dst):
    slots = cbd.RingBuffer(
        cbd.MemLoc.UB, cbd.dtypes.float32, cbd.make_layout((16,)), depth=1
    )
    cbd.mem_copy(slots.next_write(), src)
    cbd.mem_copy(dst, slots.next_read())


@cbd.host
def copy(src, dst):
    copy_kernel[1](src, dst)


def main():
    src = torch.arange(16, dtype=torch.float32).to("npu:0")
    dst = torch.empty_like(src)
    copy(src, dst)
    torch.npu.synchronize()
    torch.testing.assert_close(dst.cpu(), src.cpu(), rtol=0, atol=0)
    print("mem_copy example passed")


if __name__ == "__main__":
    main()
```

预期结果：

```text
mem_copy example passed
```

目标与源逐元素一致。
