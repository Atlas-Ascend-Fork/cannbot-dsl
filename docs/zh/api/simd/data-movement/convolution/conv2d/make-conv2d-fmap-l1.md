# make_conv2d_fmap_l1

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

为一个输入特征图块分配L1 Buffer。所需容量由 [fmap_l1_shape](./fmap-l1-shape.md) 使用相同的`tile`参数计算。

缓冲区由 [conv2d_load_fmap](./conv2d-load-fmap.md) 写入，供 [conv2d_load_im2col](./conv2d-load-im2col.md) 读取；本接口只分配空间，不加载数据。

## 函数原型

```python
make_conv2d_fmap_l1(dtype: DType, spec: Conv2dSpec, *, tile: Sequence[int]) -> Buffer
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| dtype | 输入 | 指定L1 Buffer的元素类型。<br>必填，无默认值。<br>支持`dtypes.float16`、`dtypes.bfloat16`，须与`spec.dtype`相同；两种类型每个元素均占2B。类型见[DType](../../../data-structures/data-types.md)。 |
| spec | 输入 | 卷积配置，用于推导输出宽度、输入窗口大小及缓冲区容量。<br>必填，无默认值。<br>须为 [make_conv2d_spec](./make-conv2d-spec.md) 创建的`Conv2dSpec`对象。 |
| `tile` | 输入 | `(BM, BC)`，接收恰好包含2个编译期整数的元组或列表。`BM`为每块处理的输出空间位置数，按行展开输出高、宽后计数。`BC`为每块处理的输入通道数，按当前分组计数。<br>必填，无默认值，须以关键字传入。<br>`BM`须为正的16的整数倍且不超过65535。`BC`为16或32。`Kh × Kw × BC`不超过32767。最大输入窗口高度乘输入宽度不超过65535。 |

## 返回值说明

返回位于L1 Buffer的一维`Buffer`，元素类型为`dtype`，形状为`spec.fmap_l1_shape(tile=tile)`，以`data_format="nd"` 声明原始存储空间。后续`conv2d_load_fmap`将数据按NC1HWC0排布写入；ND声明本身不执行格式转换。

## 约束说明

缓冲区须在前一次读取结束后才能复用；多级流水应使用独立槽位管理读写依赖。

## 调用示例

分配特征图的L1 Buffer，搬入输入数据后校验缓冲内容。

```python
import torch
import torch_npu
import cannbotdsl as cbd


@cbd.kernel
def load_fmap(x, y):
    spec = cbd.make_conv2d_spec(
        dtype=cbd.dtypes.float16,
        input_shape=(1, 16, 2, 8),
        filter_shape=(32, 16, 1, 1),
    )
    tile = spec.tile(tile=(16, 16, 16), coord=(0, 0, 0))
    fmap = cbd.make_conv2d_fmap_l1(cbd.dtypes.float16, spec, tile=(16, 16))
    cbd.conv2d_load_fmap(fmap, x, tile)
    # 将 L1 数据原样读回，用于校验存储排布。
    ub = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.float16, cbd.make_layout((256,)))
    cbd.mem_copy(ub, fmap)
    # L1→UB 默认写入 AIV0，仅由 AIV0 写回。
    if cbd.get_subblock_id() == 0:
        cbd.mem_copy(y, ub)


@cbd.host
def run(x, y):
    load_fmap[1](x, y)


def main():
    x = torch.arange(256, dtype=torch.float16).reshape(1, 16, 2, 8)
    y = torch.empty(256, dtype=torch.float16, device="npu")
    run(x.npu(), y)
    torch.npu.synchronize()
    expected = x.reshape(1, 1, 16, 2, 8).permute(0, 1, 3, 4, 2).contiguous()
    torch.testing.assert_close(y.cpu(), expected.reshape(-1), rtol=0, atol=0)
    print("conv2d_load_fmap example passed")


if __name__ == "__main__":
    main()
```

预期结果：

```text
conv2d_load_fmap example passed
```

参见 [conv2d_load_fmap调用示例](./conv2d-load-fmap.md#调用示例)：使用`make_conv2d_fmap_l1`分配L1 Buffer，再调用`conv2d_load_fmap`加载特征图，并读回校验NC1HWC0排布。
