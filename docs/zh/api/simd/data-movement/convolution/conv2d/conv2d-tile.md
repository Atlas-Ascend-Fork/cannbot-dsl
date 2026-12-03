# Conv2dTile

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

为当前卷积块取得特征图、权重和计算结果的Tensor视图。先用 [Conv2dSpec.tile](./tile.md) 选定切块，再调用以下方法，把已有缓冲区的有效范围交给搬运或矩阵乘接口。

## 函数原型

```python
tile.l0a_view(slot: Tensor) -> Tensor
tile.l1b_view(slot: Tensor) -> Tensor
tile.l0b_view(slot: Tensor) -> Tensor
tile.l0c_view(slot: Tensor) -> Tensor
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| slot | 输入 | 对应存储位置的已分配缓冲区。必填，无默认值。类型为 [`Tensor`](../../../data-structures/tensor-types/tensor/overview.md)。 |

`slot`的容量和布局须满足下表。

| 方法 | 缓冲区容量及布局 |
| --- | --- |
| `l0a_view` | L0A Buffer，按 `(BM, Kh×Kw×BC)` 预留。 |
| `l1b_view` | L1 Buffer，使用ZN视图，按 `(BN, Kh×Kw×BC)` 预留。 |
| `l0b_view` | L0B Buffer，按 `(BN, Kh×Kw×BC)` 分配后交换逻辑轴。 |
| `l0c_view` | L0C Buffer，按 `(BM, BN)` 预留。 |

## 返回值说明

返回与`slot`共享存储的Tensor视图。创建视图时无需分配新缓冲区。

## 约束说明

特征图加载、权重加载、矩阵乘与输出写回须使用匹配的切块信息。缓冲区容量须覆盖补齐后的物理访问范围。

## 调用示例

使用同一卷积块生成权重、输入和累加视图，核对1×1卷积的输出。

```python
import cannbotdsl as cbd
import torch
import torch_npu


@cbd.kernel
def conv2d(x, weight, output):
    dtype = cbd.dtypes.float16
    spec = cbd.make_conv2d_spec(
        dtype=dtype, input_shape=(1, 16, 2, 8), filter_shape=(32, 16, 1, 1)
    )
    tile = spec.tile(tile=(16, 32, 16), coord=(0, 0, 0))
    fmap = cbd.make_conv2d_fmap_l1(dtype, spec, tile=(16, 16))
    weights = cbd.Buffer(cbd.MemLoc.L1, dtype, cbd.make_layout((32, 16))).permute(1, 0)
    a = cbd.Buffer(cbd.MemLoc.L0A, dtype, cbd.make_layout((16, 16)))
    b = cbd.Buffer(cbd.MemLoc.L0B, dtype, cbd.make_layout((32, 16))).permute(1, 0)
    c = cbd.Buffer(cbd.MemLoc.L0C, cbd.dtypes.float32, cbd.make_layout((16, 32)))

    cbd.conv2d_load_fmap(fmap, x, tile)
    cbd.conv2d_load_filter(weights, weight, tile)
    a_view = tile.l0a_view(a)
    b_view = tile.l0b_view(b)
    c_view = tile.l0c_view(c)
    cbd.conv2d_load_im2col(a_view, fmap, tile)
    cbd.mem_copy(b_view, tile.l1b_view(weights))
    cbd.matmul(c_view, a_view, b_view, init=True)
    cbd.conv2d_store_output(output, c_view, tile)


@cbd.host
def run(x, weight, output):
    conv2d[1](x, weight, output)


if __name__ == "__main__":
    x = ((torch.arange(256).reshape(1, 16, 2, 8) % 13 - 6) / 8).half()
    w = ((torch.arange(512).reshape(32, 16, 1, 1) % 7 - 3) / 8).half()
    y = torch.empty((1, 32, 2, 8), dtype=torch.float16, device="npu")
    run(x.npu(), w.npu(), y)
    torch.npu.synchronize()
    expected = torch.nn.functional.conv2d(x.float(), w.float()).half()
    torch.testing.assert_close(y.cpu(), expected, rtol=0, atol=0)
    print("Conv2dTile example passed")
```

预期结果：

```text
Conv2dTile example passed
```

见 [conv2d_store_output调用示例](./conv2d-store-output.md#调用示例)，其中使用四个视图方法完成单块二维卷积。
