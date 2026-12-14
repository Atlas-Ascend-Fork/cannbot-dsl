# load3d

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

从L1 Buffer中按NC1HWC0排布的单个样本特征图中提取卷积窗口，将每个输出位置所需的输入值展开为矩阵的一行，再把指定的矩阵区域搬入L0A Buffer或L0B Buffer，供`matmul`使用。

窗口按`stride`移动，按`dilation`取点；超出特征图边界且位于声明填充范围内的位置使用`padding`指定的值。相邻窗口重叠时，同一输入值会出现在展开矩阵的不同行中。

![Load3D按卷积窗口展开特征图](../../../figures/conv2d_im2col_windows.svg)

图中红色、黄色窗口分别展开为第一行、第二行，Ci=4仅为简化示意。此图描述逻辑展开关系，写入L0A Buffer/L0B Buffer时仍须采用相应的分形排布。

使用时，通过`feature`描述源特征图及四周填充范围，通过`filter`、`stride`、`dilation`描述窗口取数规则，通过`window`选择展开矩阵的起点和大小；`repeat`、`destination`分别控制重复搬运和目标存放位置。`window`的范围始终按转置前的矩阵描述：写入L0A Buffer时可通过`transpose`选择是否转置，写入L0B Buffer时始终转置。

令$H=\mathrm{feature.height}$、$W=\mathrm{feature.width}$，$(F_h,F_w)=\mathrm{filter}$、$(S_h,S_w)=\mathrm{stride}$、$(D_h,D_w)=\mathrm{dilation}$，则：

$$
H_o=\left\lfloor\frac{H+\mathrm{feature.pad\_top}+\mathrm{feature.pad\_bottom}-D_h(F_h-1)-1}{S_h}\right\rfloor+1
$$

$$
W_o=\left\lfloor\frac{W+\mathrm{feature.pad\_left}+\mathrm{feature.pad\_right}-D_w(F_w-1)-1}{S_w}\right\rfloor+1
$$

展开矩阵的M轴表示输出空间位置，共`H_o*W_o`项；K轴表示卷积核位置及输入通道，共`feature.channels*F_h*F_w`项。`window`在转置前选择这两个轴的范围。

## 函数原型

```python
load3d(
    dst: Tensor,
    src: Tensor,
    *,
    feature: Load3DFeatureMap,
    window: Load3DWindow,
    filter: tuple[int | ScalarValue, ...] | list[int | ScalarValue] = (1, 1),
    stride: tuple[int | ScalarValue, ...] | list[int | ScalarValue] = (1, 1),
    dilation: tuple[int | ScalarValue, ...] | list[int | ScalarValue] = (1, 1),
    transpose: bool = False,
    config_bank: str | int = "a",
    repeat: Load3DRepeat = Load3DRepeat(),
    destination: Load3DDestination | None = None,
    padding: Load3DPadding = Load3DPadding.value(0),
) -> None
```

核函数中计算得到的特征图尺寸、窗口大小等参数，也须满足参数说明中的取值范围和源、目标存储容量要求。

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| dst | 输出 | L0A Buffer或L0B Buffer目标 [`Tensor`](../../data-structures/tensor-types/tensor/overview.md) 。<br>必填，无默认值。类型为`Tensor`，起点须按512B对齐，存储须覆盖目标偏移及全部重复写入；未写入区域保持原值。 |
| src | 输入 | 源L1 Buffer [`Tensor`](../../data-structures/tensor-types/tensor/overview.md)，NC1HWC0排布。<br>必填，无默认值。类型为`Tensor`，起点须按32B对齐；元素类型须与`dst`相同，支持`int8`、`uint8`、`int16`、`uint16`、`int32`、`uint32`、`float16`、`bfloat16`、`float32`、`float8_e4m3fn`、`float8_e5m2`、`hifloat8`。 |
| feature | 输入 | 描述源特征图的高、宽、通道数及四周填充范围，见 [Load3DFeatureMap](./load3d-feature-map.md)。 |
| window | 输入 | 指定转置前展开矩阵的起点及搬运范围，见 [Load3DWindow](./load3d-window.md)。 |
| filter | 输入 | 可选，指定卷积核的高、宽，顺序为 `(filter_h, filter_w)`。<br>默认值为 `(1, 1)`。支持恰好包含2个元素的tuple或list，元素为Python整数或DSL整数标量，每项为0～511；0表示空搬运。 |
| stride | 输入 | 可选，指定窗口在高、宽方向每次移动的距离，顺序为 `(stride_h, stride_w)`。<br>默认值为 `(1, 1)`。支持恰好包含2个元素的tuple或list，元素为Python整数或DSL整数标量，每项为1～63。 |
| dilation | 输入 | 可选，指定窗口内部相邻采样点在高、宽方向的距离，顺序为 `(dilation_h, dilation_w)`；1表示连续取点。<br>默认值为 `(1, 1)`。支持恰好包含2个元素的tuple或list，元素为Python整数或DSL整数标量，每项为1～255。 |
| transpose | 输入 | 可选，指定写入L0A Buffer前是否转置展开矩阵；写入L0B Buffer时始终转置，不受此参数控制。<br>默认值为`False`。支持布尔值。 |
| config_bank | 输入 | 可选，选择本次使用的配置槽，与目标位于L0A Buffer还是L0B Buffer无关。<br>默认值为 `"a"`。支持字符串 `"a"`、`"b"` 或整数选择值`0`、`1`，分别对应配置槽A、B。 |
| repeat | 输入 | 可选，控制重复搬运次数及源数据推进方式，见 [Load3DRepeat](./load3d-repeat.md)。默认值为`Load3DRepeat()`。 |
| destination | 输入 | 可选，控制目标分形块的间距及写入起点，见 [Load3DDestination](./load3d-destination.md)。默认值为`None`。 |
| padding | 输入 | 可选，指定特征图边界填充位置使用的单元素值，见 [Load3DPadding](./load3d-padding.md)。默认值为`Load3DPadding.value(0)`。 |

## 返回值说明

无返回值。展开结果写入`dst`，不创建新的Tensor或分配存储。

## 约束说明

- 在Kernel内使用。先初始化L1 Buffer源特征图，再调用`load3d`，随后使用`matmul`等接口读取展开结果。使用自动同步时，通过同一Buffer或其共享存储的Tensor视图传递数据，不使用另外构造的裸地址代替。
- 同一批次的全部源通道平面必须在L1 Buffer中按声明的NC1HWC0排列。多个batch由调用方分别选择源视图，不把batch合并到`feature.channels`。
- 非空展开时，卷积核按`dilation`扩张后的高度、宽度不能超过填充后特征图的高度、宽度。

## 调用示例

### 二维卷积

下例用一次`load3d`和一次`matmul`完成单块3×2二维卷积。输入为NHWC `(1, 2, 9, 16)`，权重为OHWI `(32, 3, 2, 16)`。本例的16个输入通道恰好组成一个C0块，因此输入可按原有NHWC顺序展平后搬入L1 Buffer。多通道块输入须先按NC1HWC0组织。

将权重的核高、核宽和输入通道展平为K轴，得到权重矩阵B，形状为 `(32, 96)`。与此同时，`load3d`将输入窗口展开为矩阵A，形状为 `(16, 96)`。A的每一行对应一个输出空间位置，B的每一行对应一个输出通道，两者都按卷积核高、宽和输入通道的顺序排列K轴。

`matmul(c, a, b)` 计算A与B的逻辑转置的乘积，即 `(16, 96) × (96, 32) → (16, 32)`。结果C的每个元素是一个输入窗口与一个输出通道权重的点积，行对应输出空间位置，列对应输出通道。用`mem_copy`写回GM后，按NHWC `(1, 2, 8, 32)` 读取并校验。

<!-- example: conv2d_example.py -->

```python
import torch
import torch.nn.functional as F
import torch_npu
import cannbotdsl as cbd

@cbd.kernel
def conv2d(x, weight, y):
    # One NHWC batch, H=2, W=9, C=16; for C1=1 its payload is NC1HWC0.
    feature = cbd.Buffer(cbd.MemLoc.L1, cbd.dtypes.float16, cbd.make_layout((288,)), data_format="nd")
    weights = cbd.Buffer(cbd.MemLoc.L1, cbd.dtypes.float16, cbd.make_layout((32, 96)))
    a = cbd.Buffer(cbd.MemLoc.L0A, cbd.dtypes.float16, cbd.make_layout((16, 96)))
    b = cbd.Buffer(cbd.MemLoc.L0B, cbd.dtypes.float16, cbd.make_layout((32, 96)))
    c = cbd.Buffer(cbd.MemLoc.L0C, cbd.dtypes.float32, cbd.make_layout((16, 32)))
    cbd.mem_copy(feature, x)
    cbd.mem_copy(weights, weight)
    cbd.mem_copy(b, weights)
    cbd.load3d(a, feature,
        feature=cbd.Load3DFeatureMap(height=2, width=9, channels=16,
            pad_top=1, pad_bottom=1, pad_left=0, pad_right=0),
        window=cbd.Load3DWindow(m_extent=16, k_extent=96), filter=(3, 2))
    cbd.matmul(c, a, b)
    cbd.mem_copy(y, c)

@cbd.host
def run(x, weight, y):
    conv2d[1](x, weight, y)

def main():
    assert torch.npu.is_available(), "NPU is required"
    x = ((torch.arange(288).reshape(1, 2, 9, 16) % 13 - 6).float() / 8).half()
    w = ((torch.arange(32 * 3 * 2 * 16).reshape(32, 3, 2, 16) % 11 - 5).float() / 8).half()
    expected = F.conv2d(x.permute(0, 3, 1, 2).float(), w.permute(0, 3, 1, 2).float(), padding=(1, 0))
    y = torch.empty((16, 32), dtype=torch.float32, device="npu")
    run(x.flatten().npu(), w.reshape(32, 96).npu(), y)
    torch.npu.synchronize()
    torch.testing.assert_close(y.cpu().reshape(1, 2, 8, 32), expected.permute(0, 2, 3, 1), rtol=0, atol=0)
    print("conv2d example passed")

if __name__ == "__main__":
    main()
```
<!-- end-example -->

预期结果：

```text
conv2d example passed
```

### 三维卷积

输入采用NCDHW，形状为 `(1, 16, 4, 2, 9)`。权重采用 `[O, I, Kd, Kh, Kw]`，形状为 `(32, 16, 2, 3, 2)`。步长均为1，仅在高度方向上下各补1。输出有3个深度平面，每个平面包含16个空间位置和32个输出通道。

Host先将输入和权重按深度分片整理为连续存储。kernel对每个输出深度位置依次加载两张输入平面及对应权重，展开高、宽方向的窗口，累加到同一个L0C Buffer结果块。两次矩阵乘完成后写回该深度平面，Host将结果整理为NCDHW后进行校验。

```python
import cannbotdsl as cbd
import torch
import torch_npu


@cbd.kernel
def conv3d(x, weight, y):
    dtype = cbd.dtypes.float16
    fmap = cbd.Buffer(cbd.MemLoc.L1, dtype, cbd.make_layout((288,)), data_format="nd")
    w_l1 = cbd.Buffer(cbd.MemLoc.L1, dtype, cbd.make_layout((32, 96)))
    a = cbd.Buffer(cbd.MemLoc.L0A, dtype, cbd.make_layout((16, 96)))
    b = cbd.Buffer(cbd.MemLoc.L0B, dtype, cbd.make_layout((32, 96)))
    c = cbd.Buffer(cbd.MemLoc.L0C, cbd.dtypes.float32, cbd.make_layout((16, 32)))

    # 输入深度为 4，核深度为 2，深度步长为 1，无深度填充
    # 输出深度为 (4 - 2) // 1 + 1 = 3
    for od in range(3):
        # 核深度为 2，每个输出深度位置累加两张输入平面的贡献
        for kd in range(2):
            # 深度步长为 1。每次加载一张输入平面和一片核权重
            depth = od + kd
            cbd.mem_copy(fmap, x[depth * 288:(depth + 1) * 288])
            cbd.mem_copy(w_l1, weight[kd * 32:(kd + 1) * 32, None])
            cbd.mem_copy(b, w_l1)
            cbd.load3d(
                a, fmap,
                feature=cbd.Load3DFeatureMap(
                    height=2, width=9, channels=16, pad_top=1, pad_bottom=1
                ),
                window=cbd.Load3DWindow(m_extent=16, k_extent=96),
                filter=(3, 2),
            )
            # 第一片初始化 L0C，第二片累加到同一块。
            cbd.matmul(c, a, b, init=(kd == 0))
        cbd.mem_copy(y[od * 16:(od + 1) * 16, None], c)


@cbd.host
def run(x, weight, y):
    conv3d[1](x, weight, y)


def main():
    # x: (1, 16, 4, 2, 9)，依次为批次、输入通道、深度、高、宽
    x = ((torch.arange(1152).reshape(1, 16, 4, 2, 9) % 13 - 6) / 8).half()
    # w: (32, 16, 2, 3, 2)，依次为输出通道、输入通道、核深度、核高、核宽
    w = ((torch.arange(6144).reshape(32, 16, 2, 3, 2) % 7 - 3) / 8).half()
    # planes: (1152,)，由 (1, 4, 2, 9, 16) 按批次、深度、高、宽、输入通道顺序展平；每 2 × 9 × 16 = 288 个连续元素对应一个深度平面
    planes = x.permute(0, 2, 3, 4, 1).contiguous().view(-1)
    # weights: (64, 96)，行由核深度和输出通道合并（2 × 32），列由核高、核宽和输入通道合并（3 × 2 × 16）
    weights = w.permute(2, 0, 3, 4, 1).contiguous().view(64, 96)
    out = torch.empty((48, 32), dtype=torch.float32, device="npu")
    run(planes.npu(), weights.npu(), out)
    torch.npu.synchronize()
    y = out.cpu().reshape(1, 3, 2, 8, 32).permute(0, 4, 1, 2, 3)
    expected = torch.nn.functional.conv3d(x.float(), w.float(), padding=(0, 1, 0))
    torch.testing.assert_close(y, expected, rtol=0, atol=0)
    print("conv3d example passed")


if __name__ == "__main__":
    main()
```

预期输出形状为 `(1, 32, 3, 2, 8)`。逐元素校验通过后打印`conv3d example passed`。
