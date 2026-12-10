# GM→L1 Buffer {#gm→l1}

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

<span id="搬运说明"></span>

将GM中的矩阵或矩阵视图搬入L1 Buffer。源、目标布局决定是按原排布复制，还是在搬入时将行连续或列连续的矩阵转换为分形排布。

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
| `dst` | 输出 | L1 Buffer目标Tensor。ND目标显式声明`data_format="nd"`；使用分形目标时须声明所需的布局。[多目标搬运](#gm-l1-multi-destination)可传非空tuple/list。 |
| `src` | 输入 | GM源Tensor，元素类型与目标一致。源已按NZ存放时须声明实际物理布局。[多源搬运](#gm-l1-multi-source)使用来自同一GM分配的多个ND视图。 |
| `options` | 输入 | 可选，默认值为`None`。`l2_cache_ctl`可取0、1、2、4，默认0。普通ND搬运可使用`pad_val`指定对齐填充值；格式转换由布局决定，不能与常量`pad_val`组合。`pre_allocation`在本页所列Ascend 950系列上使用默认值`False`。配置对象由[copy_options](../../basic/copy-options.md#参数说明)创建。 |

### 单源单目标搬运

#### 按原排布搬运 {#高维切分数据搬运}

- **ND→ND**。GM源和L1 Buffer目标均采用ND排布。L1 Buffer默认采用NZ，因此创建ND目标时须显式指定`data_format="nd"`。
- **NZ→NZ**。GM源数据须已按NZ存放，源Tensor须声明实际的格式和物理布局。L1 Buffer目标采用与源匹配的NZ物理排布。

两种情况均按已有排布复制。高维切分搬运按规则数据块的个数、有效长度以及源、目标步长执行，规则与[GM→UB](../../vector/gm-to-ub.md)类似。ND→ND支持Compact整体补齐和Normal逐块补齐。

#### ND→NZ

GM源矩阵按行连续存放，搬入L1 Buffer时重排为NZ分形。逻辑坐标对应的元素值保持不变，只有物理存储顺序发生变化。

![ND→NZ与DN→ZN排布示意](../../../../figures/gm_l1_nd2nz.svg)

图中上半部分展示ND→NZ，下半部分展示交换逻辑轴后等价的DN→ZN排布。二维矩阵通常按16行和一个C0宽度组成分形。标准C0对应32字节，所含元素数由数据类型决定。L1 Buffer目标须容纳分形对齐后的物理范围。

#### DN→NZ

GM源矩阵按列连续存放，搬入L1 Buffer时按源矩阵的连续方向读取，并重排为NZ分形。

![DN→NZ与ND→ZN排布示意](../../../../figures/gm_l1_dn2nz.svg)

交换逻辑行、列轴后，DN→NZ也可理解为ND→ZN。目标采用哪一种分形方向，由目标Tensor的布局和逻辑轴顺序决定。框架通过NZ Tensor的`permute(1, 0)`视图表达ZN。输入的逻辑形状为`(M, N)`时，可以先声明逻辑形状为`(N, M)`的NZ L1 Buffer Tensor，再对目标调用`permute(1, 0)`，使视图的逻辑形状与输入一致。`permute`只创建视图，数据排布在搬运时转换。

### 多视图搬运

<a id="gm-l1-multi-source"></a>

#### 多源搬运

`src`传入多个ND GM视图的tuple或list时，按传入顺序沿第0维拼接，写入一个ND或NZ L1 Buffer目标。

- 各源的数据类型和维数须相同，除第0维外其余维度的长度须一致。源、目标的数据类型须相同。
- 各源须来自同一底层GM存储，按传入顺序等间隔访问。实际搬运区间由各源视图的布局和存储位置决定。不支持使用独立分配的多个GM Buffer。
- 目标起点须按32字节对齐。写入多个数据块时，目标各块起点之间的间距也须按32字节对齐。
- 仅支持默认搬运配置或通过`copy_options`指定`l2_cache_ctl`，不能组合填充、分区或原子累加。

<a id="gm-l1-multi-destination"></a>

#### 多目标搬运

`dst`传入多个ND或NZ L1 Buffer视图时，每个目标都接收同一份ND GM源数据。

- 各目标的存储位置、数据类型、逻辑布局和物理布局须一致。源与各目标的数据类型须相同，搬运时不做随路类型转换。
- 源与各目标须采用相同的二维逻辑形状，最后一维连续。
- 各目标须来自同一底层存储，起始地址按传入顺序等间隔排列。不支持使用独立分配的多个Tensor。
- 相邻L1 Buffer目标起点之间的字节距离须为32的整数倍。
- 仅支持默认搬运配置和`l2_cache_ctl`，不能组合填充、分区、原子累加或缩放。

### 支持的数据类型

源和目的Tensor的元素类型须相同。

| 元素类型 | ND→ND | NZ→NZ、ZN→ZN | ND→NZ | DN→NZ |
| --- | :---: | :---: | :---: | :---: |
| `int8`、`uint8`、`int16`、`uint16`、`int32`、`uint32` | 支持 | 支持 | 支持 | 支持 |
| `float16`、`bfloat16`、`float32`、`hifloat8`、`float8_e4m3fn`、`float8_e5m2` | 支持 | 支持 | 支持 | 支持 |
| `fp4x2_e2m1`、`fp4x2_e1m2` | 支持 | 支持 | 支持 | 不支持 |
| `float64` | 支持 | 支持 | 不支持 | 不支持 |
| `float8_e8m0` | 支持 | 不支持 | 不支持 | 不支持 |
| `int4x2` | 支持 | 支持 | 支持 | 不支持 |
| `int64`、`uint64` | 不支持 | 不支持 | 不支持 | 不支持 |

## 返回值说明

返回`None`。搬运结果写入`dst`。

## 约束说明

ND→NZ和DN→NZ搬运时，L1目标须容纳按分形补齐后的全部数据。

## 调用示例

<a id="gm-l1-copy-example"></a>

<a id="gm-l1搬运示例"></a>

<a id="gm-l1-2d-copy-example"></a>

### 按原排布搬运 {#高维切分数据搬运-1}

先在Host将矩阵重排为NZ，再按NZ→NZ搬入L1 Buffer，写回后校验原始排布。

```python
import cannbotdsl as cbd
from cannbotdsl.tensor import make_pointer
import torch
import torch_npu

M = K = 32

@cbd.kernel
def kernel(src_addr: cbd.dtypes.uint64, out):
    src_nz = cbd.make_tensor(make_pointer(cbd.dtypes.float16, src_addr, cbd.MemLoc.GM),
                            cbd.make_layout((M, K)), data_format="nz")
    l1 = cbd.Buffer(cbd.MemLoc.L1, cbd.dtypes.float16,
                   cbd.make_layout((M, K)), data_format="nz")
    ub = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.float16, cbd.make_layout((M, K)))
    cbd.mem_copy(l1, src_nz)
    cbd.mem_copy(ub, l1)
    if cbd.get_subblock_id() == 0:
        cbd.mem_copy(out, ub)

@cbd.host
def launch(src_addr: cbd.dtypes.uint64, out):
    kernel[1](src_addr, out)

def main():
    x = torch.arange(M * K, dtype=torch.float16).reshape(M, K)
    # ND (M1,M0,K1,K0) -> NZ (K1,M1,M0,K0), C0=16 for float16.
    packed = x.reshape(M // 16, 16, K // 16, 16).permute(2, 0, 1, 3).contiguous().flatten()
    src = packed.to("npu:0")
    out = torch.empty((M, K), dtype=torch.float16, device="npu:0")
    launch(src.data_ptr(), out)
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu().flatten(), packed, rtol=0, atol=0)
    restored = out.cpu().reshape(K // 16, M // 16, 16, 16).permute(1, 2, 0, 3).reshape(M, K)
    torch.testing.assert_close(restored, x, rtol=0, atol=0)
    print("NZ GM->L1 copy passed")

if __name__ == "__main__":
    main()
```

预期结果：

```text
NZ GM->L1 copy passed
```

NZ原始数据及还原后的矩阵均校验通过。

将形状为`(16, 16)`的FP16矩阵从GM搬入L1 Buffer。L1 Buffer目标显式声明为ND。随后经UB写回GM，在Host侧逐元素校验结果。

```python
import cannbotdsl as cbd
import torch
import torch_npu


SHAPE = (16, 16)


@cbd.kernel
def copy_nd_kernel(src, out):
    l1 = cbd.Buffer(
        cbd.MemLoc.L1, cbd.dtypes.float16, cbd.make_layout(SHAPE), data_format="nd"
    )
    ub = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.float16, cbd.make_layout(SHAPE))

    cbd.mem_copy(l1, src)
    cbd.mem_copy(ub, l1)
    if cbd.get_subblock_id() == 0:
        cbd.mem_copy(out, ub)


@cbd.host
def launch(src, out):
    copy_nd_kernel[1](src, out)


def main():
    expected = torch.arange(16 * 16, dtype=torch.float16).reshape(SHAPE)
    src = expected.to("npu:0")
    out = torch.full_like(src, -1)
    launch(src, out)
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)
    print("ND-to-ND copy passed")


if __name__ == "__main__":
    main()
```

预期结果：

```text
ND-to-ND copy passed
```

<a id="gm-l1-nd2nz-example"></a>

### ND→NZ搬运 {#nd→nz-搬运}

将 `(32, 48)` 的ND GM矩阵搬入NZ L1 Buffer，再写回原始物理数据并校验NZ排布。

```python
import cannbotdsl as cbd
import torch
import torch_npu


@cbd.kernel
def copy_kernel(src, out):
    l1 = cbd.Buffer(cbd.MemLoc.L1, cbd.dtypes.float16,
                   cbd.make_layout((32, 48)), data_format="nz")
    ub = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.float16, cbd.make_layout((32, 48)))
    cbd.mem_copy(l1, src)
    # L1 -> UB copies physical bytes for host-side layout verification.
    cbd.mem_copy(ub, l1)
    if cbd.get_subblock_id() == 0:
        cbd.mem_copy(out, ub)


@cbd.host
def launch(src, out):
    copy_kernel[1](src, out)


def pack_nz(x):
    m, n = x.shape
    return x.reshape(m // 16, 16, n // 16, 16).permute(2, 0, 1, 3).contiguous().flatten()


def main():
    x = torch.arange(32 * 48, dtype=torch.float16).reshape(32, 48)
    src = x.to("npu:0")
    out = torch.empty((32, 48), dtype=torch.float16, device="npu:0")
    launch(src, out)
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu().flatten(), pack_nz(x), rtol=0, atol=0)
    print("ND->NZ example passed")


if __name__ == "__main__":
    main()
```

预期结果：

```text
ND->NZ example passed
```

物理排布校验通过。

<a id="gm-l1-dn2nz-example"></a>

### DN→NZ搬运 {#dn→nz-搬运}

采用等价的ND→ZN写法：对 `(48, 32)` 的NZ L1 Buffer目标调用`permute(1, 0)`，接收 `(32, 48)` 的ND GM输入，写回后校验物理排布。

```python
import cannbotdsl as cbd
import torch
import torch_npu


@cbd.kernel
def copy_kernel(src, out):
    l1 = cbd.Buffer(cbd.MemLoc.L1, cbd.dtypes.float16,
                   cbd.make_layout((48, 32)), data_format="nz")
    ub = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.float16, cbd.make_layout((48, 32)))
    cbd.mem_copy(l1.permute(1, 0), src)
    # L1 -> UB copies physical bytes for host-side layout verification.
    cbd.mem_copy(ub, l1)
    if cbd.get_subblock_id() == 0:
        cbd.mem_copy(out, ub)


@cbd.host
def launch(src, out):
    copy_kernel[1](src, out)


def pack_nz(x):
    m, n = x.shape
    return x.reshape(m // 16, 16, n // 16, 16).permute(2, 0, 1, 3).contiguous().flatten()


def main():
    x = torch.arange(32 * 48, dtype=torch.float16).reshape(32, 48)
    src = x.to("npu:0")
    out = torch.empty((48, 32), dtype=torch.float16, device="npu:0")
    launch(src, out)
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu().flatten(), pack_nz(x.t().contiguous()), rtol=0, atol=0)
    print("DN->NZ example passed")


if __name__ == "__main__":
    main()
```

预期结果：

```text
DN->NZ example passed
```

物理排布校验通过。

<a id="gm-multi-l1-nz-example"></a>

### 多源搬运（NZ目标） {#多源搬运-nz-目标}

从同一GM Tensor中选取第0～7行和第16～23行，按顺序拼接搬入目标，并写回校验。L1 Buffer目标为NZ，写回后校验原始NZ排布。

```python
import cannbotdsl as cbd
import torch
import torch_npu

@cbd.kernel
def copy_kernel(src, out):
    ub = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.float16, cbd.make_layout((16, 32)))
    l1 = cbd.Buffer(cbd.MemLoc.L1, cbd.dtypes.float16, cbd.make_layout((16, 32)), data_format="nz")
    first = src[0:8, 0:32]
    second = src[16:24, 0:32]
    cbd.mem_copy(l1, (first, second))
    cbd.mem_copy(ub, l1)
    if cbd.get_subblock_id() == 0:
        cbd.mem_copy(out, ub)

@cbd.host
def launch(src, out):
    copy_kernel[1](src, out)

def main():
    x = torch.arange(32 * 32, dtype=torch.float16).reshape(32, 32)
    src = x.to("npu:0")
    out = torch.empty((16, 32), dtype=torch.float16, device="npu:0")
    launch(src, out)
    torch.npu.synchronize()
    reference = torch.cat((x[0:8], x[16:24]), dim=0)
    reference = reference.reshape(1, 16, 2, 16).permute(2, 0, 1, 3).contiguous().reshape(16, 32)
    torch.testing.assert_close(out.cpu(), reference, rtol=0, atol=0)
    print("multi-source GM->l1_nz passed")

if __name__ == "__main__":
    main()
```

预期结果：

```text
multi-source GM->l1_nz passed
```

<a id="gm-multi-dst-l1-nz-example"></a>

### 多目标搬运（NZ目标） {#多目标搬运-nz-目标}

将同一个 `(16, 32)` GM矩阵复制到同一底层存储的两个目标视图，分别写回并校验。NZ目标通过`from_tensor`声明，`offset`以字节为单位；写回结果按原始NZ排布校验。

```python
import cannbotdsl as cbd
import torch
import torch_npu

@cbd.kernel
def copy_kernel(src, out0, out1):
    storage = cbd.Buffer(cbd.MemLoc.L1, cbd.dtypes.float16,
                        cbd.make_layout((32, 32)), data_format="nz")
    layout = cbd.make_layout((16, 32))
    physical = cbd.make_layout((2, 1, 16, 16))
    dst0 = cbd.from_tensor(storage, layout=layout, physical_layout=physical,
                          data_format="nz")
    dst1 = cbd.from_tensor(storage, layout=layout, physical_layout=physical,
                          offset=1024, data_format="nz")
    cbd.mem_copy((dst0, dst1), src)
    ub0 = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.float16, cbd.make_layout((16, 32)))
    ub1 = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.float16, cbd.make_layout((16, 32)))
    cbd.mem_copy(ub0, dst0)
    cbd.mem_copy(ub1, dst1)
    if cbd.get_subblock_id() == 0:
        cbd.mem_copy(out0, ub0)
        cbd.mem_copy(out1, ub1)

@cbd.host
def launch(src, out0, out1):
    copy_kernel[1](src, out0, out1)

def main():
    x = torch.arange(512, dtype=torch.float16).reshape(16, 32)
    src = x.to("npu:0")
    out0 = torch.empty_like(src)
    out1 = torch.empty_like(src)
    launch(src, out0, out1)
    torch.npu.synchronize()
    reference = x
    reference = x.reshape(1, 16, 2, 16).permute(2, 0, 1, 3).contiguous().reshape(16, 32)
    torch.testing.assert_close(out0.cpu(), reference, rtol=0, atol=0)
    torch.testing.assert_close(out1.cpu(), reference, rtol=0, atol=0)
    print("multi-destination GM->l1_nz passed")

if __name__ == "__main__":
    main()
```

预期结果：

```text
multi-destination GM->l1_nz passed
```

两个目标均校验通过。
