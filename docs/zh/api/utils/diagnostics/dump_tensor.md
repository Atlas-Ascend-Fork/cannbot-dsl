# dump_tensor

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

打印L1、BIAS（BiasTable Buffer）或Fixpipe Buffer（FBUF、FBUF_ACT）中的Tensor时，HDK版本须为`25.7.RC1.6`或更高版本。

## 功能说明

打印Tensor视图中一段连续物理存储的元素，用于核对设备上的数据。可以指定起始偏移、元素数量和记录编号。

### 存储位置与执行域

在Kernel标量代码或SIMD VF中调用，也可在继承相应执行域的`@jit`函数中调用。SIMT不支持此接口。

| Tensor位置 | Kernel标量代码 | SIMD VF |
| --- | --- | --- |
| GM | 当前Kernel对应的核 | 不支持 |
| UB | AIV | 支持，进入VF前选好视图 |
| L1、L0C、BIAS、FBUF、FBUF_ACT | AIC | 不支持 |

FBUF和FBUF_ACT在输出中均标记为FIXBUF。

## 函数原型

```python
dump_tensor(
    tensor: Tensor,
    *,
    desc: int | ScalarValue | None = None,
    dump_size: int | ScalarValue | None = None,
    offset: int | ScalarValue = 0,
    shape: tuple[int, ...] | list[int] | None = None,
    dtype: DType | None = None,
) -> None
```

除`tensor`外，参数均须以关键字传入。

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `tensor` | 输入 | 必选，传入当前执行域支持的Tensor视图，见[存储位置与执行域](#存储位置与执行域)。使用`RingBuffer`时，传入当前缓冲区对应的Tensor视图。 |
| `desc` | 输入 | 可选，记录编号，取值为0～2³²−1的整数常量或运行时整数。默认`None`，按当前Kernel中转储调用点的顺序编号；同一调用点在循环中复用编号。 |
| `dump_size` | 输入 | 可选，以元素为单位，支持非负整数常量或运行时整数。元素数及其总字节数均须在uint32范围内。默认`None`，打印从`offset`到视图末尾的数据，最多1KiB。动态视图或动态偏移必须显式指定数量。传0时可能没有完整记录。 |
| `offset` | 输入 | 可选，相对当前视图起点的元素偏移。取非负整数常量或运行时整数，默认`0`；不接受布尔值或浮点数。 |
| `shape` | 输入 | 可选，编译期元组或列表，最多8维，各维为正uint32整数。默认`None`。仅指定显示维度，读取范围仍由`offset`和`dump_size`决定。SIMD VF中不能指定非空形状。 |
| `dtype` | 输入 | 可选，显示类型，默认`None`，使用Tensor元素类型。支持8/16/32/64位有符号和无符号整数、`float16`、`bfloat16`、`float32`、`bool`（1字节）、`float8_e4m3fn`、`float8_e5m2`、`float8_e8m0`、`hifloat8`、`fp4x2_e2m1`和`fp4x2_e1m2`。指定的显示类型须与源元素位宽相同。打印FP4数据时，`offset`和`dump_size`均以逻辑元素为单位，且须为偶数。 |

## 返回值说明

无返回值。

## 约束说明

- 须保证从`offset`开始的物理区间有效，动态范围由调用者检查。`desc`和`dump_size`的取值均须在uint32范围内（0～2³²−1）。
- 标量代码中的UB和L1源地址按32字节对齐，L0C源地址按1024字节对齐。底层按块读取时，尾部也须有足够的有效空间。
- 元素按物理存储顺序输出。查看NZ、ZN或多块L0C数据时，应按对应布局解释，不能直接按逻辑矩阵的行序读取。
- 在SIMD VF中采集UB Tensor时，待采集的数据超过1952字节应分段采集，每段最多1952字节（488个FP32元素或976个FP16元素）。
- 每核按30KB的日志预算控制采集总量，记录头和对齐填充也占用空间。
- VF转储共用2KiB调试缓冲区。含VF转储的Kernel预留8KiB UB，同时使用SIMD VF格式化打印时合计预留10KiB。手工分配UB地址时须避开预留区。

## 调用示例

下面把64个FP32元素从GM复制到UB，使用编号1打印UB中的前4个元素，并校验写回结果。

```python
import torch
import torch_npu
import cannbotdsl as cbd


@cbd.kernel
def inspect_data(src, dst):
    buf = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.float32, cbd.make_layout((64,)))
    cbd.mem_copy(buf, src)
    # 查看搬入UB后的前4个元素。
    cbd.dump_tensor(buf, desc=1, dump_size=4)
    cbd.mem_copy(dst, buf)


@cbd.host
def run(src, dst):
    inspect_data[1](src, dst)


def main():
    src = torch.arange(64, dtype=torch.float32, device="npu")
    dst = torch.empty_like(src)
    run(src, dst)
    torch.npu.synchronize()
    torch.testing.assert_close(dst.cpu(), src.cpu(), rtol=0, atol=0)


if __name__ == "__main__":
    main()
```

### 预期输出

在运行脚本的终端查看CANN设备调试输出。编号1的UB记录应包含以下4个FP32元素（仅列出数值）。

```text
0  1  2  3
```

设备日志异步输出。
