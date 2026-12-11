# dump_reg

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

在SIMD VF中打印矢量寄存器的元素，用于检查加载或计算后的中间值。打印后可继续使用该寄存器。

## 函数原型

```python
dump_reg(
    register: RawVReg,
    *,
    desc: int | ScalarValue | None = None,
    dump_size: int | ScalarValue | None = None,
    dtype: DType | None = None,
) -> None
```

除`register`外，参数均须以关键字传入。

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `register` | 输入 | 必选，SIMD VF中的数据寄存器（`RawVReg`），不支持mask或谓词寄存器。 |
| `desc` | 输入 | 可选，记录编号，取值为0～2³²−1的整数常量或运行时整数。默认`None`，按当前Kernel中转储调用点的顺序编号；同一调用点在循环中复用编号。 |
| `dump_size` | 输入 | 可选，打印的元素数，取值为0～2³²−1的整数常量或运行时整数。默认`None`，打印整个256字节寄存器；请求超过容量时按容量截断。传0时可能没有完整记录。 |
| `dtype` | 输入 | 可选，显示数据的类型。默认`None`，使用寄存器元素类型；指定时按该类型解释原始位模式。例如用`dtypes.uint32`查看FP32寄存器可获得对应的无符号整数。支持类型及单次容量见下表。 |

| 显示类型（`cannbotdsl.dtypes`） | 一个寄存器最多打印的元素数 |
| --- | ---: |
| `fp4x2_e2m1`、`fp4x2_e1m2` | 512 |
| `int8`、`uint8`、`bool`、`float8_e4m3fn`、`float8_e5m2`、`float8_e8m0`、`hifloat8` | 256 |
| `int16`、`uint16`、`float16`、`bfloat16` | 128 |
| `int32`、`uint32`、`float32` | 64 |
| `int64`、`uint64` | 32 |

FP4按逻辑元素计数，每字节包含2个元素。`dump_size`按寄存器容量截断后须为偶数。

## 返回值说明

无返回值。

## 约束说明

- 仅可在`vf(mode="simd")`中调用。
- `desc`或`dump_size`超出uint32范围时，常量在编译时报错，运行时值跳过本次打印。
- SIMD VF中的打印共用2KiB调试缓冲区。缓冲区耗尽时可能丢失记录。
- 含VF转储的Kernel预留8KiB UB，同时使用SIMD VF格式化打印时合计预留10KiB。手工分配UB地址时须避开预留区。

## 调用示例

下面在SIMD VF中将64个FP32元素从UB加载到矢量寄存器，用编号1打印前4个元素。

```python
import torch
import torch_npu
import cannbotdsl as cbd


@cbd.kernel
def inspect_data(src, dst):
    buf = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.float32, cbd.make_layout((64,)))
    cbd.mem_copy(buf, src)
    with cbd.vf(mode="simd"):
        values = cbd.reg.vload(buf, 0)
        # 查看本次加载到寄存器的前4个元素。
        cbd.dump_reg(values, desc=1, dump_size=4)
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

在运行脚本的终端查看CANN设备调试输出。编号1的寄存器记录应包含以下4个FP32元素（仅列出数值）。

```text
0  1  2  3
```

设备日志异步输出。
