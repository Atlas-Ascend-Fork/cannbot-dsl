# print

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

在Host或Kernel中调用`cannbotdsl.print`，按指定格式打印标量、字符串或地址。在Kernel中也可以直接传入Tensor或标量，保存该值的采集记录。

## 函数原型

Host和Kernel格式化打印：

```python
print(fmt: str, /, *args, end: str | None = "\n") -> None
```

Kernel数值采集：

```python
print(value: Tensor | ScalarValue, /, *, label: str | None = None, mode: str = "ring") -> None
```

## 参数说明

### 格式化打印（Host和Kernel） {#按执行场景选择调用方式}

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `fmt` | 输入 | 必选，按位置传入编译期字符串，不含空字符（`\0`）。两侧均支持`%%`输出百分号。<br>**Host**<br>整数用`%d/%i/%u/%o/%x/%X`，可加`hh/h/l/ll/j/z/t`。浮点数用`%f/%e/%g/%a`及其大写形式，可加`l/L`。字符、字符串和地址分别用`%c/%s/%p`。支持标志（`-`、`+`、空格、`#`、`0`）、宽度和精度，例如`%08d`、`%.2f`、`%*.*f`。<br>**Kernel**<br>支持`%d/%i/%u/%x/%X`、`%f/%F`、`%s`和`%p`。仅整数可加`l/ll`，格式符不带标志、宽度或精度。 |
| `args` | 输入 | 按格式符顺序传值。纯文本和`%%`无需参数。两侧均支持8/16/32/64位整数，十进制格式须匹配符号。64位整数按位宽使用长度修饰符，例如`%lld`或`%llu`。`index`可用`%ld`。<br>**Host**<br>浮点数支持FP32、FP64，`HostLongDouble`使用带`L`的浮点格式（如`%Lf`）。`%c`接受字符码或单字符常量，`%s`接受字符串常量或`HostString`，`%p`接受类型化指针、`HostPointer`或`HostString`。动态宽度或精度中的每个`*`额外占用一个有符号整数参数（最多32位）。<br>**Kernel**<br>浮点数支持FP16、BF16、FP32。`%p`接受类型化指针。`%s`接受字符串常量或以零字符结尾的8位字符指针，普通Kernel和SIMT使用GM地址，SIMD VF使用UB地址。 |
| `end` | 输入 | 可选关键字参数，取不含空字符的编译期字符串或`None`。默认值`"\n"`和`None`均追加换行，`""`表示不追加内容。 |

### 数值采集（仅Kernel）

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `value` | 输入 | 必选，按位置传入。标量支持bool、8/16/32/64位整数及FP16、BF16、FP32。Tensor支持UB、L1 Buffer和L0C Buffer，每条记录最多采集1024字节。 |
| `label` | 输入 | 可选关键字参数，取编译期字符串或`None`，默认为`None`。传入非空字符串可指定标签，省略、传`None`或空字符串时自动命名。 |
| `mode` | 输入 | 可选关键字参数，仅支持`"ring"`（默认，保留最近64条）和`"stop"`（保留最早64条）。每个打印点在每个block/subblock上独立计数。 |

## 返回值说明

无返回值。

## 约束说明

- Host打印程序的入口参数至少包含一个Tensor、TensorList或StructRef。
- Kernel格式化打印是异步的，收集日志前需同步设备。各核和各线程的打印顺序可能不同。
- SIMD VF的单条打印记录须能放入共享的2KiB调试缓冲区。打印量较大时可限制参与打印的线程。
- Kernel数值采集会触发Host回读与同步，包含此类采集的程序不支持`save()`。仅使用格式化打印的程序可以保存和加载。

> [!NOTE]打印告警与编译失败排查
> 在`@host`、`@kernel`或它们调用的`@jit`函数中，如果`UserWarning`提示使用了Python内置的`print`，按告警中的文件名和行号找到调用，改用`cannbotdsl.print`打印运行时数据。
>
> 如果编译失败，先查看编译日志中的首条错误。若编译因上述告警中止，检查是否将告警设为了错误。若错误指向格式化打印，按[参数说明](#参数说明)核对Host或Kernel支持的格式符、参数个数和类型。

## 调用示例

下面将8个整数从输入Tensor复制到输出Tensor，在同一次调用中分别查看输入地址、第一个元素和UB中全部8个元素的值。

```python
import torch
import torch_npu
import cannbotdsl as cbd


@cbd.kernel
def copy_values(src, dst):
    # Kernel格式化打印：%d显示输入Tensor的第一个整数。
    cbd.print("kernel value=%d", src[0])

    # Kernel数值采集：将8个元素搬入UB，按标签采集整个Tensor。
    ub = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.int32, cbd.make_layout((8,)))
    cbd.mem_copy(ub, src)
    cbd.print(ub, label="input_ub")
    cbd.mem_copy(dst, ub)


@cbd.host
def run(src, dst):
    # Host格式化打印：%p显示输入Tensor第一个元素的设备地址。
    cbd.print("host src=%p", src.ptr(0))
    copy_values[1](src, dst)


def main():
    src = torch.arange(7, 15, dtype=torch.int32, device="npu")
    dst = torch.zeros_like(src)
    spec = cbd.TensorSpec((8,), cbd.dtypes.int32)
    program = cbd.compile(run, spec, spec)
    try:
        program(src, dst)
        torch.npu.synchronize()
        assert dst.cpu().tolist() == list(range(7, 15))
    finally:
        program.close()


if __name__ == "__main__":
    main()
```

### 预期输出

**Host打印输入地址**。在运行脚本的终端查看Host标准输出。下面的设备地址为示例，实际值随运行变化。

```text
host src=0x124000000000
```

**Kernel打印标量**。终端的CANN设备打印输出显示输入Tensor的第一个元素。行首可能带有核类型和block编号。

```text
kernel value=7
```

**Kernel采集Tensor**。采集完成后，终端的Host标准输出先显示标签`input_ub`、存储位置`UB`、类型`i32`和形状`(8,)`等信息，下一行显示全部8个元素。

```text
[cannbotdsl.core.diag.debug] printer 0 "input_ub" UB i32 shape=(8,) layout=identity/nd counter=1 total=1 block=0 subblock=0 @ /path/to/print_demo.py:14
tensor([ 7,  8,  9, 10, 11, 12, 13, 14], dtype=torch.int32)
```

设备打印是异步的，三种输出的顺序可能变化。
