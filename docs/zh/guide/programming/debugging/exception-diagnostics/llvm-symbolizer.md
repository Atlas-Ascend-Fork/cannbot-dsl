# 使用llvm-symbolizer定位设备指令对应的Python源码

算子正常编译后，如何判断一条加载指令来自哪次Tensor读取？同一辅助函数被调用两次，怎样区分两处调用？只要有**同一次构建的设备二进制和设备指令地址**，就可以用`llvm-symbolizer`查询编译器记录的源码位置，无需触发设备异常。

| 手头的信息 | 下一步 |
| --- | --- |
| 算子已编译，想检查生成的指令 | [获取设备二进制](#获取设备二进制)，再[从反汇编查找指令地址](#从反汇编查找指令地址)。 |
| 多次调用同一辅助函数 | [区分同一辅助函数的两次调用](#区分同一辅助函数的两次调用)，沿内联调用链向外查找。 |
| 性能分析结果包含热点指令地址 | [定位热点指令对应的源码](#定位热点指令对应的源码)，先[核对热点指令地址](#核对热点指令地址)。 |
| AIC/AIV异常报告包含`PC offset` | 直接[从异常Dump目录获取设备二进制](#从异常dump目录获取)，使用原始产物解析。 |

> [!NOTE]llvm-symbolizer简介
> llvm-symbolizer为开源软件，集成于CANN环境中，用户在加载CANN环境后可以直接使用。获取版本等基础信息可使用如下命令：
>
> - 查询llvm-symbolizer在CANN中的实际路径：`which llvm-symbolizer`
> - 查询llvm-symbolizer版本：`llvm-symbolizer --version`
> - 查询llvm-symbolizer可用参数：`llvm-symbolizer --help`

## 获取设备二进制

设备二进制有两种来源。发生AIC/AIV异常时，使用异常现场落盘的`*_host.o`。分析自己编译的算子时，先[编译并获取设备文件](#从自己的编译产物中查找)。选择其中一种，将文件路径赋给`obj`。指令地址必须与文件来自同一次构建，重新编译后需要重新获取地址。

### 从异常Dump目录获取

参见[异常Tensor落盘中的“查找并核对落盘产物”](./exception-dump.md#查找并核对落盘产物)，找到本次异常对应的`*_host.o`，将其完整路径赋给`obj`。

### 从自己的编译产物中查找

使用`cb.compile`编译算子时，先开启[CANNBOTDSL_DEBUG_INFO](../../../appendix/env_vars/CANNBOTDSL_DEBUG_INFO.md)，保存编译结果，再从中提取设备代码。完成后，当前目录下的`device.o`就可以直接交给`llvm-symbolizer`。如果已有同一次构建的独立设备ELF，直接设置`obj`为该文件路径，继续[获取指令地址](#获取指令地址)。

**1. 编译并保存算子**

将以下代码保存为`compile_kernel.py`。示例中Kernel两次调用`middle`，便于后续通过内联调用链区分调用位置。

```python
import cannbotdsl as cb


@cb.jit
def leaf(x: cb.Tensor):
    return x[0] + 13.0


@cb.jit
def middle(x: cb.Tensor):
    return leaf(x)


@cb.kernel
def python_entry_kernel(x: cb.Tensor, y: cb.Tensor):
    y[0] = middle(x)
    x[0] = middle(y)


@cb.host
def host_entry(x: cb.Tensor, y: cb.Tensor):
    python_entry_kernel[1](x, y)


spec = cb.TensorSpec((1,), cb.dtypes.float32)
program = cb.compile(host_entry, spec, spec)
try:
    program.save("provider.so")
finally:
    program.close()
```

在已加载CANN环境的Linux终端中执行以下命令。编译自己的算子时，将示例中的Host入口和输入规格替换为实际值。

```bash
export CANNBOTDSL_DEBUG_INFO=1
python compile_kernel.py
```

**2. 生成可直接解析的设备文件**

`program.save`将设备代码保存在`provider.so`的`.aicore_binary`节中。调试开关只控制调试信息，编译完成后不会自动生成独立的`device.o`。在同一目录使用GNU `objcopy`提取该节。

```bash
obj="./device.o"
objcopy --dump-section ".aicore_binary=$obj" ./provider.so /dev/null
```

如果构建脚本保留了同次编译的Host目标文件（例如`dbg-1.so.o`），也可将命令中的`./provider.so`替换为该文件。无需查找编译过程中的临时文件`kernel.o`。

## 获取指令地址

选择与手头信息对应的方法，将设备ELF中的指令地址赋给`pc`。

### 从异常报告读取地址

在[异常报告](../aic-error-debug.md#从报告定位异常代码)中找到对应Kernel的`PC offset`。使用JSON报告时，取`kernels`中对应条目的`pc_offset`。例如，报告显示`PC offset 0x190`时，执行`pc=0x190`，即可[根据指令地址解析源码](#根据指令地址解析源码)。

### 从反汇编查找指令地址

使用CANN提供的`llvm-objdump`反汇编设备代码，找到目标Kernel的符号，再查看该符号下的指令。

```bash
llvm-objdump -d "$obj" > device.asm
less device.asm
```

在`less`中输入`/python_entry_kernel`并按回车键定位示例Kernel，按`q`退出。以下是上文`compile_kernel.py`的反汇编节选。两条指令分别执行加载和浮点加法。

```text
0000000000000000 <cannbot_dsl_kernel_python_entry_kernel_0_d6c58006>:
      f8:  1c824000  LD_IO.b32  X1, [X4], #0, #0
     100:  00841101  ADD.f32    X2, X1, X2
```

取冒号左侧的十六进制地址，加上`0x`前缀，得到`0xf8`和`0x100`。右侧的`1c824000`和`00841101`是指令编码。使用自己的产物时，请替换为实际地址。

例如，查询本次构建的加载指令时，执行`pc=0xf8`。

### 核对热点指令地址

如果性能工具已经给出了热点指令地址，可以用同一次采集对应的设备ELF查询源码。先确认性能工具给出的地址类型。

| 性能数据 | 如何处理 |
| --- | --- |
| 设备ELF中的指令地址 | 在反汇编中核对所属Kernel及指令后，直接传给`llvm-symbolizer`。 |
| 相对Kernel入口的字节偏移 | 确认偏移以该入口为基准，再将反汇编中的入口地址与偏移相加。例如入口为`0x200`，偏移为`0x18`，查询地址为`0x218`。 |
| 运行时绝对PC | 需要结合本次加载的地址映射换算到设备ELF。无法核对映射时，不能直接使用该PC。 |
| 只有Kernel总耗时或流水利用率 | 只能确定待分析的Kernel或流水类型，无法据此确定热点指令。 |

## 根据指令地址解析源码

在同一终端中，将前两步得到的设备文件路径`obj`和指令地址`pc`传给`llvm-symbolizer`。

```bash
llvm-symbolizer --obj="$obj" --functions=short --inlines "$pc"
```

### 查看单条指令对应的源码行

以矩阵乘法Kernel的`0x190`为例，以下输出使用基础设备行表，省略了部分路径。

```text
cannbot_dsl_kernel_cube_matmul_0_4051ae5f
examples/device_export/kernels.py:44:5
```

打开构建时使用的`kernels.py`，第44行为矩阵乘法调用。

```python
cb.matmul(c_l0.next_write(), a_l0.next_read(), b_l0.next_read(), init=True)
```

### 区分同一辅助函数的两次调用

反汇编示例中的两条指令来自同一个Kernel。`middle`调用`leaf`，Kernel连续两次调用`middle`。单看`leaf`中的`x[0]`，无法判断读取的是Kernel的哪个参数。

沿用反汇编时的`$obj`，查询两条指令。两个地址仅适用于这次构建。

```bash
llvm-symbolizer --obj="$obj" --functions=short --inlines 0xf8 0x100
```

输出按输入地址顺序分组，每组从最内层函数向外列出调用位置。以下省略了目录、函数名前缀和生成符号的随机后缀。

```text
leaf
compile_kernel.py:6:12
middle
compile_kernel.py:11:12
python_entry_kernel
compile_kernel.py:16:12
cannbot_dsl_kernel_python_entry_kernel_0
kernel.asc:405:17

leaf
compile_kernel.py:6:12
middle
compile_kernel.py:11:12
python_entry_kernel
compile_kernel.py:17:12
cannbot_dsl_kernel_python_entry_kernel_0
kernel.asc:413:20
```

两组的前两帧完全相同。继续向外找到第一个不同的Python位置，即可区分调用点。

| PC偏移量 | Kernel调用位置 | 对应的操作 |
| --- | --- | --- |
| `0xf8` | 第16行`middle(x)` | 加载指令对应传入`x`的这次调用。 |
| `0x100` | 第17行`middle(y)` | 浮点加法对应传入`y`的这次调用。 |

最后一帧给出实际编译输入中的原生位置。内联调用链描述编译时的CANNBot-DSL调用关系，不包含Host提交时的Python运行栈。

### 定位热点指令对应的源码

假设采样结果指向反汇编示例中的`0xf8`，可以结合上面的第一组解析结果判断热点来自哪次调用。

从输出的`leaf`向外查到第16行的`middle(x)`，可以优先检查该处对`x`的读取是否在循环中重复执行。再结合访存统计和修改前后的耗时验证判断。`llvm-symbolizer`只查询地址对应的源码位置，不采集耗时。上例地址来自反汇编，仅用于演示查询方法。
