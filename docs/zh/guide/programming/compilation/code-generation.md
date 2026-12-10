# 编译过程

以AI Core算子为例，开发者用Python编写Host入口和核函数。生成新程序时，CANNBot-DSL将核函数转换为Ascend C源码，再由工具链编译为可在NPU上执行的二进制。通过导出的源码，可以查看核函数中的数据搬运和计算分别生成了哪些操作。

## 从DSL程序到设备程序

下图展示从DSL源码生成设备程序，再将任务提交给AI Core的过程。

![DSL前端生成中间表示，框架处理布局和依赖后生成源码，工具链编译链接，最终在设备上执行。](../../figures/compilation-stages.svg)

1. **生成中间表示（IR）。** DSL前端根据函数定义和参数规格，将核函数中的循环、数据搬运和计算表示为编译器可以处理的操作。
2. **生成Ascend C源码。** 框架根据Tensor的布局和存储位置生成搬运代码，将计算操作转换为相应的Ascend C接口调用。对于使用Buffer或RingBuffer管理的缓冲区，框架还会根据支持的读写依赖插入同步操作。
3. **编译与执行。** 毕昇编译器将生成的设备源码编译为二进制。调用已编译程序时，Host提交计算任务，AI Core读取本次输入并执行核函数。

## 对照DSL与生成代码

以逐元素加法为例。两个输入已经搬入UB缓冲区`src0_ub`和`src1_ub`。下面的SIMD代码读取两组数据，将对应的64个`float32`元素相加，再把结果写入`dst_ub`。

```python
with cbd.vf(mode="simd"):
    mask, _ = cbd.reg.update_mask(64, elem_bits=32)
    result = cbd.reg.vadd(cbd.reg.vload(src0_ub), cbd.reg.vload(src1_ub), mask=mask)
    cbd.reg.vstore(dst_ub, 0, result, mask)
```

生成的Ascend C源码中，四次调用对应两次加载、一次加法和一次写回。

```cpp
asc_loadalign(v6, buf0 + 0);
asc_loadalign(v7, buf1 + 0);
asc_add(v8, v6, v7, mask4);
asc_storealign(buf2 + 0, v8, mask4);
```

两组输入分别加载到寄存器`v6`和`v7`。沿着加法结果`v8`可以看到，它直接传给了`asc_storealign`，写回输出缓冲区。要查看GM与UB之间的搬运以及搬运与计算之间的同步，可以继续查看调用这段矢量代码的核函数。

## 查看生成的Ascend C源码

编译[快速入门中的矢量加法](../../getting-started/add-simd.md#完整代码)时，开启源码导出即可查看上述代码。

配置说明见[CANNBOTDSL_DUMP_ASCENDC](../../appendix/env_vars/CANNBOTDSL_DUMP_ASCENDC.md)。

目录配置见[CANNBOTDSL_DUMP_DIR](../../appendix/env_vars/CANNBOTDSL_DUMP_DIR.md)。

```bash
export CANNBOTDSL_DUMP_ASCENDC=1
export CANNBOTDSL_DUMP_DIR="$PWD/add-dump"
python add_simd.py
find "$CANNBOTDSL_DUMP_DIR/asc" -name kernel.asc
```

打开对应输入规格的`kernel.asc`，搜索`asc_add`即可定位加法及其前后的加载、写回操作。各输入规格的源码和编译信息如何保存，见[Ascend C源码归档](../debugging/ascendc-dump.md)。
