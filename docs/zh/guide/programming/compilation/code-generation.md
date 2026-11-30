<span id="编译期与设备执行期"></span>
<span id="编译期与设备执行阶段"></span>
<span id="编译流程"></span>
<span id="编译时确定哪些值"></span>
<span id="编译时选择尾块掩码"></span>
<span id="编译期分支选择实现"></span>
<span id="编译期算好所有常量"></span>

# 编译过程

以 AI Core 算子为例，开发者用 Python 编写 Host 入口和核函数。生成新程序时，CANNBot-DSL 将核函数转换为 Ascend C 源码，再由工具链编译为可在 NPU 上执行的二进制。通过导出的源码，可以查看核函数中的数据搬运和计算分别生成了哪些操作。

<span id="code-generation-s0"></span>
<span id="从dsl函数到设备程序"></span>
<span id="code-generation-s1"></span>
<span id="两个世界"></span>
<span id="code-generation-s2"></span>
<span id="code-generation-s5"></span>
<span id="code-generation-s8"></span>
<span id="常见问题"></span>
<span id="code-generation-s9"></span>
<span id="下一步"></span>

## 从DSL程序到设备程序

<figure class="guide-diagram guide-diagram--asc">

![DSL 前端生成中间表示，框架处理布局和依赖后生成源码，工具链编译链接，最终在设备上执行。](../../figures/compilation-stages.svg)

<figcaption>AI Core 核函数的编译与执行</figcaption>
</figure>

1. **生成中间表示（IR）。** DSL 前端根据函数定义和参数规格，将核函数中的循环、数据搬运和计算表示为编译器可以处理的操作。
2. **生成 Ascend C 源码。** 框架根据 Tensor 的布局和存储位置生成搬运代码，将计算操作转换为相应的 Ascend C 接口调用。对于使用 Buffer 或 RingBuffer 管理的缓冲区，框架还会根据支持的读写依赖插入同步操作。
3. **编译与执行。** 毕昇编译器将生成的设备源码编译为二进制。调用已编译程序时，Host 提交计算任务，AI Core 读取本次输入并执行核函数。

<span id="代码生成"></span>
<span id="元编程-用python生成不同的kernel"></span>
<span id="改变编译期配置-选择不同的实现"></span>
<span id="编译结果中的配置与运行时数据"></span>

## 对照DSL与生成代码

以逐元素加法为例。两个输入已经搬入 UB 缓冲区 `src0_ub` 和 `src1_ub`。下面的 SIMD 代码读取两组数据，将对应的 64 个 `float32` 元素相加，再把结果写入 `dst_ub`。

```python
with vf(mode="simd"):
    mask, _ = update_mask(64, elem_bits=32)
    result = vadd(vload(src0_ub), vload(src1_ub), mask=mask)
    vstore(dst_ub, 0, result, mask)
```

生成的 Ascend C 源码中，四次调用对应两次加载、一次加法和一次写回。

```cpp
asc_loadalign(v6, buf0 + 0);
asc_loadalign(v7, buf1 + 0);
asc_add(v8, v6, v7, mask4);
asc_storealign(buf2 + 0, v8, mask4);
```

两组输入分别加载到寄存器 `v6` 和 `v7`。沿着加法结果 `v8` 可以看到，它直接传给了 `asc_storealign`，写回输出缓冲区。要查看 GM 与 UB 之间的搬运以及搬运与计算之间的同步，可以继续查看调用这段矢量代码的核函数。

<span id="查看矢量加法生成的代码"></span>
<span id="查看实际生成的程序"></span>

## 查看生成的 Ascend C 源码

编译[快速入门中的矢量加法](../../getting-started/add-simd.md#完整代码)时，开启源码导出即可查看上述代码。

```bash
export CANNBOTDSL_DUMP_ASCENDC=1
export CANNBOTDSL_DUMP_DIR="$PWD/add-dump"
python add_simd.py
find "$CANNBOTDSL_DUMP_DIR/asc" -name kernel.asc
```

打开对应输入规格的 `kernel.asc`，搜索 `asc_add` 即可定位加法及其前后的加载、写回操作。各输入规格的源码和编译信息如何保存，见[编译诊断与设备异常定位](../debugging/ascendc-dump.md)。
