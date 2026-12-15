# Ascend C源码归档

编译DSL算子时，可以将生成的Ascend C源码保存为`kernel.asc`，用于查看设备上的加载、计算和写回指令。

## 使用方法

归档默认关闭。将[矢量加法示例](../../getting-started/add-simd.md#完整代码)保存为`add_simd.py`，在已配置CANNBot-DSL和CANN的终端执行：

```bash
export CANNBOTDSL_DUMP_ASCENDC=1
export CANNBOTDSL_DUMP_DIR="$PWD/add-dump"
python add_simd.py
find "$CANNBOTDSL_DUMP_DIR/asc" -name kernel.asc
```

未设置`CANNBOTDSL_DUMP_DIR`时，示例的`kernel.asc`保存在当前目录的`.dump/asc/`下。使用[离线编译](../compilation/aot-packaging.md)时，在构建算子包前开启归档，并在构建环境中查找源码。

使用OpKit分离生成Host和设备端源码时，在`kernel.asc`同目录查看`host.cpp`。单独编译AI CPU核函数时，在归档根目录查看`<符号名>.aicpu.cpp`。具体生成条件见[不同编译场景的归档文件](../../appendix/env_vars/CANNBOTDSL_DUMP_ASCENDC.md#不同编译场景的归档文件)。

## 按输入规格查找源码

在`asc/`下先按模块名和函数名找到入口，再按输入的shape和dtype选择子目录，打开其中的`kernel.asc`。例如，要查看`RmsNorm.run`处理`[1024, 4096]`的FP16输入时的源码，选择图中以`gm_x-1024x4096-fp16`开头的目录。

![RmsNorm.run按输入gm_x的shape和dtype归档的四份源码](../../figures/asc-rmsnorm-variants.svg)

若有多个目录匹配，在各自的`metadata.json`中核对完整参数（`contract.parameters`）和目标设备（`target`）。动态shape按编译时的规格查找。

## 从DSL表达式找到生成指令

<a id="查看源码"></a>

在矢量加法示例的`kernel.asc`中搜索`asc_add(`，即可看到`vload`、`vadd`和`vstore`对应的加载、加法和写回指令。局部变量名可能随编译结果变化。

```cpp
asc_loadalign(v6, buf0 + 0);
asc_loadalign(v7, buf1 + 0);
asc_add(v8, v6, v7, mask4);
asc_storealign(buf2 + 0, v8, mask4);
```

## 找不到对应源码时

确认导出目录可写，并在实际编译进程中开启归档。如果直接加载已有二进制或调用已创建的程序，请在构建环境重新发起编译以归档源码。只切换源码归档开关时，写出源码后可以复用匹配的二进制缓存，跳过毕昇编译和链接。若设置了`CANNBOTDSL_REUSE_ASCENDC`，请关闭源码复用后再编译。
