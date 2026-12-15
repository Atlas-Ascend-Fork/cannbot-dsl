# CANNBOTDSL_DUMP_ASCENDC

## 功能描述

编译算子时保存生成的源码。归档的文件取决于核函数类型和编译方式。

- **类型：** 布尔开关（通过字符串解析）。
- **默认行为：** 关闭源码归档。

## 取值说明

| 设置值 | 实际行为 |
| --- | --- |
| 未设置（默认）、`0` | 关闭。 |
| `1` | 开启。 |

## 不同编译场景的归档文件

下表中的路径均相对于[`CANNBOTDSL_DUMP_DIR`](./CANNBOTDSL_DUMP_DIR.md)指定的目录，默认为当前工作目录下的`.dump`。

| 编译场景 | 归档文件与位置 |
| --- | --- |
| 在线编译AI Core算子，或使用`cbd.compile()`、`cbd.aot.build()`编译 | Ascend C源码保存在`asc/<算子>/<变体>/kernel.asc`。即使入口使用`@cbd.host`，也不会单独生成`host.cpp`。 |
| 使用[opkit.build](../../../api/utils/compilation/opkit/aclnn-build.md)从DSL源码构建算子，分别生成Host和设备端源码 | 在`asc/<算子>/<变体>/`下，`kernel.asc`保存设备端代码，`host.cpp`保存Host侧参数处理和核函数下发代码。 |
| 使用[compile_aicpu_kernel](../../../api/aicpu/compile.md)编译`@cbd.aicpu.aicpu_kernel`声明的AI CPU核函数 | C++源码保存在根目录的`<符号名>.aicpu.cpp`，例如`copy_values.aicpu.cpp`。仅调用`run_host()`验证结果时不会生成该文件。 |

每个`kernel.asc`所在目录还包含`metadata.json`，记录该变体的输入规格。根目录下的`<入口函数名>.asc`保存该入口最近一次生成的Ascend C源码。

使用OpKit时，`mode="kernel"`只发布设备端产物，编译过程中生成的`host.cpp`仍会归档。`mode="prepare"`只生成中间表示，不生成上述源码。

## 配置示例

在构建算子包或在线编译前开启源码归档。

```bash
export CANNBOTDSL_DUMP_ASCENDC=1
export CANNBOTDSL_DUMP_DIR="$PWD/operator-dump"
python your_compile_or_jit_script.py
```

## 使用约束

- 加载已有二进制不会补充生成源码，需要完整源码时，应在构建阶段开启后重新编译。
- 归档本次生成的源码后，若已有匹配的二进制缓存，可跳过毕昇编译和链接。
- 根目录的 `<入口函数名>.asc` 可能被同名入口或后续变体覆盖，保存多个变体时应使用 `asc/` 归档。

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持
