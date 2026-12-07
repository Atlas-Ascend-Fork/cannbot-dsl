<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# 硬件流水消融

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

通过[@kernel](../../../api/utils/decorators/kernel.md)的`debug_options`配置，在指定kernel内屏蔽选定流水的数据指令，用于性能分析。循环、分配、标量控制和显式同步继续保留。

消融后的计算结果可能失真。先验证原始算子精度，再对比性能变体；耗时差受流水重叠、争用与编译优化影响，不能直接解释为某条流水的独立耗时。

## 配置方法

`debug_options`接收编译期Python字典，默认值为`None`，同一个字典只能选择以下一种模式。完整函数原型见[@kernel参数说明](../../../api/utils/decorators/kernel.md#参数说明)。

| 配置 | 作用 | 示例 |
| --- | --- | --- |
| `disablepipes` | 屏蔽选定流水的数据指令。 | `{"disablepipes": "mte2,mte3"}` |
| `enablepipes` | 仅保留选定流水的数据指令。 | `{"enablepipes": "mte2"}` |

键名必须是小写`disablepipes`或`enablepipes`，值必须是非空字符串。流水选择项用逗号分隔，名称大小写、首尾空白和重复项会规范化；空字符串、空项、未知键名或无效流水组合会报错。`None`和空字典表示未指定本地配置。配置在装饰器创建时保存，之后修改传入的字典不会改变已声明的kernel。

| 流水选择项 | 说明 |
| --- | --- |
| `MTE1`、`MTE2`、`MTE3`、`M`、`FIXPIPE`、`V` | 选择对应的数据流水。 |
| `AIC.MTE1`、`AIC.MTE2`、`AIC.MTE3`、`AIC.M`、`AIC.FIXPIPE` | 限定AIC核。 |
| `AIV.MTE2`、`AIV.MTE3`、`AIV.V` | 限定AIV核；`AIV.M`等其他组合无效。 |
| `cube`、`vector` | 分别是`M`、`V`的别名，支持核类型前缀。`cube`不表示屏蔽整个AIC核。 |

选择项按目标流水映射展开，例如`MTE2`同时选择AIC的GM→L1 Buffer和AIV的GM→UB。`V`按完整SIMD VF调用筛选。合法选择项在kernel中不存在时，报告命中数为零。

在本页所列产品上，不带前缀的`MTE3`选择`AIV.MTE3`；显式写出的`AIC.MTE3`兼容映射到`AIC.FIXPIPE`。分析Cube输出搬运时应明确选择`AIC.FIXPIPE`。

### 作用范围与覆盖

配置支持kernel函数、实例方法和kernel类。类级配置作为入口方法的默认值，方法自己的非空配置完整覆盖类配置；省略配置、传入`None`或`{}`时仍继承类配置，不表示关闭消融。

设备端`@jit`及其嵌套调用继承所属kernel的策略，不再支持helper局部覆盖。同一个helper被另一个普通kernel调用时，普通kernel仍保留完整流水。多个Host入口共用同一个kernel声明时，沿用该声明的配置。

### 从旧装饰器迁移

旧的`@cbd.debug(...)`及`cannbotdsl.utils.pipe_ablation.debug`已移除。原先叠在`@cbd.kernel`上方的`@cbd.debug("disablepipes='mte2,mte3'")`，改为单个`@cbd.kernel(debug_options={"disablepipes": "mte2,mte3"})`。

原先只装饰`@jit`的配置需要移到所属kernel，作用范围会扩大到整个kernel；不能保留旧的局部消融预期。创建正常和消融两个变体时，应分别声明kernel，例如通过下方示例中的工厂函数传入不同配置；不能对已有Kernel或JIT启动对象再次套用`@kernel`。

`cannbotdsl.utils.debug`仍是[log.debug日志接口](../../../api/utils/diagnostics/log/debug.md)，与流水消融无关。本页配置也不控制AIC异常监测或异常源码开关`CANNBOTDSL_AIC_ERROR_DEBUG`。

## 约束说明

- 需要包含`@kernel(debug_options=...)`配置能力的CANNBot-DSL安装包。
- `@host`和`@jit`均不接受`debug_options`，配置必须写在kernel声明上。
- 编译器拒绝失真值影响地址、长度、mask、控制流、配置或同步参数的情况，也可能保守拒绝无法证明安全的别名或未知副作用。
- 独立SIMT、SIMT VF、while/轮询、间接gather/scatter、设备原子访问、SSBUF、通信、调试输出和未知目标操作不支持。共享VF的作用域若要求不同的V去留，也会报错。
- 不支持与普通Native源码导出、包收集、`CANNBOTDSL_BINARY_MODE=require`、自定义`CANNBOTDSL_CANNBOTIR_PIPELINE`或`CANNBOTDSL_REUSE_ASCENDC=1`组合。
- 保留显式同步；M/FIXPIPE分开保留时，编译器修正可证明的`unit_flag`，无法证明的动态flag会拒绝编译。跨独立程序、多stream或通信的历史依赖不在静态分析范围内。

## 异常

| 情况 | 行为 |
| --- | --- |
| `debug_options`不是字典或`None`，或选项值不是字符串 | 抛出`TypeError`。 |
| 同时指定两个模式、键名错误、空字符串或无效选择项 | 抛出`ValueError`。 |
| 向`@host`或`@jit`传入`debug_options`，或重新装饰已有Kernel/JIT启动对象 | 抛出`TypeError`。 |
| 编译模式不兼容 | 在编译前检查时报错。 |
| 后端无法证明消融安全或目标操作不支持 | 编译失败，通过`RuntimeError`消息给出具体MLIR诊断。 |

## 调用示例

### 使用前准备

下例需要匹配目标设备的CANN、PyTorch、TorchNPU，以及支持`debug_options`的CANNBot-DSL安装包。

```bash
export CANNBOTDSL_AUTO_BUFFER_SYNC=1
export CANNBOTDSL_BINARY_MODE=off
```

调试开关在启动进程前设置。

### 对比正常路径与消融路径

将以下完整示例保存为`pipe_ablation.py`。默认路径验证copy数值；`--drop`创建MTE2/MTE3消融变体，只检查其报告和运行完成情况。两种变体共用同一份函数体，由工厂函数分别声明kernel。

```python
import argparse
import json

import torch
import torch_npu
import cannbotdsl as cbd


def make_entry(debug_options=None):
    @cbd.kernel(debug_options=debug_options)
    def measured(x: cbd.Tensor, y: cbd.Tensor):
        local = cbd.RingBuffer(
            cbd.MemLoc.UB, cbd.dtypes.float32, cbd.make_layout((32, 32)), depth=1
        ).next_write()
        cbd.mem_copy(local, x)
        cbd.mem_copy(y, local)

    @cbd.host
    def run(x, y):
        measured[1](x, y)

    return run


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--drop", action="store_true")
    args = parser.parse_args()
    torch.npu.set_device(0)
    spec = cbd.TensorSpec((32, 32), cbd.dtypes.float32)
    options = {"disablepipes": "mte2,mte3"} if args.drop else None
    entry = make_entry(options)
    with cbd.compile(entry, spec, spec) as program:
        x = torch.randn(32, 32, device="npu:0")
        y = torch.zeros_like(x)
        program(x, y)
        torch.npu.synchronize()
        if args.drop:
            assert program.pipe_ablation is not None
            print(json.dumps(program.pipe_ablation, indent=2))
        else:
            torch.testing.assert_close(y, x)
            assert program.pipe_ablation is None
            print("normal copy passed")


if __name__ == "__main__":
    main()
```

依次执行：

```bash
python pipe_ablation.py
python pipe_ablation.py --drop
```

正常路径的预期结果：

```text
normal copy passed
```

消融路径打印含`kernels`和静态指令信息的JSON。消融后的`y`不作为正常copy的输出使用。若要仅保留指定流水，将配置替换为`{"enablepipes": "mte2"}`，重新编译后对比报告。

### 设备端JIT继承配置 {#局部-jit-消融}

以下完整示例让正常kernel和消融kernel调用同一个嵌套JIT helper。消融kernel中的所有helper调用都使用其流水配置，正常kernel写入的`reference`仍需通过数值校验。

```python
import torch
import torch_npu
import cannbotdsl as cbd


@cbd.jit
def copy_part(x, out):
    local = cbd.RingBuffer(
        cbd.MemLoc.UB, cbd.dtypes.float32, cbd.make_layout((32, 32)), depth=1
    ).next_write()
    cbd.mem_copy(local, x)
    cbd.mem_copy(out, local)


@cbd.jit
def nested_copy(x, out):
    copy_part(x, out)


@cbd.kernel(debug_options={"disablepipes": "mte2,mte3"})
def measured(x, out):
    nested_copy(x, out)


@cbd.kernel
def normal(x, out):
    nested_copy(x, out)


@cbd.host
def run(x, out, reference):
    measured[1](x, out)
    normal[1](x, reference)


def main():
    torch.npu.set_device(0)
    spec = cbd.TensorSpec((32, 32), cbd.dtypes.float32)
    with cbd.compile(run, spec, spec, spec) as program:
        x = torch.randn(32, 32, device="npu:0")
        out = torch.zeros_like(x)
        reference = torch.zeros_like(x)
        program(x, out, reference)
        torch.npu.synchronize()
        torch.testing.assert_close(reference, x)
        assert program.pipe_ablation is not None
        assert len(program.pipe_ablation["kernels"]) == 1
        print("normal kernel and inherited policy passed")


if __name__ == "__main__":
    main()
```

预期结果：

```text
normal kernel and inherited policy passed
```

如果把两个helper调用都放进同一个已配置kernel，它们都会消融，不能再把其中一次调用的输出当作正常参考结果。

## 报告与持久化

编译后的`program.pipe_ablation`返回静态报告，普通程序返回`None`。配置参与缓存身份，通过`program.save()` / `cannbotdsl.load()` 后仍保留性能变体标记与报告。

| 字段 | 阅读方法 |
| --- | --- |
| `kernels` | 每个逻辑kernel的模式、选择项、拆分函数和静态操作计数。 |
| `scope_issue_counts` | 旧作用域报告中的jit分组；共享VF只计一次，不按祖先作用域重复累计。新配置不再创建JIT局部作用域。 |
| `unit_flag_adjustments` | 旧作用域报告中的M/FIXPIPE握手调整及其作用域影响。 |
| `inter_kernel` | 静态Host launch与可能的数据依赖，包括正常消费者。 |
| `static_operations` | 已配置kernel的静态操作总数，不表示运行时执行次数。 |

开启`CANNBOTDSL_DUMP_MLIR=1`或`CANNBOTDSL_DUMP_ASCENDC=1`时，导出目录还会生成 `<function>.pipe_ablation_report.json`。先用导出结果确认选择范围；正式测量前关闭普通dump，避免源码生成、输入Tensor导出和tiling文件写入影响计时。

## 测量与结果解释

保持shape、设备、预热次数和采集方式一致，按[预热与采样](./performance-measurement.md#预热与采样)分别采集正常和消融变体。

- 合法选择项命中数为零时，先确认kernel是否使用该流水；不要只根据名称认定消融生效。
- 消融会改变流水重叠、争用、M/FIXPIPE握手及后端优化，前后时间差不能直接作为某条流水的独立耗时。
- 框架屏蔽已识别的数据指令；控制、同步及编译器生成的固定工作仍可能使用相关流水，应结合生成代码和实际指标判断。
- 编译失败时先阅读具体诊断，核对失真数据是否参与地址或控制流，以及是否存在本页“约束说明”列出的不支持操作。不能跳过安全检查来运行变体。
