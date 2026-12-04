<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# debug

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

`cannbotdsl.debug`是编译期装饰器，在kernel或设备端jit作用域内屏蔽选定流水的数据指令，用于性能分析。循环、分配、标量控制和显式同步继续保留。

消融后的计算结果可能失真。先验证原始算子精度，再对比性能变体；耗时差受流水重叠、争用与编译优化影响，不能直接解释为某条流水的独立耗时。

## 函数原型

```python
debug(options: str) -> Callable
```

顶层入口为`cannbotdsl.debug(...)`，也可从`cannbotdsl.utils.pipe_ablation`导入`debug`。`cannbotdsl.utils.debug`是原有日志接口，不是本装饰器。

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `options` | 输入 | 编译期Python字符串。使用 `"disablepipes='mte2,mte3'"` 屏蔽选定流水，或 `"enablepipes='mte2'"` 仅保留选定流水的数据指令。两种选项互斥，无默认值。 |

选项名称为小写`disablepipes`或`enablepipes`，右侧必须是字符串字面量。选择项用逗号分隔，大小写、首尾空白和重复项会规范化；空列表、空项、未知选项或无效流水组合会报错，不执行任意Python表达式。

| 流水选择项 | 说明 |
| --- | --- |
| `MTE1`、`MTE2`、`MTE3`、`M`、`FIXPIPE`、`V` | 选择对应的数据流水。 |
| `AIC.MTE1`、`AIC.MTE2`、`AIC.MTE3`、`AIC.M`、`AIC.FIXPIPE` | 限定AIC核。 |
| `AIV.MTE2`、`AIV.MTE3`、`AIV.V` | 限定AIV核；`AIV.M`等其他组合无效。 |
| `cube`、`vector` | 分别是`M`、`V`的别名，支持核类型前缀。`cube`不表示屏蔽整个AIC核。 |

不带前缀的选择项覆盖所有有效核类型，例如`MTE2`同时选择AIC的GM→L1 Buffer和AIV的GM→UB。`V`按完整SIMD VF调用筛选。合法选择项在kernel中不存在时，报告命中数为零。

## 返回值说明

返回接收目标对象的装饰器。应用于已有kernel launcher、kernel类launcher或`JitFunction`时，返回附带配置的独立启动对象，原启动对象保留原配置；应用于供kernel类识别的Python方法声明时，在原函数上记录配置并返回该函数。

`cannbotdsl.debug(options)(existing_kernel)` 可用于创建独立性能变体，不表示执行kernel，也不返回性能测量结果。

## 约束说明

- 需要包含`cannbotdsl.debug`流水消融能力的CANNBotDSL安装包。
- 装饰器放在 `@kernel`或 `@jit`上方，支持Kernel函数、实例方法、kernel类和设备端jit helper。同一目标不能叠加多个流水配置。
- kernel类配置作为入口方法的默认值，方法自己的配置完整覆盖类默认值。
- 内层jit配置完整覆盖外层；未配置的下层jit继承当前配置，返回后恢复调用者配置。正常兄弟调用保留原行为。
- `@host`不支持流水配置，已配置的jit不能从Host域调用。
- 编译器拒绝失真值影响地址、长度、mask、控制流、配置或同步参数的情况，也可能保守拒绝无法证明安全的别名或未知副作用。
- 独立SIMT、SIMT VF、while/轮询、间接gather/scatter、设备原子访问、SSBUF、通信、调试输出和未知目标操作不支持。共享VF的作用域若要求不同的V去留，也会报错。
- 不支持与普通Native源码导出、包收集、`CANNBOTDSL_NATIVE_BINARY_MODE=require`、自定义`CANNBOTDSL_CANNBOTIR_PIPELINE`或`CANNBOTDSL_REUSE_ASCENDC=1`组合。
- 保留显式同步；M/FIXPIPE分开保留时，编译器修正可证明的`unit_flag`，无法证明的动态flag会拒绝编译。跨独立程序、多stream或通信的历史依赖不在静态分析范围内。

## 异常

| 情况 | 行为 |
| --- | --- |
| `options`不是字符串，或目标对象类型不支持 | 抛出`TypeError`。 |
| 配置语法错误、选项冲突、无效选择项或重复装饰 | 抛出`ValueError`。 |
| 编译模式不兼容 | 在编译前检查时报错。 |
| 后端无法证明消融安全或目标操作不支持 | 编译失败，通过`RuntimeError`消息给出具体MLIR诊断。 |

## 调用示例

### 使用前准备

下例使用Ascend 950PR、CANN 9.2以及包含PyTorch、TorchNPU的环境。

```bash
export CANNBOTDSL_AUTO_BUFFER_SYNC=1
export CANNBOTDSL_NATIVE_BINARY_MODE=off
```

调试开关在启动进程前设置。旧的`CANNBOTDSL_DROP_PIPES`和`CANNBOTDSL_KEEP_PIPES`不再生效。

### 对比正常路径与消融路径

将以下完整示例保存为`pipe_ablation.py`。默认路径验证copy数值；`--drop`创建MTE2/MTE3消融变体，只检查其报告和运行完成情况。

```python
import argparse
import json

import torch
import torch_npu
import cannbotdsl as cbd


@cbd.kernel
def copy_kernel(x, y):
    local = cbd.RingBuffer(
        cbd.MemLoc.UB, cbd.dtypes.float32, cbd.make_layout((32, 32)), depth=1
    ).next_write()
    cbd.mem_copy(local, x)
    cbd.mem_copy(y, local)


@cbd.host
def normal(x, y):
    copy_kernel[1](x, y)


def ablated_entry():
    @cbd.debug("disablepipes='MTE2,MTE3'")
    @cbd.kernel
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
    entry = ablated_entry() if args.drop else normal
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

消融路径打印含`kernels`、作用域和静态指令信息的JSON。消融后的`y`不作为正常copy的输出使用。若要仅保留指定流水，将配置替换为`enablepipes='MTE2'`，重新编译后对比报告。

### 局部jit消融 {#局部-jit-消融}

只分析某个helper时，将 `@cbd.debug(...)` 放在该helper的 `@cbd.jit`上方。内层配置完整覆盖外层，返回后恢复；未配置的下层helper继承当前配置。

```python
import cannbotdsl as cbd


@cbd.jit
def copy_part(x, out):
    local = cbd.RingBuffer(
        cbd.MemLoc.UB, x.dtype, cbd.make_layout((32, 32)), depth=1
    ).next_write()
    cbd.mem_copy(local, x)
    cbd.mem_copy(out, local)


@cbd.debug("disablepipes='mte2,mte3'")
@cbd.jit
def measured_part(x, out):
    copy_part(x, out)


@cbd.kernel
def mixed(x, out, reference):
    measured_part(x, out)
    copy_part(x, reference)
```

此片段用于说明作用域：`out`属于消融路径，兄弟调用写入的`reference`仍是正常copy。将其接入Host入口后，应校验`reference`，不能因为启用消融而取消其他正常路径的精度检查。

## 报告与持久化

编译后的`program.pipe_ablation`返回静态报告，普通程序返回`None`。配置参与缓存身份，通过`program.save()` / `cannbotdsl.load()` 后仍保留性能变体标记与报告。

| 字段 | 阅读方法 |
| --- | --- |
| `kernels` | 每个逻辑kernel的模式、选择项、拆分函数和静态操作计数。 |
| `scope_issue_counts` | jit作用域分组；共享VF只计一次，不按祖先作用域重复累计。 |
| `unit_flag_adjustments` | M/FIXPIPE握手调整及其对外层作用域的影响。 |
| `inter_kernel` | 静态Host launch与可能的数据依赖，包括正常消费者。 |
| `static_operations` | 已配置kernel的静态操作总数，不表示运行时执行次数。 |

开启`CANNBOTDSL_DUMP_MLIR=1`或`CANNBOTDSL_DUMP_ASCENDC=1`时，导出目录还会生成 `<function>.pipe_ablation_report.json`。先用导出结果确认选择范围；正式测量前关闭普通dump，避免源码生成、输入快照和tiling文件写入影响计时。

## 测量与结果解释

保持shape、设备、预热次数和采集方式一致，按[预热与采样](../../../guide/programming/debugging/performance-measurement.md#预热与采样)分别采集正常和消融变体。

- 合法选择项命中数为零时，先确认kernel是否使用该流水；不要只根据名称认定消融生效。
- 消融会改变流水重叠、争用、M/FIXPIPE握手及后端优化，前后时间差不能直接作为某条流水的独立耗时。
- 框架屏蔽已识别的数据指令；控制、同步及编译器生成的固定工作仍可能使用相关流水，应结合生成代码和实际指标判断。
- 编译失败时先阅读具体诊断，核对失真数据是否参与地址或控制流，以及是否存在本页“约束说明”列出的不支持操作。不能跳过安全检查来运行变体。
