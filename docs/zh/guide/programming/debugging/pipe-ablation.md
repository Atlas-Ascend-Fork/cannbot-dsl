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

硬件流水消融用于分析数据搬运或计算对核函数耗时的影响。编译时，消融版本屏蔽指定流水上的数据指令，保留循环、标量控制和显式同步。用相同的输入分别运行原始版本和消融版本，即可比较整个核函数在设备上的执行时间。

> [!NOTE]消融版本的输出
> 消融版本仅用于测量性能。例如，本文的复制算子屏蔽写回指令后，即使核函数执行完毕，输出Tensor仍保留调用前的值。校验复制结果时，请运行原始版本。

## 配置方法

在Ascend 950PR&950DT系列产品上，声明[@kernel](../../../api/utils/decorators/kernel.md#参数说明)时通过`debug_options`选择一种策略。省略该参数即可编译原始函数。

| 目的 | 写法 |
| --- | --- |
| 屏蔽选定流水的数据指令 | `debug_options={"disablepipes": "mte2,mte3"}` |
| 仅保留选定流水的数据指令 | `debug_options={"enablepipes": "mte2"}` |

键名使用小写，两个键互斥。值为非空字符串，多个流水名称用逗号分隔，名称不区分大小写。可选`MTE1`、`MTE2`、`MTE3`、`M`、`FIXPIPE`和`V`；`cube`和`vector`分别表示`M`和`V`。只分析某类核时，可使用下列限定名称。

| 核类型 | 可选名称 |
| --- | --- |
| AI Core的矩阵核（AIC） | `AIC.MTE1`、`AIC.MTE2`、`AIC.MTE3`、`AIC.M`、`AIC.FIXPIPE` |
| AI Core的向量核（AIV） | `AIV.MTE2`、`AIV.MTE3`、`AIV.V` |

例如，`MTE2`匹配AIC从GM搬入L1 Buffer和AIV从GM搬入UB的指令。`MTE3`匹配`AIV.MTE3`；分析矩阵结果搬出时使用`AIC.FIXPIPE`（`AIC.MTE3`也映射到该流水）。`V`以整次SIMD VF调用为单位。

### 配置的作用范围 {#局部-jit-消融}

| 代码位置 | 使用的消融策略 |
| --- | --- |
| 普通核函数 | 使用该函数的`@kernel`装饰器上设置的`debug_options`。 |
| 类的入口方法 | 方法未配置`debug_options`，或取值为`None`、`{}`时，沿用类上的策略。方法上的非空配置会完整替换类策略。 |
| 设备端`@jit`函数 | 沿用调用它的核函数入口的策略，嵌套调用也遵循这一规则。两个入口共用同一个`@jit`函数时，各自的策略分别生效。 |

## 实验：屏蔽一次复制的搬入和搬出

本例在一个逻辑Block上复制`32 × 32`个FP32元素。原始版本先通过MTE2将输入从GM搬到UB，再通过MTE3从UB写回GM。消融版本同时屏蔽两条搬运指令。下图的计数来自该示例的编译报告。

![一次GM到UB再到GM的复制。原始版本有两条搬运指令，消融版本分别屏蔽一条AIV.MTE2和一条AIV.MTE3。](../../figures/pipe-ablation-copy.svg)

将以下代码保存为`pipe_ablation.py`。每次运行先预热一次，再启动相同核函数15次供采样。

```python
import argparse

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
    x = torch.arange(1024, dtype=torch.float32, device="npu:0").reshape(32, 32)
    y = torch.zeros_like(x)
    spec = cbd.TensorSpec((32, 32), cbd.dtypes.float32)
    options = {"disablepipes": "mte2,mte3"} if args.drop else None
    with cbd.compile(make_entry(options), spec, spec) as program:
        program(x, y)
        torch.npu.synchronize()
        for _ in range(15):
            program(x, y)
        torch.npu.synchronize()

        if args.drop:
            for pipe, counts in sorted(program.pipe_ablation["static_operations"].items()):
                print(
                    f"{pipe}  原始={counts['original']}  "
                    f"屏蔽={counts['suppressed']}  保留={counts['retained']}"
                )
        else:
            torch.testing.assert_close(y, x)
            print("normal copy passed")


if __name__ == "__main__":
    main()
```

在已配置CANN、PyTorch和TorchNPU的终端执行。下面两条采集命令分别运行原始版本和消融版本，将结果写入不同目录。

```bash
export CANNBOTDSL_AUTO_BUFFER_SYNC=1
export CANNBOTDSL_BINARY_MODE=off
msprof --application="python pipe_ablation.py" --task-time=on --ai-core=on --output=./profile-normal
msprof --application="python pipe_ablation.py --drop" --task-time=on --ai-core=on --output=./profile-drop
```

## 实验结果 {#报告与持久化}

原始版本复制成功后，终端显示`normal copy passed`。消融版本打印编译报告中的流水统计，每行对应一条硬件流水：

```text
AIC.MTE2  原始=0  屏蔽=0  保留=0
AIV.MTE2  原始=1  屏蔽=1  保留=0
AIV.MTE3  原始=1  屏蔽=1  保留=0
```

本例在向量核上执行。`AIV.MTE2`负责将数据从GM搬入UB，`AIV.MTE3`负责从UB写回GM。两条流水原来各有一条搬运指令，消融后都被屏蔽。矩阵核的`AIC.MTE2`未参与这次复制，因此各项均为0。

设备耗时见`profile-normal`和`profile-drop`采集目录下的`op_summary_*.csv`，其中`measured`对应行的`Task Duration(us)`表示核函数一次执行的耗时，单位为微秒。

## 编译失败时如何排查

- **配置无效**：核对`debug_options`的键名、流水名称和核类型前缀。请在`@kernel`声明上指定策略。
- **编译方式不兼容**：请直接编译核函数。检查是否启用了算子包收集、强制加载已有二进制、自定义`CANNBOTDSL_CANNBOTIR_PIPELINE`或`CANNBOTDSL_REUSE_ASCENDC=1`，这些配置与流水消融不兼容。
- **数据依赖不允许消融**：检查被屏蔽指令的结果是否参与寻址、长度、掩码、分支或同步。分开选择`M`与`FIXPIPE`时，动态握手标记也可能使编译器无法验证依赖。
- **算子包含不支持的操作**：独立SIMT、SIMT VF、`while`循环或轮询、间接gather/scatter、设备原子操作、SSBUF、通信和调试输出等场景不支持消融。多个调用点共用一个VF时，对该VF的保留策略须一致。
