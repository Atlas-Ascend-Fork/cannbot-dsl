# @kernel

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

`@kernel`用于声明在NPU AI Core上执行的核函数，也可以装饰类，以组织多个核函数方法和共享配置。核函数通过Tensor参数写回计算结果，返回值应为`None`。

## 函数原型

```python
kernel(
    fn: Callable | type | None = None,
    *,
    profile: ProfileSpec | None = None,
    schedmode: int | None = None,
    debug_options: dict[str, str] | None = None,
) -> Callable
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `fn` | 输入 | 设备函数或包含设备入口的类。默认值为`None`，此时返回装饰器。 |
| `profile` | 输入 | 可选的[性能分析配置](../diagnostics/profiling.md)，默认值为`None`。 |
| `schedmode` | 输入 | 调度模式。默认值为`None`，由编译器推断。显式指定时接受整数`0`或`1`，见[配置调度模式](#配置调度模式)。 |
| `debug_options` | 输入 | 编译期流水消融配置，默认值为`None`。字典只能包含`disablepipes`或`enablepipes`中的一个键，值为逗号分隔的流水名称字符串。`None`或空字典表示未指定本地配置；用于Kernel类入口方法时，继承类默认配置。详见[硬件流水消融](../../../guide/programming/debugging/pipe-ablation.md)。 |

## 返回值说明

传入函数时返回Kernel启动对象，传入类时返回可构造Kernel实例的启动对象；省略`fn`时返回装饰器。

## 约束说明

通过[@host](./host.md)启动Kernel。被装饰的设备入口通过输出参数写回结果。

`debug_options`在声明Kernel时确定，作用于该Kernel及其调用的设备端`@jit`函数。消融可能改变计算结果，仅用于性能分析；不能对已有Kernel或JIT启动对象再次套用`@kernel`来修改配置。

## 调用示例

### 定义与启动核函数

在函数定义前添加`@cbd.kernel`，然后在[@host](./host.md)函数中启动。以下示例由一个逻辑Block将自己的索引写入输出Tensor。

```python
import torch
import torch_npu
import cannbotdsl as cbd


@cbd.kernel
def write_index(out):
    index = cbd.get_block_idx()
    cbd.scalar.vec_store_bypass(out.ptr(index), index)


@cbd.host
def run(out):
    write_index[1](out)


def main():
    out = torch.full((1,), -1, dtype=torch.int64, device="npu")
    run(out)
    torch.npu.synchronize()
    assert out.cpu().tolist() == [0]
    print("kernel example passed")


if __name__ == "__main__":
    main()
```

预期结果：

```text
kernel example passed
```

上述启动语句中：

- 方括号内的`1`表示本次启动1个逻辑Block。该Block的索引为`0`，可在核函数中通过`cbd.get_block_idx()`获取。
- 圆括号内的`out`是调用方创建的输出Tensor，对应核函数`write_index`的`out`参数。本例中的Tensor位于NPU上，包含1个`int64`元素；核函数将Block索引写入该元素，因此执行后输出为`[0]`。

支持的启动配置见[Kernel启动配置](../../simd/execution/launch.md)。启动语句须直接写在Host函数体中。

### 配置性能分析信息

需要在性能分析工具中区分任务时，可使用`profile`配置名称、类型及Tensor参数角色。未配置时，框架使用实际入口函数名补齐名称和类型。

```python
import torch
import torch_npu
import cannbotdsl as cbd


@cbd.kernel(profile=cbd.ProfileSpec(name="write_index", outputs=("out",)))
def write_index(out):
    index = cbd.get_block_idx()
    cbd.scalar.vec_store_bypass(out.ptr(index), index)


@cbd.host
def run(out):
    write_index[1](out)


def main():
    out = torch.full((1,), -1, dtype=torch.int64, device="npu")
    run(out)
    torch.npu.synchronize()
    assert out.cpu().tolist() == [0]
    print("kernel example passed")


if __name__ == "__main__":
    main()
```

预期结果：

```text
kernel example passed
```

完整配置项及展示规则见[Profiling名称与类型](../diagnostics/profiling.md)。

### 配置调度模式

`@cbd.kernel(schedmode=0)`使用普通调度模式，`@cbd.kernel(schedmode=1)`使用batch调度模式。省略`schedmode`或传入`None`时，编译器通常使用普通调度模式；若检测到模式为0的全核同步操作，则使用batch调度模式。该配置可与`profile`同时使用。

### 配置流水消融

在Kernel声明上设置`debug_options={"disablepipes": "mte2,mte3"}`可屏蔽选定流水的数据指令；设置`debug_options={"enablepipes": "mte2"}`则只保留选定流水的数据指令。两种模式不能同时配置。配置在装饰器创建时保存，后续修改传入的字典不会改变该Kernel的策略。

Kernel类上的配置作为所有入口方法的默认值。入口方法自己的非空配置完整覆盖类配置；省略配置、传入`None`或`{}`时仍继承类配置，不表示关闭消融。配置也覆盖该入口调用的内联和嵌套`@jit`函数，不能在`@jit`上单独覆盖。

旧的独立`@cbd.debug(...)`已移除，应将配置写到`@cbd.kernel(debug_options=...)`。完整运行示例、选择项和迁移方式见[硬件流水消融](../../../guide/programming/debugging/pipe-ablation.md#配置方法)。

### 定义Kernel类

对类使用`@kernel`，可将编译期配置通过构造参数传入，将运行时数据通过入口方法传入。以下示例将`offset`设为`7`，由`__call__`方法写入输出Tensor。

```python
import torch
import torch_npu
import cannbotdsl as cbd


@cbd.kernel
class WriteIndex:
    def __init__(self, offset):
        self.offset = offset

    def __call__(self, out: cbd.Tensor):
        index = cbd.get_block_idx()
        cbd.scalar.vec_store_bypass(out.ptr(index), index + self.offset)


@cbd.host
def run(out):
    WriteIndex(7)[1](out)


def main():
    out = torch.full((1,), -1, dtype=torch.int64, device="npu")
    run(out)
    torch.npu.synchronize()
    assert out.cpu().tolist() == [7]
    print("kernel example passed")


if __name__ == "__main__":
    main()
```

预期结果：

```text
kernel example passed
```
