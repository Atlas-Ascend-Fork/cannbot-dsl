# @kernel

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

`@kernel`将函数或类的实例方法声明为在AI Core上执行的核函数。在[@host](./host.md)函数中指定逻辑Block数并启动核函数，计算结果通过输出Tensor写回。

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
| `fn` | 输入 | 被装饰的函数或类。默认值为`None`，可写为`@kernel`或`@kernel(...)`。 |
| `profile` | 输入 | 性能上报配置，类型为[ProfileSpec](../diagnostics/profiling.md)。可指定任务名称、逻辑类型和要上报的Tensor形参。默认值为`None`，使用入口名并按读写行为推导Tensor角色。 |
| `schedmode` | 输入 | 调度模式。整数`0`表示普通调度，`1`表示批调度（batch）。默认值为`None`，由编译器推断：通常使用普通调度，遇到模式为`0`的全核同步操作时使用批调度。 |
| `debug_options` | 输入 | 编译期硬件流水消融配置。`disablepipes`屏蔽选定流水的数据指令，`enablepipes`仅保留选定流水的数据指令。字典只能指定其中一个键，值为用逗号分隔的非空流水名称字符串。默认值`None`或空字典`{}`表示未在此处指定策略。 |

### 配置流水消融

例如，`@cbd.kernel(debug_options={"disablepipes": "mte2,mte3"})`屏蔽MTE2和MTE3的数据指令。类的入口方法默认继承类上的配置，方法上显式设置的非空配置会替换类配置。入口调用的设备端`@jit`函数也沿用该策略。可选流水和对比方法见[硬件流水消融](../../../guide/programming/debugging/pipe-ablation.md#配置方法)。

## 返回值说明

装饰函数时返回核函数启动对象。装饰类时返回可实例化的启动对象，通过实例启动对应的方法。省略`fn`时返回装饰器。

## 约束说明

- 核函数启动语句须直接写在`@host`函数体中，并指定逻辑Block数，见[Kernel启动配置](../../simd/execution/launch.md)。核函数须返回`None`。
- 消融可能改变计算结果。用消融变体对比性能前，先用原始核函数验证数值结果。

## 调用示例

下面分别启动函数入口和类入口。函数将逻辑Block索引写入输出Tensor，类入口在索引上加`7`。

```python
import torch
import torch_npu

import cannbotdsl as cbd


# 在性能报告中将函数入口命名为block_index，并将out列为输出。
@cbd.kernel(profile=cbd.ProfileSpec(name="block_index", outputs=("out",)))
def write_index(out):
    index = cbd.get_block_idx()
    cbd.scalar.vec_store_bypass(out.ptr(index), index)


@cbd.kernel
class WriteIndex:
    def __init__(self, offset):
        self.offset = offset

    def __call__(self, out: cbd.Tensor):
        index = cbd.get_block_idx()
        cbd.scalar.vec_store_bypass(out.ptr(index), index + self.offset)


@cbd.host
def run(plain, shifted):
    # 两个入口各启动一个逻辑Block，索引均为0。
    write_index[1](plain)
    WriteIndex(7)[1](shifted)


def main():
    plain = torch.full((1,), -1, dtype=torch.int64, device="npu")
    shifted = torch.full_like(plain, -1)
    run(plain, shifted)
    torch.npu.synchronize()
    results = plain.cpu().tolist(), shifted.cpu().tolist()
    assert results == ([0], [7])
    print(*results)


if __name__ == "__main__":
    main()
```

预期结果：

```text
[0] [7]
```
