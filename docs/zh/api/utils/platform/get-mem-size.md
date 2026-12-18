# get_mem_size

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

查询编译目标架构对应的片上存储容量。

## 函数原型

```python
get_mem_size(mem_type: str) -> int
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `mem_type` | 输入 | 片上存储类型，不区分大小写。可选值为`"ub"`、`"l1"`、`"l0a"`、`"l0b"`、`"l0c"`、`"bt"`、`"fb0"`。 |

## 返回值说明

返回编译目标架构对应的存储容量，类型为`int`，单位为字节。该值不随运行时的剩余空间变化。查询时无需连接设备。目标架构不支持查询时，返回`0`。

> [!NOTE]说明
> 每个AIV的UB物理容量为256KiB，其中默认预留6KiB用于SIMD VF栈，2KiB供部分Ascend C接口使用。因此，`cbd.get_mem_size("ub")`返回253952字节（248KiB）。分块时如何计算实际占用，见[核算内存占用](../../../guide/programming/advanced/onchip-memory.md#核算内存占用)。

## 约束说明

在Host侧执行，可在普通Python函数中直接调用。

## 调用示例

以下示例查询并打印UB容量。

```python
import cannbotdsl as cbd


def main():
    ub_size = cbd.get_mem_size("ub")
    assert ub_size > 0
    print(f"ub_size: {ub_size} bytes")


if __name__ == "__main__":
    main()
```

预期结果：

```text
ub_size: 253952 bytes
```
