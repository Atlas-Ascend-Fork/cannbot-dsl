# MemoryDesc

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持（试验）

## 功能说明

描述本端一段参与通信的GM。将一个或多个`MemoryDesc`组成列表，作为[CommHandle.connect](./connect.md)的`memories`参数。

## 函数原型

```python
cbd.comm.MemoryDesc(addr: int, size: int) -> MemoryDesc
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `addr` | 输入 | 本端有效GM的起始地址，单位为字节。 |
| `size` | 输入 | 从`addr`开始的连续存储空间大小，单位为字节。 |

## 返回值说明

返回`cbd.comm.MemoryDesc`对象。创建描述对象不会分配或注册内存。

## 约束说明

> [!CAUTION]注意
> 该接口在后续版本可能存在变更，暂不支持应用于生产环境。

- 建连时，地址和长度均须为正整数。同一个`memories`列表中的地址范围不能重叠。
- 使用连续Tensor时，可用`numel() * element_size()`计算字节数。`MemoryDesc`只保存地址和长度，应用需在通信期间保留原Tensor。

## 调用示例

下面用一个连续的`float32` Tensor描述通信缓冲区。

```python
# 试验特性：通信接口仅供试用和评估，后续版本可能变更或移除。
import torch
import torch_npu
import cannbotdsl as cbd

buf = torch.empty(1024, dtype=torch.float32, device="npu")
memory = cbd.comm.MemoryDesc(buf.data_ptr(), buf.numel() * buf.element_size())
print(memory.size)
```

**预期结果**

输出`4096`。1024个`float32`元素共占4096字节。
