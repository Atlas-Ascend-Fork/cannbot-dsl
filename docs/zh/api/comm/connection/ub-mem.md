# UbMem

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持（试验）

## 功能说明

配置内存映射传输方式。建连后，核函数通过[UbMemPeerHandle](../device/ub-mem-peer.md)获取对端内存在本端的映射地址。

## 函数原型

```python
cbd.comm.UbMem(*, protocol: cbd.comm.UbMemProtocol = cbd.comm.UbMemProtocol.UB_MEM) -> UbMem
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `protocol` | 输入 | 链路协议。`cbd.comm.UbMemProtocol`可取`UB_MEM`（默认）或`PCIE`。 |

## 返回值说明

返回`cbd.comm.UbMem`配置对象，作为[CommHandle.connect](./connect.md)的`transport`参数。

## 约束说明

> [!CAUTION]注意
> 该接口在后续版本可能存在变更，暂不支持应用于生产环境。

所选网络层级须具备到各个对端的对应链路。`UB_MEM`是通信协议名，和核函数使用的片上缓冲区UB含义不同。

## 调用示例

创建默认传输配置，查看所选协议。

```python
# 试验特性：通信接口仅供试用和评估，后续版本可能变更或移除。
import cannbotdsl as cbd

transport = cbd.comm.UbMem()
print(transport.protocol.name)
```

**预期结果**

输出`UB_MEM`。完整建连和读取示例见[读取对端数据](../device/ub-mem-peer.md#调用示例)。
