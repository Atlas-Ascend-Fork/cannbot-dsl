# Roce

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持（试验）

## 功能说明

配置RoCE传输方式，为每个对端申请指定数量的通信通道。核函数可通过[RocePeerHandle](../device/roce-peer.md)按下标取得通道。

## 函数原型

```python
cbd.comm.Roce(*, channels_per_peer: int = 1) -> Roce
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `channels_per_peer` | 输入 | 每个对端的通道数，须为正整数，默认值为1。 |

## 返回值说明

返回`cbd.comm.Roce`配置对象，作为[CommHandle.connect](./connect.md)的`transport`参数。

## 约束说明

> [!CAUTION]注意
> 该接口在后续版本可能存在变更，暂不支持应用于生产环境。

- 参与方须在支持RoCE的网络层级上使用一致的通道配置。
- `channels_per_peer`与对端数量的乘积不能超过1048576。可申请的通道数还受设备可用通信资源限制。

## 调用示例

为每个对端配置两条通道。

```python
# 试验特性：通信接口仅供试用和评估，后续版本可能变更或移除。
import cannbotdsl as cbd

transport = cbd.comm.Roce(channels_per_peer=2)
print(transport.channels_per_peer)
```

**预期结果**

输出`2`。创建配置时还未申请通道。
