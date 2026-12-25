# Urma

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持（试验）

## 功能说明

配置URMA传输协议、Jetty数量及等待通道就绪的超时时间。每个Jetty提供一组用于提交请求和查询完成状态的队列。

## 函数原型

```python
cbd.comm.Urma(
    *,
    protocol: cbd.comm.UrmaProtocol = cbd.comm.UrmaProtocol.UB_CTP,
    jetty_count: int,
    timeout_ms: int = 60000,
) -> Urma
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `protocol` | 输入 | 使用`cbd.comm.UrmaProtocol`指定协议，可选`UB_CTP`（默认）、`UBC_TP`、`UBOE`或`UB_RTP`。`UBC_CTP`和`UBG`分别为`UB_CTP`和`UB_RTP`的别名。 |
| `jetty_count` | 输入 | 申请的本端Jetty数量，须为正整数。 |
| `timeout_ms` | 输入 | 等待通道就绪的超时时间，单位为毫秒，须为正整数，默认值为60000。 |

## 返回值说明

返回`cbd.comm.Urma`配置对象，作为[CommHandle.connect](./connect.md)的`transport`参数。

## 约束说明

> [!CAUTION]注意
> 该接口在后续版本可能存在变更，暂不支持应用于生产环境。

- 同一次建连中，参与方须使用一致的协议和Jetty数量。本端到不同对端所选链路的本端通信端点须相同。
- `timeout_ms`仅限制等待通道就绪的时间，不能作为整个建连过程的超时上限。

## 调用示例

配置一个Jetty，查询默认协议和超时时间。

```python
# 试验特性：通信接口仅供试用和评估，后续版本可能变更或移除。
import cannbotdsl as cbd

transport = cbd.comm.Urma(jetty_count=1)
print(transport.protocol.name, transport.timeout_ms)
```

**预期结果**

输出`UB_CTP 60000`。查询队列的完整示例见[JettyHandle](../device/jetty.md#调用示例)。
