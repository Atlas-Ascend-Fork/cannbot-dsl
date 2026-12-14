# PIPE

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 定义

`cbd.PIPE` 标识操作所在的硬件流水。进行多流水同步时，目的流水等待源流水完成前序指令的读写操作。各接口的适用场景见[同步控制概述](../execution/synchronization/system-sync-overview.md)。

| 枚举成员 | 典型操作 |
| --- | --- |
| `cbd.PIPE.S` | Scalar 执行标量计算和标量访存 |
| `cbd.PIPE.V` | Vector 执行矢量计算 |
| `cbd.PIPE.M` | Cube 执行矩阵乘加 |
| `cbd.PIPE.MTE1` | 从 L1 搬入 L0A 或 L0B |
| `cbd.PIPE.MTE2` | 从 GM 搬入 UB 或 L1 |
| `cbd.PIPE.MTE3` | 从 UB 搬出到 GM |
| `cbd.PIPE.FIXPIPE` | 从 L0C 搬出矩阵计算结果 |
| `cbd.PIPE.ALL` | 全流水同步，等待当前核所有流水的前序指令完成 |

例如，MTE3 写入 GM 后，MTE2 需要从同一地址读回数据。两次操作在同一个 AIV 上执行时，[vec_sync_notify](../execution/synchronization/vec-sync-notify.md)和[vec_sync_wait](../execution/synchronization/vec-sync-wait.md)都先传入 `cbd.PIPE.MTE3`，再传入 `cbd.PIPE.MTE2`。
