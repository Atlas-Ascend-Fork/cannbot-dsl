# PIPE

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 定义

`PIPE`是硬件流水枚举，用于标识操作所在的流水，或指定同步操作涉及的流水。各同步接口支持的成员见[同步控制](../execution/synchronization/index.md)。

| 枚举成员 | 对应流水 |
| --- | --- |
| `PIPE.S` | 标量流水。 |
| `PIPE.V` | 矢量流水。 |
| `PIPE.M` | 矩阵流水。 |
| `PIPE.MTE1` | MTE1流水。 |
| `PIPE.MTE2` | MTE2流水。 |
| `PIPE.MTE3` | MTE3流水。 |
| `PIPE.ALL` | 全部流水。 |
| `PIPE.FIXPIPE` | FIXPIPE流水。 |
