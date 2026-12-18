# 概述

`cbd.comm`提供跨设备通信所需的资源接口。应用在Host上取得已有通信域，选择通信对端并建立连接。核函数通过连接查询对端内存或通信队列，执行算子需要的通信操作。

## 使用流程

以两张卡上的两个进程为例。每个进程在通信域中有一个编号（Rank ID）。假设Rank 0要读取Rank 1的数据。两个进程各自准备一块缓冲区，建连时Rank 0指定的对端是Rank 1，Rank 1指定的对端是Rank 0。

| 步骤 | 执行位置 | 操作 |
| --- | --- | --- |
| 获取通信域 | Host | 应用初始化HCCL通信域，调用[get_comm_by_name](./domain/get-comm-by-name.md)获取通信域句柄 |
| 查询链路 | Host | 通过[get_layers](./domain/get-layers.md)和[get_peer_protocols](./domain/get-peer-protocols.md)查询双方可以使用的网络层级和协议 |
| 建立连接 | Host | 用[MemoryDesc](./connection/memory-desc.md)描述本端参与通信的全局内存（GM），调用[CommHandle.connect](./connection/connect.md)建立连接 |
| 访问对端资源 | 核函数 | 根据对端在`peers`中的下标取得对端句柄，再按所选传输方式访问资源。详见[连接与对端查询](./device/connection.md) |
| 释放连接 | Host | 确认所有参与方均已完成访问，调用[disconnect](./connection/disconnect.md)断开本端连接，最后由应用销毁通信域 |

## 选择传输方式

| 传输配置 | 核函数可获取的资源 | 示例 |
| --- | --- | --- |
| [UbMem](./connection/ub-mem.md) | 对端内存在本端的映射地址 | [读取对端数据](./device/ub-mem-peer.md#调用示例) |
| [Urma](./connection/urma.md) | 对端内存信息和本端通信队列（Jetty） | [查询发送队列与完成队列](./device/jetty.md#调用示例) |
| [Roce](./connection/roce.md) | 每个对端的通道、队列和内存窗口 | [查询RoCE通道](./device/roce-peer.md#调用示例) |

`connect`只建立连接。算子或应用还需安排数据读写，并在读取前确认对端数据已就绪，在断连前确认传输已完成。

## 使用前提

- 通信API为试验特性，不保证功能、性能和兼容性。相关接口在后续版本可能存在变更，暂不支持应用于生产环境。
- 安装包含通信组件`_comm_native`和`libaiv_comm`的CANNBot-DSL，配置配套的CANN通信运行环境。
- 示例使用PyTorch、TorchNPU和HCCL。先完成[环境准备](../../guide/getting-started/environment.md)，再选择具备相应通信链路的设备。
- 本章的双进程示例使用默认进程组。`torchrun`为每个进程分配本机进程编号`LOCAL_RANK`，示例据此选择NPU。若应用已有通信域，可直接使用该通信域的名称。
