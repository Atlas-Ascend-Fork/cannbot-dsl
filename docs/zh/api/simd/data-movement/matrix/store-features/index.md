# 矩阵搬出关键特性

| 名称 | 说明 |
| --- | --- |
| [NZ2ND](./feature-nz2nd.md) | 将L0C Buffer矩阵从NZ排布写成ND排布 |
| [NZ2DN](./feature-nz2dn.md) | 交换逻辑轴，将L0C Buffer矩阵从NZ排布写成DN排布 |
| [NZ2NZ](./feature-nz2nz.md) | 将L0C Buffer矩阵按目标NZ分形排布写出 |
| [Int8 Channel Merge](./feature-low-bit-channel-merge.md) | 量化搬出时将相邻通道合入低位宽NZ目标分形 |
| [FP32 Channel Split](./feature-fp32-channel-split.md) | 将FP32矩阵的通道拆分后写入目标分形 |
| [随路量化](./feature-quantization.md) | 搬出L0C Buffer结果时进行量化或类型转换 |
| [随路ReLU](./feature-relu.md) | 搬出L0C Buffer结果时应用ReLU |
| [随路量化与随路ReLU场景组合](./feature-quantization-relu.md) | 搬出L0C Buffer结果时组合量化与ReLU |
| [L0C Buffer到UB双目标模式](./feature-dual-destination.md) | 在一次搬运中将L0C Buffer数据分别写入两个AIV的UB |
