# 随路量化

## 特性说明

L0C矩阵结果搬出时，可使用`src.convert(dtype, scale=...)`指定目的元素类型和缩放系数，在同一次搬运中完成量化。

| 量化方式 | 系数如何使用 | 源视图写法 |
| --- | --- | --- |
| 标量量化 | 整个矩阵共用一个缩放系数`s`。 | `src.convert(dtype, scale=s)` |
| 逐列量化 | 每一列使用量化参数表`table`中对应的表项。 | `src.convert(dtype, scale=table)` |

## 特性约束

- `dtype`须与目的Tensor的元素类型一致。支持的类型组合见[convert](../../../data-structures/tensor-types/tensor/convert.md)。
- 逐列量化使用连续的一维参数表，表项须覆盖所有待输出的列。表项的编码和对齐要求见[量化参数表格式](../../../data-structures/tensor-types/tensor/convert.md#量化参数表格式)。

## 使用示例

[INT8标量量化示例](../../../data-structures/tensor-types/tensor/convert.md#调用示例)使用同一缩放系数和偏移量，将FP32矩阵乘结果量化为INT8并写入GM。量化与普通ReLU的组合写法见[场景组合表](./feature-quantization-relu.md#quantization-relu-combinations)。
