# 随路量化

## 特性说明

L0C Buffer矩阵结果搬出时，可在写入目标前缩放并转换元素类型。通过[`convert`](../../../data-structures/tensor-types/tensor/convert.md)在源视图上指定输出类型和缩放系数。标量`scale`供全部元素共用，按列缩放时使用系数表。

## 特性约束

`convert`的输出类型须与目标Tensor一致。标量系数和系数表各自支持的类型组合见[convert](../../../data-structures/tensor-types/tensor/convert.md)。系数表须为连续一维视图，并覆盖所需的输出列。单次双目标搬运不能组合量化。

使用L1 Buffer中的逐列量化系数表时，每个硬件表项占64位，传入的表视图须覆盖完整表项，搬入FBUF的总字节数须为128的整数倍。表项编码和`offset`、`rounding_mode`的取值见[convert](../../../data-structures/tensor-types/tensor/convert.md)。

## 使用示例

完整脚本先生成FP32累加结果，再通过标量缩放和`offset`量化为INT8并写回GM。见[INT8标量量化与偏移示例](../../../data-structures/tensor-types/tensor/convert.md#调用示例)。

与激活的组合见[随路量化与随路ReLU场景组合](./feature-quantization-relu.md)。
