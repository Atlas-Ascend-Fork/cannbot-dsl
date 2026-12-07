# NZ2NZ

## 特性说明

将L0C Buffer矩阵写入NZ目标，供后续运算按分形读取。每个分形的列数由目标元素类型和物理布局共同决定。缩小元素位宽或改变每个分形的列数时，搬出仍保持元素的逻辑行、列坐标。

## 特性约束

FP32原值搬出可使用C0=8或C0=16的目标，具体规则见[FP32 Channel Split](./feature-fp32-channel-split.md)。低位宽量化输出的分形宽度见[Int8 Channel Merge](./feature-low-bit-channel-merge.md)。不同目标的限制见[L0C Buffer→GM](../store/l0c-to-gm.md)、[L0C Buffer→UB](../store/l0c-to-ub.md)和[L0C Buffer→L1 Buffer](../store/l0c-to-l1.md)。

## 使用示例

完整脚本将FP32结果转换为FP16并按NZ排布写入L1 Buffer，再读取该结果进行校验。见[L0C Buffer→L1 Buffer调用示例](../store/l0c-to-l1.md#调用示例)。
