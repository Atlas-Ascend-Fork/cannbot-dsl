# NZ2ND

## 特性说明

矩阵搬出时，将L0C Buffer中的NZ分形矩阵写成按行存放的ND矩阵。同一逻辑行中按列顺序写入元素，下一行的起点由目标行跨度决定。源、目标中的矩阵元素保持相同的逻辑坐标。

## 特性约束

目标视图须能容纳所有有效行、列及行间跨度。NZ2ND使用稠密目标布局，通道拆分和通道合并要求NZ目标。各通路的约束见[L0C Buffer→GM](../store/l0c-to-gm.md)、[L0C Buffer→UB](../store/l0c-to-ub.md)及[L0C Buffer→L1 Buffer](../store/l0c-to-l1.md)。

## 使用示例

完整脚本将形状为(16, 48)的FP32矩阵从L0C Buffer按逻辑行写入GM中的ND目标，并逐元素校验结果。见[L0C Buffer→GM调用示例](../store/l0c-to-gm.md#调用示例)。
