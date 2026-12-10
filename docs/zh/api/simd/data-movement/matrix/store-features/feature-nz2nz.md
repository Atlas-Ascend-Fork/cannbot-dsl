# NZ2NZ

## 特性说明

源矩阵和目标矩阵都按NZ分形布局存放。源、目标的分形宽度可以不同，元素在矩阵中的行、列位置保持不变。

下图中，矩阵的48列分成三个分形列，右图按存储顺序从上到下展示这三个分形列。

![NZ矩阵的三个分形列依次写入NZ目标](../../../../../guide/figures/matrix-nz2nz-layout.svg)

## 特性约束

FP32原值搬出的目标分形宽度与通道拆分配置须匹配，见[FP32 Channel Split](./feature-fp32-channel-split.md)。INT8、INT4量化输出的分形宽度见[Int8 Channel Merge](./feature-low-bit-channel-merge.md)。

## 使用示例

完整脚本将FP32结果转换为FP16并按NZ排布写入L1 Buffer，再读取该结果进行校验。见[L0C Buffer→L1 Buffer调用示例](../store/l0c-to-l1.md#调用示例)。
