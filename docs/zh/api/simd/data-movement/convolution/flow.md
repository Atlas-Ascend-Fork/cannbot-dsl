# 卷积搬运流程

计算一个卷积输出块时，特征图从GM搬入L1 Buffer，再由`load3d`按卷积窗口展开到L0A Buffer。权重从GM经L1 Buffer搬入L0B Buffer。矩阵乘加的结果在L0C Buffer中累加，完成后写回GM。

1. **准备输入**。根据源、目标视图用 `mem_copy` 搬入数据，确保 L1 Buffer 中的特征图已按 NC1HWC0 排列，权重也已按后续矩阵乘所需布局经 L1 Buffer 搬到 L0B Buffer。
2. **选择并展开窗口**。用 `Load3DFeatureMap` 描述 L1 Buffer 特征图及四周填充范围，给出卷积核、步长和膨胀率，再用 `Load3DWindow` 选择展开矩阵的 M、K 起点和范围。调用 `load3d` 将选中区域写入 L0A Buffer。需要重复搬运、调整目标位置或改变填充值时，再指定相应配置。
3. **计算和写回**。用 `matmul` 计算 L0A Buffer 和 L0B Buffer 中的块。若沿 K 分多次计算，首次初始化 L0C Buffer，后续累加。完成后，用 `mem_copy` 按指定的 GM 目标视图写回。
