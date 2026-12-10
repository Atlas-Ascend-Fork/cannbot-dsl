# Mmad计算辅助配置接口

| 名称 | 说明 |
| --- | --- |
| [set_fp32_mode](./set-fp32-mode.md) | 设置Mmad计算关闭HF32模式，其作用与`enable_hf32`相反，两个接口不同时生效 |
| [enable_fp8](./enable-fp8.md) | 设置Mmad计算开启FP8模式，其作用与`enable_hif8`相反，两个接口不同时生效 |
| [enable_hf32](./enable-hf32.md) | 设置Mmad计算开启HF32模式，开启该模式后，Mmad计算FP32数据的性能将得到提升，但会带来一定的精度损失 |
| [enable_hif8](./enable-hif8.md) | 用于启用矩阵乘加（Mmad）计算的HiF8模式 |
| [set_hf32_round_mode](./set-hf32-round-mode.md) | 设置HF32模式舍入方式，使用该接口前需要先使用`enable_hf32`开启HF32模式 |
| [set_mmad_direction](./set-mmad-direction.md) | 设置矩阵乘加计算（Mmad）时逐列或逐行生成矩阵计算结果分形 |
