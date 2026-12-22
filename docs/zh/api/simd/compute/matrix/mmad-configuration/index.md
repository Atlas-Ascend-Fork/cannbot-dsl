# Mmad计算辅助配置接口

> [!NOTE]说明
> 根据运行时`if`条件选择不同的Cube计算模式时，应在各分支内分别调用配置接口和`matmul`。不支持仅在分支内设置不同的计算模式，再在分支外直接调用`matmul`。

- [set_fp32_mode](./set-fp32-mode.md)
- [enable_fp8](./enable-fp8.md)
- [enable_hf32](./enable-hf32.md)
- [enable_hif8](./enable-hif8.md)
- [set_hf32_round_mode](./set-hf32-round-mode.md)
- [set_mmad_direction](./set-mmad-direction.md)
