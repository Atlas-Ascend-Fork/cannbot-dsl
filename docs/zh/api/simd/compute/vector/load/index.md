# Reg数据搬入

| 名称 | 说明 |
| --- | --- |
| [概述](./overview.md) | Reg数据搬入接口用于将Unified Buffer（UB）中的数据搬入矢量数据寄存器、掩码寄存器或非对齐寄存器 |
| [vload_broadcast](./vload-broadcast.md) | 从UB读取标量或数据块并广播到矢量寄存器 |
| [vload_deinterleave](./vload-deinterleave.md) | 从UB加载交错数据，并将奇偶元素分别写入两个寄存器 |
| [vload_downsample](./vload-downsample.md) | 从Unified Buffer（UB）中32字节对齐的起始地址读取连续数据并进行2倍下采样，结果通过函数返回值返回 |
| [vload_strided](./vload-strided.md) | 从UB按跨度搬入8个DataBlock |
| [vload_unalign_init](./vload-unalign-init.md) | 初始化非对齐寄存器，供后续非对齐搬入使用 |
| [vload_unalign](./vload-unalign.md) | 从Unified Buffer（UB）中按dtype对齐的起始地址读取VL长度连续数据，并搬入矢量数据寄存器 |
| [vload_unpack](./vload-unpack.md) | 从UB读取连续数据，解包后搬入矢量寄存器 |
| [vload_upsample](./vload-upsample.md) | 从Unified Buffer（UB）中满足对应对齐要求的起始地址读取连续数据并进行2倍上采样，结果通过函数返回值返回 |
| [vload](./vload.md) | 从对齐的UB地址读取数据到矢量寄存器 |
| [vmask_load](./vmask-load.md) | 从UB加载掩码，支持普通、上采样和下采样模式 |
