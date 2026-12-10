# Reg数据搬出

| 名称 | 说明 |
| --- | --- |
| [概述](./overview.md) | Reg数据搬出接口用于将矢量数据寄存器、掩码寄存器或非对齐寄存器中的数据写入Unified Buffer（UB） |
| [vmask_store](./vmask-store.md) | 将掩码寄存器的位数据写入Unified Buffer（UB） |
| [vstore_first](./vstore-first.md) | 将矢量数据寄存器中的首个元素搬出到Unified Buffer（UB），单次搬出量为一个元素 |
| [vstore_interleave](./vstore-interleave.md) | 将两个矢量数据寄存器中的数据按元素顺序交织后连续对齐搬出到Unified Buffer（UB） |
| [vstore_mask](./vstore-mask.md) | 将矢量数据寄存器中的数据以对齐的方式搬出到Unified Buffer（UB） |
| [vstore_pack](./vstore-pack.md) | 将矢量数据寄存器中的数据压缩搬出到Unified Buffer（UB） |
| [vstore_strided](./vstore-strided.md) | 将矢量数据寄存器中的数据非连续对齐搬出到Unified Buffer（UB） |
| [vstore_unalign_post](./vstore-unalign-post.md) | 将非对齐存储寄存器`ureg`中尚未写出的数据写回UB，完成vstore_unalign的一组连续写入操作 |
| [vstore](./vstore.md) | 将矢量数据寄存器中的数据以对齐的方式搬出到Unified Buffer（UB） |
| [vstorealign_squeeze_status](./vstorealign-squeeze-status.md) | 将压缩搬出的累计有效字节数写入UB |
