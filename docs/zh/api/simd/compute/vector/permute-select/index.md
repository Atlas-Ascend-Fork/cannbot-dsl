# 排布变换

| 名称 | 说明 |
| --- | --- |
| [vsqueeze](./vsqueeze.md) | 将`src`中被`mask`选择的有效元素作为返回值返回 |
| [vtranspose](./vtranspose.md) | 对UB中的16×16矩阵进行转置。 |
| [vdeinterleave](./vdeinterleave.md) | 将`src0`和`src1`中的元素解交织，结果作为返回值返回，本接口提供矢量数据解交织和掩码解交织两种功能模式 |
| [vinterleave](./vinterleave.md) | 将两个源操作数中的数据交织，结果作为返回值返回 |
| [vpack](./vpack.md) | 将源操作数中的元素选取低8位（b16）、低16位（b32）或低32位（b64）后压缩写入返回值中 |
| [vselect](./vselect.md) | 根据`cond_mask`从源操作数`src_true`、`src_false`中选择元素，得到计算结果 |
| [vsqueeze_and_storeunalign_finalize](./vsqueeze-and-storeunalign-finalize.md) | 将连续非对齐压缩写回的尾块写入UB |
| [vsqueeze_and_storeunalign_init](./vsqueeze-and-storeunalign-init.md) | 开启一组连续搬出操作，对AR特殊寄存器进行清零操作，并返回非对齐寄存器`ureg` |
| [vsqueeze_and_storeunalign](./vsqueeze-and-storeunalign.md) | 按`mask`筛选源向量`src`的元素，保持原顺序压紧并追加写入UB |
| [vunsqueeze](./vunsqueeze.md) | 根据`mask`进行解压缩，并通过函数返回值返回结果 |
| [create_ustore_reg](./create-ustore-reg.md) | 声明独立的非对齐写入尾部寄存器，设备代码中对应vector_store_unalign |
| [vstore_unalign](./vstore-unalign.md) | 将寄存器`src`中的前`count`个元素连续写入UB Tensor |
| [vunpack](./vunpack.md) | 将`src`中低半部分或高半部分的元素以扩充位宽的方式作为返回值返回，支持以下两种源元素选择方式 |
| [vbitsort](./vbitsort.md) | 每32个分数为一组，按降序排列组内分数，并输出排序后的分数及其对应的原始索引。 |
| [vmrgsort4](./vmrgsort4.md) | 将2至4个已按分数降序排列的输入序列归并为一个降序序列。 |
