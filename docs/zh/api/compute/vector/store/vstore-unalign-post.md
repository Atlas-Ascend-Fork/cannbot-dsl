# vstore_unalign_post

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

将非对齐存储寄存器`ureg`中尚未写出的数据写回UB，完成[vstore_unalign](../reg_permute_sel/vstore-unalign.md)的一组连续写入操作。

## 函数原型

```python
vstore_unalign_post(tensor, offset, ureg: UStoreReg, *, post_update: bool = False) -> None
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `tensor` | 输出 | 用于确定写回地址的目的 UB Tensor。自动推进时沿用写入时的视图 |
| `offset` | 输入 | 默认模式下，本组写入结束位置相对于`tensor`起点的元素偏移。例如，从起点写入64个元素后，传入64。`post_update=True`时相对于自动更新后的当前位置指定偏移，紧接前序写入收尾时传入0 |
| `ureg` | 输入/输出 | 与前序`vstore_unalign`使用的同一个`UStoreReg`对象，由`create_ustore_reg()`创建 |
| `post_update` | 输入 | 默认为`False`。为`True`时，配合前序自动更新写入位置的`vstore_unalign`使用 |

## 返回值说明

无返回值。暂存数据写入`tensor`对应范围。

## 约束说明

- 在SIMD VF作用域内调用，并保证写入范围位于已分配的UB空间内。
- 普通模式下，`tensor`起点加`offset`对应的地址须为前序写入的结束地址。
- 同一VF内，如果其他操作读取或覆盖上述UB写入范围，须在完成收尾后按[vmem_bar](../reg_sync/vmem-bar.md)要求安排访问顺序。

## 调用示例

本例从 UB 中的元素 3 开始，依次写入 13、13 和 2 个元素。三次写入传入同一视图并开启 `post_update=True`，最后一次写入后指针已指向元素 31。此时调用 `vstore_unalign_post(start, 0, tail, post_update=True)`，偏移 0 表示从当前指针位置完成写回。

```python
import torch
import torch_npu
from cannbotdsl.lang.host import host
from cannbotdsl.lang.kernel import kernel
from cannbotdsl.lang.vf import vf
from cannbotdsl.ops import reg
from cannbotdsl.ops.memcpy import mem_copy
from cannbotdsl.ring_buffer import RingBuffer
from cannbotdsl.tensor import MemLoc, Tensor, from_tensor, make_layout


@kernel
def _unaligned_store_postupdate_kernel(gm_src: Tensor, gm_dst: Tensor):
    src = RingBuffer(MemLoc.UB, gm_src.dtype, make_layout((128,)), depth=1).next_write()
    dst = RingBuffer(MemLoc.UB, gm_dst.dtype, make_layout((128,)), depth=1).next_write()
    mem_copy(src, gm_src)
    mem_copy(dst, gm_dst)
    start = from_tensor(dst, offset=3 * (gm_dst.dtype.width // 8), layout=make_layout((125,)))
    with vf(mode="simd"):
        tail = reg.create_ustore_reg()
        for i in range(2):
            vec = reg.vload(src, i * 64)
            reg.vstore_unalign(start, vec, tail, count=13, post_update=True)
        reg.vstore_unalign(start, reg.vload(src, 64), tail, count=2, post_update=True)
        reg.vstore_unalign_post(start, 0, tail, post_update=True)
    mem_copy(gm_dst, dst)


def main():
    dtype = torch.int32
    src = torch.arange(128, dtype=torch.int32).to(dtype)
    expected = torch.full_like(src, -1)
    dst = expected.npu()
    expected[3:16] = src[:13]
    expected[16:29] = src[64:77]
    expected[29:31] = src[64:66]

    @host
    def driver(gm_src: Tensor, gm_dst: Tensor):
        _unaligned_store_postupdate_kernel[1](gm_src, gm_dst)

    driver(src.npu(), dst)
    torch.npu.synchronize()
    torch.testing.assert_close(dst.cpu(), expected, rtol=0, atol=0)


if __name__ == "__main__":
    main()
```
