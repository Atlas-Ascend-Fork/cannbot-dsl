# vstore_unalign

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

将寄存器`src`中的前`count`个元素连续写入UB Tensor。目的地址可以不按32字节对齐，但须按元素类型对齐。

接口使用`create_ustore_reg()`创建的非对齐存储寄存器暂存尚未写出的数据。完成写入后，使用[vstore_unalign_post](../store/vstore-unalign-post.md)将暂存数据写回UB。

## 函数原型

```python
vstore_unalign(tensor, src: RawVReg, ureg: UStoreReg, *, count, post_update: bool = False) -> None
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `tensor` | 输出 | 目的UB Tensor。普通模式从该Tensor起始位置写入；需要指定起点时，先创建对应的Tensor切片 |
| `src` | 输入 | 源寄存器值，其元素类型须与目的Tensor一致 |
| `ureg` | 输入/输出 | 由`create_ustore_reg()`创建的`UStoreReg`对象，用于暂存非对齐写入的数据；配套收尾操作使用同一个对象 |
| `count` | 输入 | 写入的元素数量，范围为0至一个寄存器可容纳的该类型元素数量。例如，`float32`的范围为0至64 |
| `post_update` | 输入 | 默认为`False`，每次从`tensor`起点写入。为`True`时，从当前写入位置开始，写入后自动前移`count`个元素；首次调用从`tensor`起点开始 |

## 返回值说明

无返回值。完成配套收尾操作后，指定范围的数据写入`tensor`。

## 约束说明

- 在SIMD VF作用域内调用，写入范围须位于已分配的UB空间内。
- 一组连续存储操作须使用同一个`ureg`，并在最后调用`vstore_unalign_post`完成收尾。普通模式下，收尾地址为最后一次写入的结束地址；`post_update=True`时配套收尾也使用该模式。
- 同一VF内，如果其他操作读取或覆盖上述UB写入范围，须在完成收尾后按[vmem_bar](../reg_sync/vmem-bar.md)要求安排访问顺序。

## 调用示例

本例对同一块 UB 建立三个视图，起点分别为元素 3、16 和 67。第一组从 3 开始写入 13 个元素，再从 16 写入 7 个，结束位置为 23。第二组从 67 写入 3 个，结束位置为 70。两组分别使用自己的 `ureg`，最后以原始 `dst` 为基准写回各自暂存的数据。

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
def _unaligned_store_kernel(gm_src: Tensor, gm_dst: Tensor):
    src = RingBuffer(MemLoc.UB, gm_src.dtype, make_layout((128,)), depth=1).next_write()
    dst = RingBuffer(MemLoc.UB, gm_dst.dtype, make_layout((128,)), depth=1).next_write()
    mem_copy(src, gm_src)
    mem_copy(dst, gm_dst)
    element_bytes = gm_dst.dtype.width // 8
    view3 = from_tensor(dst, offset=3 * element_bytes, layout=make_layout((125,)))
    view67 = from_tensor(dst, offset=67 * element_bytes, layout=make_layout((61,)))
    view16 = from_tensor(dst, offset=16 * element_bytes, layout=make_layout((112,)))
    with vf(mode="simd"):
        a = reg.create_ustore_reg()
        b = reg.create_ustore_reg()
        v0 = reg.vload(src, 0)
        v1 = reg.vload(src, 64)
        reg.vstore_unalign(view3, v0, a, count=13)
        reg.vstore_unalign(view67, v1, b, count=3)
        reg.vstore_unalign(view16, v1, a, count=7)
        reg.vstore_unalign_post(dst, 23, a)
        reg.vstore_unalign_post(dst, 70, b)
    mem_copy(gm_dst, dst)


def main():
    dtype = torch.int32
    src = torch.arange(128, dtype=torch.int32).to(dtype)
    expected = torch.full_like(src, -1)
    dst = expected.npu()
    expected[3:16] = src[:13]
    expected[16:23] = src[64:71]
    expected[67:70] = src[64:67]

    @host
    def driver(gm_src: Tensor, gm_dst: Tensor):
        _unaligned_store_kernel[1](gm_src, gm_dst)

    driver(src.npu(), dst)
    torch.npu.synchronize()
    torch.testing.assert_close(dst.cpu(), expected, rtol=0, atol=0)


if __name__ == "__main__":
    main()
```
